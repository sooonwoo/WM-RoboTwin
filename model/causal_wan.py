"""Causal/register extensions for the bundled Wan DiT."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import register_to_config

from wan.modules.attention import flash_attention
from wan.modules.model import (
    WanCrossAttention,
    WanLayerNorm,
    WanModel,
    WanRMSNorm,
    rope_apply,
    sinusoidal_embedding_1d,
)


class CausalWanSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, window_size=(-1, -1), qk_norm=True, eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        attn_mask=None,
        teacher_forcing_split_idx=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            teacher_forcing_split_idx(int, *optional*):
                Split index between the clean prefix and noisy video stream in
                teacher-forcing layout: [clean video | noisy video].
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        # apply RoPE
        if teacher_forcing_split_idx is None:  # bidirectional model
            q = rope_apply(q, grid_sizes, freqs)
            k = rope_apply(k, grid_sizes, freqs)
        else:  # auto-regressive model
            teacher_forcing_split_idx = int(teacher_forcing_split_idx)
            video_len = teacher_forcing_split_idx * 2
            if teacher_forcing_split_idx <= 0 or s < video_len:
                raise ValueError(
                    "teacher-forcing attention expects [clean video | noisy video] "
                    "layout with a positive split and optional register tokens "
                    "after the two video streams; "
                    f"got split={teacher_forcing_split_idx}, sequence length={s}"
                )
            # Clean and noisy video streams occupy separate sequence ranges but
            # share the same local video coordinates, so apply RoPE to each
            # stream independently. Register tokens, when appended after the
            # video streams, keep identity RoPE.
            q_video = torch.cat(
                [
                    rope_apply(q[:, :teacher_forcing_split_idx], grid_sizes, freqs),
                    rope_apply(
                        q[:, teacher_forcing_split_idx:video_len], grid_sizes, freqs
                    ),
                ],
                dim=1,
            )
            k_video = torch.cat(
                [
                    rope_apply(k[:, :teacher_forcing_split_idx], grid_sizes, freqs),
                    rope_apply(
                        k[:, teacher_forcing_split_idx:video_len], grid_sizes, freqs
                    ),
                ],
                dim=1,
            )
            if s > video_len:
                q = torch.cat([q_video, q[:, video_len:]], dim=1)
                k = torch.cat([k_video, k[:, video_len:]], dim=1)
            else:
                q = q_video
                k = k_video

        # apply attn_mask
        if attn_mask is None:
            x = flash_attention(
                q=q, k=k, v=v, k_lens=seq_lens, window_size=self.window_size
            )
        else:
            q = q.transpose(1, 2).to(dtype=v.dtype)
            k = k.transpose(1, 2).to(dtype=v.dtype)
            v = v.transpose(1, 2)
            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=0.0,
            )
            x = x.transpose(1, 2).contiguous()

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class CausalWanAttentionBlock(nn.Module):
    def __init__(
        self,
        dim,
        ffn_dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=False,
        eps=1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(
            dim, num_heads, window_size, qk_norm, eps
        )
        self.norm3 = (
            WanLayerNorm(dim, eps, elementwise_affine=True)
            if cross_attn_norm
            else nn.Identity()
        )
        self.cross_attn = WanCrossAttention(dim, num_heads, (-1, -1), qk_norm, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        attn_mask=None,
        teacher_forcing_split_idx=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, L1, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            teacher_forcing_split_idx(int, *optional*):
                Split index between the clean prefix and noisy video stream in
                teacher-forcing layout: [clean video | noisy video].
        """
        assert e.dtype == torch.float32
        with torch.amp.autocast("cuda", dtype=torch.float32):
            e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)
        assert e[0].dtype == torch.float32

        # self-attention
        y = self.self_attn(
            self.norm1(x).float() * (1 + e[1].squeeze(2)) + e[0].squeeze(2),
            seq_lens,
            grid_sizes,
            freqs,
            attn_mask=attn_mask,
            teacher_forcing_split_idx=teacher_forcing_split_idx,
        )
        with torch.amp.autocast("cuda", dtype=torch.float32):
            x = x + y * e[2].squeeze(2)

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e):
            x = x + self.cross_attn(self.norm3(x), context, context_lens)
            y = self.ffn(
                self.norm2(x).float() * (1 + e[4].squeeze(2)) + e[3].squeeze(2)
            )
            with torch.amp.autocast("cuda", dtype=torch.float32):
                x = x + y * e[5].squeeze(2)
            return x

        x = cross_attn_ffn(x, context, context_lens, e)
        return x


class CausalWanModel(WanModel):
    r"""Wan DiT with RoboTwin causal rollout and register-token extensions."""

    _no_split_modules = ["CausalWanAttentionBlock"]

    @register_to_config
    def __init__(
        self,
        model_type="t2v",
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
    ):
        super().__init__(
            model_type=model_type,
            patch_size=patch_size,
            text_len=text_len,
            in_dim=in_dim,
            dim=dim,
            ffn_dim=ffn_dim,
            freq_dim=freq_dim,
            text_dim=text_dim,
            out_dim=out_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            window_size=window_size,
            qk_norm=qk_norm,
            cross_attn_norm=cross_attn_norm,
            eps=eps,
        )
        self.blocks = nn.ModuleList(
            [
                CausalWanAttentionBlock(
                    dim,
                    ffn_dim,
                    num_heads,
                    window_size,
                    qk_norm,
                    cross_attn_norm,
                    eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.init_weights()

    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        y=None,
        register_tokens=None,
        sigma_action=None,
        register_action_slice=None,
        register_state_slice=None,
        action_register_input=None,
        state_register_input=None,
        sigma_action_raw=None,
        decode_action_register=False,
        num_action_per_block=4,
        clean_x=None,
        causal_frame_block_size=None,
        video_bidirectional=False,
        frame_state=None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B] or [B, seq_len].
                Values must already be scaled to ``sigma * num_train_timesteps``
                units (as built by ``build_per_token_timestep``).
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x
            register_tokens (Tensor, *optional*):
                Pre-encoded register tokens of shape ``(B, T_reg, dim)``. Caller
                concatenates the action register (length ``T_a``) and the state
                register (length ``T_s``) along axis 1 so ``T_reg = T_a + T_s``.
                These tokens are appended AFTER video tokens in the packed
                sequence and participate in self-attention via identity-RoPE
                (positions beyond ``F*H*W`` are passed through by ``rope_apply``).
                Default ``None`` -> base video forward.
            sigma_action (Tensor, *optional*):
                Per-sample action sigma of shape ``(B,)``. **Must already be
                scaled to ``sigma * num_train_timesteps``** so that it shares
                the units of ``t``. Used to build the register-token portion of
                the per-token timestep stream. Required iff ``register_tokens``
                is set. Clean state conditioning slices use timestep 0.
            register_action_slice (tuple[int, int], *optional*):
                ``(start, end)`` indices into the register-token axis marking
                action register positions. Required iff ``register_tokens``.
            register_state_slice (tuple[int, int], *optional*):
                ``(start, end)`` indices into the register-token axis marking
                state register positions. Required iff ``register_tokens``.
        Returns:
            * When ``register_tokens is None``: ``List[Tensor]`` of denoised video tensors with shapes
              ``[C_out, F, H/8, W/8]`` (legacy).
            * When ``register_tokens is not None``: ``dict`` with keys
              ``{"video_out": List[Tensor], "register_out": Tensor of shape
              (B, T_reg, dim), "grid_sizes": Tensor of shape (B, 3)}``.

        Notes:
            Register-path constraint: requires every sample's valid video
            token count to equal ``seq_len`` (i.e. no per-sample padding).
            All Robotwin training samples share shape, so this holds; an
            assertion enforces it before concatenation.
        """
        if self.model_type == "i2v":
            assert y is not None

        # ------------------------------------------------------------------
        # Mode 2 (training / FSDP-safe): caller passes raw action/state and a
        # raw (0,1) sigma_action_raw. We do the encoding INSIDE forward so the
        # encoder Linear weights (DTensor under FSDP root) are gathered by the
        # root's forward hook before being used. Calling the encoder from
        # outside (flow_matching.py) would mix Tensor x DTensor.
        if register_tokens is None and action_register_input is not None:
            assert hasattr(self, "action_register_encoder"), (
                "action_register_input passed but model has no "
                "action_register_encoder (was action_register_dim set?)"
            )
            assert sigma_action_raw is not None and sigma_action_raw.dim() == 1, (
                "sigma_action_raw must be (B,) in (0, 1)"
            )
            num_T_factor = float(self.action_register_encoder.num_train_timesteps)
            action_emb = self.action_register_encoder(
                action_register_input,
                sigma_action_raw,
            )
            T_a = int(action_emb.size(1))
            if state_register_input is not None:
                assert hasattr(self, "state_encoder"), (
                    "state_register_input passed but model has no state_encoder"
                )
                state_emb = self.state_encoder(state_register_input)
                T_s = int(state_emb.size(1))
                register_tokens = torch.cat([action_emb, state_emb], dim=1)
                register_action_slice = (0, T_a)
                register_state_slice = (T_a, T_a + T_s)
            else:
                register_tokens = action_emb
                register_action_slice = (0, T_a)
                register_state_slice = (T_a, T_a)
            # Scale raw sigma to match the units of ``t`` (sigma * num_T).
            sigma_action = sigma_action_raw.to(dtype=torch.float32) * num_T_factor

        # ------------------------------------------------------------------
        # Register-token path argument validation.
        use_register = register_tokens is not None
        use_clean_teacher_forcing = clean_x is not None
        if video_bidirectional and use_clean_teacher_forcing:
            raise ValueError(
                "video_bidirectional is incompatible with clean_x teacher "
                "forcing; bidirectional register denoising uses full attention "
                "over the whole clip"
            )
        if video_bidirectional and not use_register:
            raise ValueError(
                "video_bidirectional only applies to the register path"
            )
        if frame_state is not None and (use_register or use_clean_teacher_forcing):
            raise ValueError(
                "frame_state conditioning is only supported on the bidirectional "
                "video path (no register tokens / clean_x teacher forcing)"
            )
        if use_clean_teacher_forcing:
            if y is not None:
                raise NotImplementedError(
                    "clean_x teacher forcing is not wired to y conditioning"
                )
            if causal_frame_block_size is None:
                causal_frame_block_size = 1
            causal_frame_block_size = int(causal_frame_block_size)
            if causal_frame_block_size < 1:
                raise ValueError("causal_frame_block_size must be >= 1")
        if causal_frame_block_size is None:
            causal_frame_block_size = 1
        causal_frame_block_size = int(causal_frame_block_size)
        if causal_frame_block_size < 1:
            raise ValueError("causal_frame_block_size must be >= 1")
        if use_register:
            assert sigma_action is not None, (
                "sigma_action required when register_tokens is set"
            )
            assert (
                register_action_slice is not None and register_state_slice is not None
            ), (
                "register_action_slice and register_state_slice required when "
                "register_tokens is set"
            )
            assert register_tokens.dim() == 3, (
                f"register_tokens must be (B, T_reg, dim); got "
                f"{tuple(register_tokens.shape)}"
            )
            assert sigma_action.dim() == 1 and sigma_action.size(
                0
            ) == register_tokens.size(0), (
                "sigma_action must have shape (B,) matching register_tokens"
            )
            t_reg = register_tokens.size(1)
            a_start, a_end = (
                int(register_action_slice[0]),
                int(register_action_slice[1]),
            )
            s_start, s_end = int(register_state_slice[0]), int(register_state_slice[1])
            if a_start != 0 or s_start != a_end or s_end <= s_start:
                raise ValueError(
                    "ar_chunked register layout expects action tokens followed "
                    "by non-empty state tokens"
                )
            assert 0 <= a_start <= a_end <= t_reg and 0 <= s_start <= s_end <= t_reg, (
                "register slices out of range"
            )
            # No overlap, full coverage of T_reg axis.
            assert a_end <= s_start or s_end <= a_start, (
                "register_action_slice and register_state_slice must not overlap"
            )
            covered = (a_end - a_start) + (s_end - s_start)
            assert covered == t_reg, (
                f"register slices must cover the full T_reg axis: "
                f"action({a_start},{a_end}) + state({s_start},{s_end}) "
                f"covers {covered}/{t_reg}"
            )

        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x]
        )
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len

        clean_video_tokens = None
        clean_seq_lens = None
        teacher_forcing_split_idx = None
        if use_clean_teacher_forcing:
            if len(clean_x) != len(x):
                raise ValueError(
                    f"clean_x batch size {len(clean_x)} does not match x batch size {len(x)}"
                )
            clean_video_tokens = [self.patch_embedding(u.unsqueeze(0)) for u in clean_x]
            clean_grid_sizes = torch.stack(
                [
                    torch.tensor(u.shape[2:], dtype=torch.long)
                    for u in clean_video_tokens
                ]
            )
            if not torch.equal(clean_grid_sizes, grid_sizes):
                raise ValueError(
                    "clean_x must have the same latent grid as x for teacher forcing"
                )
            clean_video_tokens = [
                u.flatten(2).transpose(1, 2) for u in clean_video_tokens
            ]
            clean_seq_lens = torch.tensor(
                [u.size(1) for u in clean_video_tokens], dtype=torch.long
            )
            if not torch.equal(clean_seq_lens, seq_lens):
                raise ValueError("clean_x token lengths must match x token lengths")
            # teacher_forcing_split_idx is the padded clean-prefix width in
            # teacher-forcing layout: [clean video tokens | noisy video tokens].
            # This is a split offset, not the per-sample valid clean-token count
            # stored in clean_seq_lens. Attention/RoPE use it to distinguish the
            # two streams, and the head later slices away the clean prefix so
            # only noisy positions produce predictions/loss.
            teacher_forcing_split_idx = int(seq_len)

        x = torch.cat(
            [
                torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
                for u in x
            ]
        )
        if use_clean_teacher_forcing:
            clean_padded = torch.cat(
                [
                    torch.cat(
                        [u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1
                    )
                    for u in clean_video_tokens
                ]
            )
            x = torch.cat([clean_padded, x], dim=1)
            seq_lens = seq_lens + clean_seq_lens

        video_model_seq_len = seq_len * (2 if use_clean_teacher_forcing else 1)

        # Register-path needs every sample to have no padding so that register
        # tokens land at the same offset across the batch.
        if use_register:
            assert int(seq_lens.max().item()) == video_model_seq_len, (
                "register_tokens path requires no per-sample padding "
                f"(seq_lens.max()={int(seq_lens.max().item())} "
                f"!= video_model_seq_len={video_model_seq_len})"
            )

        # time embeddings
        if t.dim() == 1:
            t = t.expand(t.size(0), seq_len)
        B = t.size(0)
        model_seq_len = video_model_seq_len
        if use_clean_teacher_forcing:
            if t.dim() != 2 or t.size(1) != seq_len:
                raise ValueError(
                    "clean_x teacher forcing requires per-token timestep shape "
                    f"(B, {seq_len}), got {tuple(t.shape)}"
                )
            t = torch.cat([torch.zeros_like(t), t], dim=1)
            model_seq_len = seq_len * 2
        with torch.amp.autocast("cuda", dtype=torch.float32):
            if use_register:
                t_reg = register_tokens.size(1)
                # Build the register-token portion of the per-token timestep
                # stream. Action slice gets sigma_action; clean state
                # conditioning stays at timestep 0.
                a_lo, a_hi = (
                    int(register_action_slice[0]),
                    int(register_action_slice[1]),
                )
                t_register = t.new_zeros((B, t_reg))
                sigma_a_b = sigma_action.to(device=t.device, dtype=t.dtype).view(B, 1)
                if a_hi > a_lo:
                    t_register[:, a_lo:a_hi] = sigma_a_b
                t_full = torch.cat([t, t_register], dim=1)
                total_len = model_seq_len + t_reg
                t_flat = t_full.flatten()
                e_full = self.time_embedding(
                    sinusoidal_embedding_1d(self.freq_dim, t_flat)
                    .unflatten(0, (B, total_len))
                    .float()
                )
                e0_full = self.time_projection(e_full).unflatten(2, (6, self.dim))
                assert e_full.dtype == torch.float32 and e0_full.dtype == torch.float32
                e = e_full[:, :model_seq_len]
                e0 = e0_full
            else:
                bt = t.size(0)
                t_flat = t.flatten()
                e = self.time_embedding(
                    sinusoidal_embedding_1d(self.freq_dim, t_flat)
                    .unflatten(0, (bt, model_seq_len))
                    .float()
                )
                if frame_state is not None:
                    e = e + self._frame_state_conditioning(
                        frame_state, grid_sizes, model_seq_len
                    )
                e0 = self.time_projection(e).unflatten(2, (6, self.dim))
                assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack(
                [
                    torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                    for u in context
                ]
            )
        )

        # Concat register tokens AFTER video tokens. RoPE in rope_apply only
        # touches the first F*H*W tokens; register positions are passed through
        # unchanged (identity RoPE).
        attn_mask = None
        if use_clean_teacher_forcing:
            attn_mask = self._build_video_teacher_forcing_mask(
                grid_sizes=grid_sizes,
                video_seq_len=seq_len,
                frame_block_size=int(causal_frame_block_size),
                device=x.device,
            )
        register_offset = model_seq_len
        if use_register:
            x = torch.cat(
                [x, register_tokens.to(dtype=x.dtype, device=x.device)], dim=1
            )
            a_start, a_end = (
                int(register_action_slice[0]),
                int(register_action_slice[1]),
            )
            s_start, s_end = (
                int(register_state_slice[0]),
                int(register_state_slice[1]),
            )
            if use_clean_teacher_forcing:
                attn_mask = self._build_ar_chunked_register_mask(
                    grid_sizes=grid_sizes,
                    video_seq_len=seq_len,
                    action_len=a_end - a_start,
                    state_len=s_end - s_start,
                    frame_block_size=int(causal_frame_block_size),
                    num_action_per_block=int(num_action_per_block),
                    device=x.device,
                )
            elif video_bidirectional:
                # Bidirectional one-shot register denoising: video tokens attend
                # to the whole clip and every register token, with no causal /
                # chunk structure. Full attention (no mask) is exactly that.
                attn_mask = None
            else:
                attn_mask = self._build_ar_chunked_rollout_register_mask(
                    grid_sizes=grid_sizes,
                    video_seq_len=seq_len,
                    action_len=a_end - a_start,
                    state_len=s_end - s_start,
                    frame_block_size=int(causal_frame_block_size),
                    num_action_per_block=int(num_action_per_block),
                    device=x.device,
                )
            seq_lens = seq_lens + register_tokens.size(1)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            attn_mask=attn_mask,
            teacher_forcing_split_idx=teacher_forcing_split_idx,
        )

        for block in self.blocks:
            x = block(x, **kwargs)

        if use_register:
            # Split video / register portions. With clean teacher forcing, the
            # model sequence is [clean video | noisy video | registers], and
            # only the noisy video stream predicts diffusion targets.
            x_register_out = x[:, register_offset:]
            if use_clean_teacher_forcing:
                noisy_prediction_slice = slice(seq_len, seq_len + seq_len)
                x_video = x[:, noisy_prediction_slice]
                e_video = e[:, noisy_prediction_slice]
            else:
                x_video = x[:, :seq_len]
                e_video = e[:, :seq_len]
            x_video = self.head(x_video, e_video)
            x_video = self.unpatchify(x_video, grid_sizes)
            video_out = [u.float() for u in x_video]
            result = {
                "video_out": video_out,
                "register_out": x_register_out,
                "grid_sizes": grid_sizes,
            }
            # Mode 2 callers (training under FSDP) want the action denoising
            # prediction. Apply the decoder INSIDE forward so its weights are
            # gathered by the root FSDP hook before use.
            if decode_action_register:
                assert hasattr(self, "action_decoder"), (
                    "decode_action_register=True but model has no action_decoder"
                )
                a_start, a_end = (
                    int(register_action_slice[0]),
                    int(register_action_slice[1]),
                )
                action_register_out = x_register_out[:, a_start:a_end]
                result["action_noise_pred"] = self.action_decoder(action_register_out)
            return result

        # head
        if use_clean_teacher_forcing:
            assert teacher_forcing_split_idx is not None
            noisy_prediction_slice = slice(
                teacher_forcing_split_idx,
                teacher_forcing_split_idx + seq_len,
            )
            x = x[:, noisy_prediction_slice]
            e = e[:, noisy_prediction_slice]
        x = self.head(x, e)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        out = [u.float() for u in x]
        return out

    def _frame_state_conditioning(self, frame_state, grid_sizes, model_seq_len):
        """Per-latent-frame state embedding broadcast over each frame's tokens.

        Mirrors IRASim Frame-Ada: the state embedding is added to the time
        embedding so it modulates every AdaLN gate. ``frame_state`` is the
        absolute joint state sampled once per latent frame, shape
        ``(B, F_lat, state_dim)``.
        """
        grids = [tuple(int(v) for v in row) for row in grid_sizes.tolist()]
        if len(set(grids)) != 1:
            raise ValueError(
                "frame_state conditioning requires identical grid sizes "
                "within the batch"
            )
        f_lat, h_tok, w_tok = grids[0]
        tokens_per_frame = h_tok * w_tok
        if frame_state.size(1) != f_lat:
            raise ValueError(
                f"frame_state has {frame_state.size(1)} frames but the latent "
                f"grid has {f_lat}"
            )
        if f_lat * tokens_per_frame != model_seq_len:
            raise ValueError(
                "frame_state conditioning requires unpadded video tokens: "
                f"f_lat*tokens_per_frame={f_lat * tokens_per_frame} "
                f"!= seq_len={model_seq_len}"
            )
        state_emb = self.frame_state_encoder(frame_state)  # (B, F_lat, dim)
        state_emb = state_emb.repeat_interleave(tokens_per_frame, dim=1)
        return state_emb.float()

    def _build_video_teacher_forcing_mask(
        self,
        *,
        grid_sizes,
        video_seq_len,
        frame_block_size,
        device,
    ):
        if frame_block_size < 1:
            raise ValueError("frame_block_size must be >= 1")
        grids = [tuple(int(v) for v in row) for row in grid_sizes.tolist()]
        if not grids:
            raise ValueError("grid_sizes must be non-empty")
        if len(set(grids)) != 1:
            raise ValueError(
                "video teacher-forcing mask requires identical grid sizes "
                "within the batch"
            )
        f_lat, h_tok, w_tok = grids[0]
        tokens_per_frame = h_tok * w_tok
        if video_seq_len != f_lat * tokens_per_frame:
            raise ValueError(
                "video_seq_len does not match grid_sizes: "
                f"seq_len={video_seq_len}, grid={grids[0]}"
            )
        target_frames = f_lat - 1
        if target_frames < frame_block_size or target_frames % frame_block_size != 0:
            raise ValueError(
                "video teacher-forcing mask requires (latent_frames - 1) "
                "to contain whole blocks: "
                f"latent_frames={f_lat}, frame_block_size={frame_block_size}"
            )

        total_len = video_seq_len * 2
        pos = torch.arange(total_len, device=device)
        is_clean = pos < video_seq_len
        is_noisy = ~is_clean
        local_pos = torch.where(is_clean, pos, pos - video_seq_len)
        frame = local_pos // tokens_per_frame
        block = torch.where(
            frame == 0,
            torch.full_like(frame, -1),
            (frame - 1) // frame_block_size,
        )

        q_is_clean = is_clean[:, None]
        k_is_clean = is_clean[None, :]
        q_is_noisy = is_noisy[:, None]
        k_is_noisy = is_noisy[None, :]
        q_block = block[:, None]
        k_block = block[None, :]
        q_is_first = q_block == -1
        k_is_first = k_block == -1
        q_is_block = q_block >= 0
        k_is_block = k_block >= 0

        identity = pos[:, None] == pos[None, :]
        clean_first = q_is_clean & q_is_first & k_is_clean & k_is_first
        clean_block_context = (
            q_is_clean
            & q_is_block
            & k_is_clean
            & (k_is_first | (k_is_block & (k_block <= q_block)))
        )
        noisy_first = (
            q_is_noisy
            & q_is_first
            & ((k_is_clean & k_is_first) | (k_is_noisy & k_is_first))
        )
        noisy_block_context = (
            q_is_noisy
            & q_is_block
            & (
                (k_is_clean & k_is_first)
                | (k_is_clean & k_is_block & (k_block < q_block))
                | (k_is_noisy & k_is_block & (k_block == q_block))
            )
        )
        allowed = (
            identity
            | clean_first
            | clean_block_context
            | noisy_first
            | noisy_block_context
        )
        batch = int(grid_sizes.size(0))
        return allowed.unsqueeze(0).unsqueeze(1).expand(batch, 1, total_len, total_len)

    def _build_ar_chunked_rollout_register_mask(
        self,
        *,
        grid_sizes,
        video_seq_len,
        action_len,
        state_len,
        frame_block_size,
        num_action_per_block,
        device,
    ):
        if frame_block_size < 1:
            raise ValueError("frame_block_size must be >= 1")
        if num_action_per_block < 1:
            raise ValueError("num_action_per_block must be >= 1")
        grids = [tuple(int(v) for v in row) for row in grid_sizes.tolist()]
        if not grids:
            raise ValueError("grid_sizes must be non-empty")
        if len(set(grids)) != 1:
            raise ValueError(
                "ar_chunked rollout mask requires identical grid sizes within the batch"
            )
        f_lat, h_tok, w_tok = grids[0]
        tokens_per_frame = h_tok * w_tok
        if video_seq_len != f_lat * tokens_per_frame:
            raise ValueError(
                "video_seq_len does not match grid_sizes: "
                f"seq_len={video_seq_len}, grid={grids[0]}"
            )
        target_frames = f_lat - 1
        if target_frames < frame_block_size or target_frames % frame_block_size != 0:
            raise ValueError(
                "ar_chunked rollout mask requires (latent_frames - 1) to "
                "contain whole blocks: "
                f"latent_frames={f_lat}, frame_block_size={frame_block_size}"
            )
        num_chunks = target_frames // frame_block_size
        expected_actions = num_chunks * num_action_per_block
        if action_len != expected_actions:
            raise ValueError(
                "ar_chunked rollout action register length mismatch: "
                f"got {action_len}, expected {expected_actions}"
            )
        if state_len != num_chunks:
            raise ValueError(
                "ar_chunked rollout state register length mismatch: "
                f"got {state_len}, expected {num_chunks}"
            )

        action_start = video_seq_len
        state_start = action_start + action_len
        total_len = state_start + state_len
        pos = torch.arange(total_len, device=device)
        is_video = pos < video_seq_len
        is_action = (pos >= action_start) & (pos < state_start)
        is_state = pos >= state_start

        block = torch.full((total_len,), -1, dtype=torch.long, device=device)
        video_frames = torch.arange(video_seq_len, device=device) // tokens_per_frame
        block[:video_seq_len] = torch.where(
            video_frames == 0,
            torch.full_like(video_frames, -1),
            (video_frames - 1) // frame_block_size,
        )
        if action_len > 0:
            block[action_start:state_start] = (
                torch.arange(action_len, device=device) // num_action_per_block
            )
        if state_len > 0:
            block[state_start:] = torch.arange(state_len, device=device)

        q_block = block[:, None]
        k_block = block[None, :]
        q_is_video = is_video[:, None]
        k_is_video = is_video[None, :]
        q_is_action = is_action[:, None]
        k_is_action = is_action[None, :]
        q_is_state = is_state[:, None]
        k_is_state = is_state[None, :]
        q_is_first = q_block == -1
        k_is_first = k_block == -1
        q_is_block = q_block >= 0
        k_is_block = k_block >= 0
        k_is_video_block = k_is_video & k_is_block
        same_chunk_register = (k_is_action | k_is_state) & (k_block == q_block)

        allowed = q_is_video & q_is_first & k_is_video & k_is_first
        rollout_context = (
            (k_is_video & k_is_first)
            | (k_is_video_block & (k_block <= q_block))
            | same_chunk_register
        )
        allowed = allowed | (q_is_video & q_is_block & rollout_context)
        action_context = (
            (k_is_video & k_is_first)
            | (k_is_video_block & (k_block <= q_block))
            | ((k_is_action | k_is_state) & (k_block == q_block))
        )
        allowed = allowed | (q_is_action & action_context)
        state_context = (
            (k_is_video & k_is_first)
            | (k_is_video_block & (k_block < q_block))
            | (k_is_state & (k_block == q_block))
        )
        allowed = allowed | (q_is_state & state_context)
        allowed = allowed | (pos[:, None] == pos[None, :])
        batch = int(grid_sizes.size(0))
        return allowed.unsqueeze(0).unsqueeze(1).expand(batch, 1, total_len, total_len)

    def _build_ar_chunked_register_mask(
        self,
        *,
        grid_sizes,
        video_seq_len,
        action_len,
        state_len,
        frame_block_size,
        num_action_per_block,
        device,
    ):
        if frame_block_size < 1:
            raise ValueError("frame_block_size must be >= 1")
        if num_action_per_block < 1:
            raise ValueError("num_action_per_block must be >= 1")
        grids = [tuple(int(v) for v in row) for row in grid_sizes.tolist()]
        if not grids:
            raise ValueError("grid_sizes must be non-empty")
        if len(set(grids)) != 1:
            raise ValueError(
                "ar_chunked register mask requires identical grid sizes "
                "within the batch"
            )
        f_lat, h_tok, w_tok = grids[0]
        tokens_per_frame = h_tok * w_tok
        if video_seq_len != f_lat * tokens_per_frame:
            raise ValueError(
                "video_seq_len does not match grid_sizes: "
                f"seq_len={video_seq_len}, grid={grids[0]}"
            )
        target_frames = f_lat - 1
        if target_frames < frame_block_size or target_frames % frame_block_size != 0:
            raise ValueError(
                "ar_chunked register mask requires (latent_frames - 1) "
                "to contain whole blocks: "
                f"latent_frames={f_lat}, frame_block_size={frame_block_size}"
            )
        num_chunks = target_frames // frame_block_size
        expected_actions = num_chunks * num_action_per_block
        if action_len != expected_actions:
            raise ValueError(
                "ar_chunked action register length mismatch: "
                f"got {action_len}, expected {expected_actions}"
            )
        if state_len != num_chunks:
            raise ValueError(
                "ar_chunked state register length mismatch: "
                f"got {state_len}, expected {num_chunks}"
            )

        video_total_len = video_seq_len * 2
        action_start = video_total_len
        state_start = action_start + action_len
        total_len = state_start + state_len
        pos = torch.arange(total_len, device=device)
        is_clean = pos < video_seq_len
        is_noisy = (pos >= video_seq_len) & (pos < video_total_len)
        is_action = (pos >= action_start) & (pos < state_start)
        is_state = pos >= state_start

        block = torch.full((total_len,), -1, dtype=torch.long, device=device)
        local_video_pos = torch.zeros_like(pos)
        local_video_pos[is_clean] = pos[is_clean]
        local_video_pos[is_noisy] = pos[is_noisy] - video_seq_len
        video_frame = local_video_pos // tokens_per_frame
        video_block = torch.where(
            video_frame == 0,
            torch.full_like(video_frame, -1),
            (video_frame - 1) // frame_block_size,
        )
        block[is_clean | is_noisy] = video_block[is_clean | is_noisy]
        if action_len > 0:
            block[action_start:state_start] = (
                torch.arange(action_len, device=device) // num_action_per_block
            )
        if state_len > 0:
            block[state_start:] = torch.arange(state_len, device=device)

        q_block = block[:, None]
        k_block = block[None, :]
        q_is_clean = is_clean[:, None]
        k_is_clean = is_clean[None, :]
        q_is_noisy = is_noisy[:, None]
        k_is_noisy = is_noisy[None, :]
        q_is_action = is_action[:, None]
        k_is_action = is_action[None, :]
        q_is_state = is_state[:, None]
        k_is_state = is_state[None, :]

        q_is_first = q_block == -1
        k_is_first = k_block == -1
        q_is_block = q_block >= 0
        k_is_block = k_block >= 0
        k_is_clean_block = k_is_clean & k_is_block
        k_is_noisy_block = k_is_noisy & k_is_block
        k_same_chunk_register = (k_is_action | k_is_state) & (k_block == q_block)

        identity = pos[:, None] == pos[None, :]
        clean_first = q_is_clean & q_is_first & k_is_clean & k_is_first
        clean_block_context = (
            q_is_clean
            & q_is_block
            & k_is_clean
            & (k_is_first | (k_is_block & (k_block <= q_block)))
        )
        noisy_first = (
            q_is_noisy
            & q_is_first
            & ((k_is_clean & k_is_first) | (k_is_noisy & k_is_first))
        )
        noisy_block_context = (
            q_is_noisy
            & q_is_block
            & (
                (k_is_clean & k_is_first)
                | (k_is_clean_block & (k_block < q_block))
                | (k_is_noisy_block & (k_block == q_block))
                | k_same_chunk_register
            )
        )
        action_context = q_is_action & (
            (k_is_clean & k_is_first)
            | (k_is_clean_block & (k_block < q_block))
            | (k_is_noisy_block & (k_block == q_block))
            | ((k_is_action | k_is_state) & (k_block == q_block))
        )
        state_context = q_is_state & (
            (k_is_clean & k_is_first)
            | (k_is_clean_block & (k_block < q_block))
            | (k_is_state & (k_block == q_block))
        )
        allowed = (
            identity
            | clean_first
            | clean_block_context
            | noisy_first
            | noisy_block_context
            | action_context
            | state_context
        )
        batch = int(grid_sizes.size(0))
        return allowed.unsqueeze(0).unsqueeze(1).expand(batch, 1, total_len, total_len)


__all__ = ["CausalWanAttentionBlock", "CausalWanModel", "CausalWanSelfAttention"]
