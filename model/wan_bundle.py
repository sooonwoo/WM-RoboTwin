"""Wan model construction for the trainer."""

from __future__ import annotations

import os

import torch
from torch import nn

from data.action_utils import ACTION_DIMS
from wan.configs import WAN_CONFIGS
from wan.modules.model import WanModel as BaseWanModel, sinusoidal_embedding_1d
from model.causal_wan import CausalWanModel
from wan.modules.t5 import T5EncoderModel
from wan.modules.vae2_2 import Wan2_2_VAE


class WanTI2VBundle:
    """Frozen T5/VAE plus trainable Wan DiT."""

    def __init__(
        self,
        config_name: str,
        ckpt_dir: str | os.PathLike,
        device: torch.device | str = "cuda",
        text_encoder_on_cpu: bool = True,
        vae_on_gpu: bool = True,
        dit_load_dtype: torch.dtype = torch.float32,
        enable_depth: bool = False,
        action_register_dim: int | None = None,
        state_register_dim: int | None = None,
        frame_state_dim: int | None = None,
    ) -> None:
        if enable_depth:
            raise NotImplementedError(
                "codes_refector trainer does not support depth yet"
            )
        self.config = WAN_CONFIGS[config_name]
        self.device = torch.device(device)
        self.ckpt_dir = str(ckpt_dir)
        if not os.path.isdir(self.ckpt_dir):
            raise FileNotFoundError(f"Wan checkpoint dir not found: {self.ckpt_dir}")
        self.text_encoder_on_cpu = bool(text_encoder_on_cpu)
        self.enable_depth = False
        self.use_depth = False
        self.action_register_dim: int | None = (
            int(action_register_dim) if action_register_dim is not None else None
        )
        self.state_register_dim: int | None = (
            int(state_register_dim) if state_register_dim is not None else None
        )
        self.frame_state_dim: int | None = (
            int(frame_state_dim) if frame_state_dim is not None else None
        )

        t5_device = torch.device("cpu") if text_encoder_on_cpu else self.device
        self.text_encoder = T5EncoderModel(
            text_len=self.config.text_len,
            dtype=self.config.t5_dtype,
            device=t5_device,
            checkpoint_path=os.path.join(self.ckpt_dir, self.config.t5_checkpoint),
            tokenizer_path=os.path.join(self.ckpt_dir, self.config.t5_tokenizer),
            shard_fn=None,
        )

        vae_device = self.device if vae_on_gpu else torch.device("cpu")
        self.vae = Wan2_2_VAE(
            vae_pth=os.path.join(self.ckpt_dir, self.config.vae_checkpoint),
            device=vae_device,
        )
        self.dit: CausalWanModel = CausalWanModel.from_pretrained(
            self.ckpt_dir,
            torch_dtype=dit_load_dtype,
        )

        if self.action_register_dim is not None:
            self.dit.action_register_encoder = ActionRegisterEncoder(
                action_dim=int(self.action_register_dim),
                hidden_dim=self.dit.dim,
                n_steps=4,
                num_train_timesteps=self.num_train_timesteps,
            )
            self.dit.action_decoder = ActionDecoder(
                hidden_dim=self.dit.dim,
                action_dim=int(self.action_register_dim),
            )
        if self.state_register_dim is not None:
            self.dit.state_encoder = StateRegisterEncoder(
                state_dim=int(self.state_register_dim),
                hidden_dim=self.dit.dim,
                n_steps=4,
                num_train_timesteps=self.num_train_timesteps,
            )
            self.dit.state_decoder = StateDecoder(
                hidden_dim=self.dit.dim,
                state_dim=int(self.state_register_dim),
            )
        if self.frame_state_dim is not None:
            self.dit.frame_state_encoder = FrameStateEncoder(
                state_dim=int(self.frame_state_dim),
                hidden_dim=self.dit.dim,
            )

        self.dit.train()
        self.dit.requires_grad_(True)

    @property
    def patch_size(self) -> tuple[int, int, int]:
        return tuple(self.config.patch_size)

    @property
    def vae_stride(self) -> tuple[int, int, int]:
        return tuple(self.config.vae_stride)

    @property
    def z_dim(self) -> int:
        return self.vae.model.z_dim

    @property
    def num_train_timesteps(self) -> int:
        return int(self.config.num_train_timesteps)

    @torch.no_grad()
    def encode_video(self, videos: list[torch.Tensor]) -> list[torch.Tensor]:
        return self.vae.encode([v.to(self.vae.device) for v in videos])

    @torch.no_grad()
    def encode_text(self, prompts: list[str]) -> list[torch.Tensor]:
        ctx = self.text_encoder(prompts, self.text_encoder.device)
        return [t.to(self.device) for t in ctx]


class ActionRegisterEncoder(nn.Module):
    """Encode frame-rate actions into DreamZero register tokens."""

    def __init__(
        self,
        action_dim: int,
        hidden_dim: int,
        n_steps: int = 4,
        num_train_timesteps: int = 1000,
    ) -> None:
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError(f"hidden_dim must be even, got {hidden_dim}")
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_steps = int(n_steps)
        self.num_train_timesteps = int(num_train_timesteps)
        self.proj = nn.Linear(action_dim, hidden_dim)
        self.tau_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.steps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(self.n_steps)
            ]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in (self.proj, self.tau_proj[0], self.tau_proj[2]):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        for step in self.steps:
            first, last = step[0], step[-1]
            nn.init.xavier_uniform_(first.weight)
            if first.bias is not None:
                nn.init.zeros_(first.bias)
            nn.init.xavier_uniform_(last.weight)
            if last.bias is not None:
                nn.init.zeros_(last.bias)
        last_linear = self.steps[-1][-1]
        nn.init.zeros_(last_linear.weight)
        if last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)

    def forward(self, action: torch.Tensor, sigma_action: torch.Tensor) -> torch.Tensor:
        if sigma_action.dim() == 2:
            if sigma_action.size(-1) != 1:
                raise ValueError(
                    f"sigma_action shape (B, K) only supports K=1, got {tuple(sigma_action.shape)}"
                )
            sigma_action = sigma_action.squeeze(-1)
        if sigma_action.dim() != 1:
            raise ValueError(
                f"sigma_action must be (B,) or (B, 1), got {tuple(sigma_action.shape)}"
            )
        batch, frames, _ = action.shape
        if sigma_action.size(0) != batch:
            raise ValueError(
                f"sigma_action batch {sigma_action.size(0)} != action batch {batch}"
            )

        x = self.proj(action.to(self.proj.weight.dtype))
        pos = sinusoidal_embedding_1d(
            self.hidden_dim,
            torch.arange(frames, device=x.device, dtype=torch.float32),
        ).to(dtype=x.dtype, device=x.device)
        x = x + pos.unsqueeze(0)

        sigma_scaled = sigma_action.to(x.dtype) * float(self.num_train_timesteps)
        tau = sinusoidal_embedding_1d(self.hidden_dim, sigma_scaled).to(x.dtype)
        tau = self.tau_proj(tau)
        tau = tau.unsqueeze(1).expand(-1, frames, -1)
        for step in self.steps:
            x = step(torch.cat([x, tau], dim=-1))
        return x


class StateRegisterEncoder(nn.Module):
    """Encode state streams into DreamZero register tokens."""

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int,
        n_steps: int = 4,
        num_train_timesteps: int = 1000,
    ) -> None:
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError(f"hidden_dim must be even, got {hidden_dim}")
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_steps = int(n_steps)
        self.num_train_timesteps = int(num_train_timesteps)
        self.proj = nn.Linear(state_dim, hidden_dim)
        self.tau_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.steps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(self.n_steps)
            ]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in (self.proj, self.tau_proj[0], self.tau_proj[2]):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        for step in self.steps:
            first, last = step[0], step[-1]
            nn.init.xavier_uniform_(first.weight)
            if first.bias is not None:
                nn.init.zeros_(first.bias)
            nn.init.xavier_uniform_(last.weight)
            if last.bias is not None:
                nn.init.zeros_(last.bias)
        last_linear = self.steps[-1][-1]
        nn.init.zeros_(last_linear.weight)
        if last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        batch, frames, _ = state.shape

        x = self.proj(state.to(self.proj.weight.dtype))
        pos = sinusoidal_embedding_1d(
            self.hidden_dim,
            torch.arange(frames, device=x.device, dtype=torch.float32),
        ).to(dtype=x.dtype, device=x.device)
        x = x + pos.unsqueeze(0)

        tau_timestep = torch.zeros(batch, device=x.device, dtype=torch.float32)
        tau = sinusoidal_embedding_1d(self.hidden_dim, tau_timestep).to(x.dtype)
        tau = self.tau_proj(tau)
        tau = tau.unsqueeze(1).expand(-1, frames, -1)
        for step in self.steps:
            x = step(torch.cat([x, tau], dim=-1))
        return x


class ActionDecoder(nn.Module):
    """Decode action register tokens back to action-noise predictions."""

    def __init__(self, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StateDecoder(nn.Module):
    """Decode state register tokens back to state-noise predictions."""

    def __init__(self, hidden_dim: int, state_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.state_dim = int(state_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, state_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FrameStateEncoder(nn.Module):
    """Encode one absolute joint state per latent frame into AdaLN conditioning.

    IRASim Frame-Ada adds a per-frame state embedding to the timestep
    conditioning so it modulates every AdaLN gate. The output is zero-initialized
    so conditioning starts as a no-op and the pretrained Wan behavior is
    preserved at step 0.
    """

    def __init__(self, state_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.xavier_uniform_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, frame_state: torch.Tensor) -> torch.Tensor:
        return self.net(frame_state.to(self.net[0].weight.dtype))


def apply_gradient_checkpointing(dit: BaseWanModel) -> None:
    from torch.utils.checkpoint import checkpoint as _checkpoint

    def make_forward(orig_fn):
        def forward(*args, **kwargs):
            return _checkpoint(orig_fn, *args, use_reentrant=False, **kwargs)

        return forward

    for block in dit.blocks:
        block.forward = make_forward(block.forward)


def apply_fsdp2(
    dit: BaseWanModel,
    mesh,
    param_dtype: torch.dtype = torch.bfloat16,
    reduce_dtype: torch.dtype = torch.float32,
) -> None:
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp_block = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    for block in dit.blocks:
        fully_shard(block, mesh=mesh, mp_policy=mp_block)

    mp_root = MixedPrecisionPolicy(
        param_dtype=torch.float32,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    fully_shard(dit, mesh=mesh, mp_policy=mp_root)


def build_model(
    args,
    device: torch.device,
    world: int,
) -> tuple[WanTI2VBundle, torch.nn.Module]:
    joint_dim = ACTION_DIMS["joint"]
    register = args.mode == "action_predict"
    frame_state = args.mode == "action_input"
    bundle = WanTI2VBundle(
        config_name=args.config_name,
        ckpt_dir=args.ckpt_dir,
        device=device,
        text_encoder_on_cpu=args.text_encoder_on_cpu,
        vae_on_gpu=True,
        dit_load_dtype=torch.float32,
        enable_depth=False,
        action_register_dim=joint_dim if register else None,
        state_register_dim=joint_dim if register else None,
        frame_state_dim=joint_dim if frame_state else None,
    )
    dit = bundle.dit
    if args.gradient_checkpointing:
        apply_gradient_checkpointing(dit)

    param_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    dit.to(device=device)
    if world > 1:
        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh("cuda", (world,))
        apply_fsdp2(dit, mesh, param_dtype=param_dtype, reduce_dtype=torch.float32)
    elif param_dtype != torch.float32:
        dit.to(dtype=param_dtype)

    dit.train()
    return bundle, dit


__all__ = [
    "ActionDecoder",
    "ActionRegisterEncoder",
    "FrameStateEncoder",
    "StateDecoder",
    "StateRegisterEncoder",
    "CausalWanModel",
    "WanTI2VBundle",
    "apply_fsdp2",
    "apply_gradient_checkpointing",
    "build_model",
]
