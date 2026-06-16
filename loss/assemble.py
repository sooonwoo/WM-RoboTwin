"""Model input hook — pack dataset batches into DiT-ready tensors.

Single extension point for adding depth / multi-view / action conditioning:
new modalities add new keys to the returned dict without changing the
dataset/loss signatures.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from data.action_utils import preprocess_joint_state, select_frame_state

if TYPE_CHECKING:
    from model.wan_bundle import WanTI2VBundle


VAE_TEMPORAL_STRIDE = 4


def assemble_dit_inputs(
    batch: dict,
    bundle: "WanTI2VBundle",
    device: torch.device,
    *,
    drop_text: bool = False,
    prompt_prefix: str = "",
    include_video_pixels: bool = False,
    latent_frames_per_chunk: int = 1,
    single_block: bool = False,
    action_stats=None,
    state_stats=None,
) -> dict:
    """Pack a dataset batch into DiT-ready latents, text embeds, and (optional) action/state.

    Shapes: ``batch["video"]`` (B, T, 3, H, W) float32 in [-1, 1];
    returns ``z_list`` list[B] of (C, F', H', W') and ``ctx_list``
    list[B] of (L_i, 4096). ``C`` is ``z_dim`` for RGB-only and
    ``2 * z_dim`` when ``batch["depth"]`` is present (RGB latents
    concatenated with depth latents along the channel axis).

    Register conditioning uses the ar_chunked joint path: it builds chunk
    reference states and chunk-relative action targets from raw ``batch["state"]``.

    Gotcha: ``batch["aux_views"]`` MUST be ``{}`` — multi-view branches are
    not implemented (asserted).
    """
    videos: torch.Tensor = batch["video"]
    B = videos.size(0)

    # Wan VAE expects (3, F, H, W); dataset returns (T, 3, H, W) per sample.
    vids_chw = [videos[b].permute(1, 0, 2, 3).contiguous().to(device) for b in range(B)]
    z_rgb_list = bundle.encode_video(vids_chw)
    z_rgb_list = [z.to(device) for z in z_rgb_list]

    depth: torch.Tensor | None = batch.get("depth")
    if depth is not None:
        # Replicate the single-channel depth across 3 channels so it can flow
        # through the frozen RGB VAE without retraining (Marigold-style). The
        # depth latent shares the same shape as the RGB latent and is appended
        # along the channel axis; downstream assumes z[:z_dim] = RGB.
        depth_3ch = depth.expand(-1, -1, 3, -1, -1)  # (B, T, 3, H, W)
        deps_chw = [
            depth_3ch[b].permute(1, 0, 2, 3).contiguous().to(device) for b in range(B)
        ]
        z_dep_list = bundle.encode_video(deps_chw)
        z_list = [
            torch.cat([r, d.to(device)], dim=0) for r, d in zip(z_rgb_list, z_dep_list)
        ]
    else:
        z_list = z_rgb_list

    prompts: list[str] = list(batch["prompt"])
    if drop_text:
        prompts = ["" for _ in prompts]
    elif prompt_prefix:
        prompts = [f"{prompt_prefix} {p}".strip() if p else p for p in prompts]
    ctx_list = bundle.encode_text(prompts)

    aux_views = batch.get("aux_views") or {}
    assert not aux_views, "aux_views must be empty in v1"

    packed: dict = {"z_list": z_list, "ctx_list": ctx_list, "B": B}

    has_frame_state = getattr(bundle, "frame_state_dim", None) is not None
    has_action_register = getattr(bundle, "action_register_dim", None) is not None
    if not (has_frame_state or has_action_register):
        return packed
    state = batch.get("state")
    if state is None:
        raise RuntimeError(
            "action conditioning requires raw joint state in the batch"
        )
    state_pixel = state.to(device=device, dtype=torch.float32)
    has_state = batch.get("has_state")
    if has_state is not None:
        mask = has_state.to(device=device).float().view(B, 1, 1)
        state_pixel = state_pixel * mask
    F_lat = int(z_list[0].shape[1])
    if has_frame_state:
        packed["frame_state"] = select_frame_state(
            state_pixel,
            latent_frames=F_lat,
            vae_temporal_stride=VAE_TEMPORAL_STRIDE,
            state_stats=state_stats,
        )
        return packed
    # Bidirectional action_predict denoises the whole action sequence as one block anchored
    # at the first frame, so the register spans the entire target (num_chunks=1).
    chunk = (F_lat - 1) if single_block else int(latent_frames_per_chunk)
    ref_state, relative_action = preprocess_joint_state(
        state_pixel,
        latent_frames=F_lat,
        latent_frames_per_chunk=chunk,
        vae_temporal_stride=VAE_TEMPORAL_STRIDE,
        action_stats=action_stats,
        state_stats=state_stats,
    )
    packed["state_lat"] = ref_state
    packed["action_lat"] = relative_action.contiguous()
    return packed
