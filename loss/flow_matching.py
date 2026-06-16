"""Flow-matching training loss for Wan2.2 TI2V-5B.

Mirrors the inference pipeline: the first-frame slot stays clean, the
per-token timestep is 0 there, and the loss is masked to non-first-frame
tokens.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

import torch

from loss.assemble import assemble_dit_inputs
from loss.action_flow_matching import (
    compute_register_losses,
    prepare_register_forward_kwargs,
)
from loss.sigma import sample_sigmas
from loss.video_flow_matching import (
    apply_video_flow_noise,
    build_per_token_timestep,
    compute_seq_len,
    masked_video_flow_losses,
    validate_autoregressive_latent_frames,
)

if TYPE_CHECKING:
    from model.wan_bundle import WanTI2VBundle


def flow_matching_loss(
    bundle: "WanTI2VBundle",
    dit: torch.nn.Module,
    batch: dict,
    args: argparse.Namespace,
    device: torch.device,
    *,
    drop_text: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Mean per-sample video flow-matching MSE plus optional auxiliary terms.

    The public entry point intentionally remains a single function because the
    register path gets video and action/state predictions from the same DiT
    forward pass. The modality-specific details live in helper modules.
    """
    use_depth = bool(args.use_depth)
    register_action = args.mode == "action_predict"
    frame_action = args.mode == "action_input"
    use_action = register_action or frame_action
    autoregressive = args.arch == "autoregressive"
    # action_predict + bidirectional: denoise the whole action sequence at once (single
    # block, full attention) instead of the autoregressive chunked rollout.
    register_one_shot = register_action and not autoregressive

    packed = assemble_dit_inputs(
        batch,
        bundle,
        device,
        drop_text=drop_text,
        prompt_prefix=args.prompt_prefix,
        latent_frames_per_chunk=args.latent_frames_per_chunk,
        single_block=register_one_shot,
        action_stats=getattr(args, "_action_stats", None),
        state_stats=getattr(args, "_state_stats", None),
    )
    z_list: list[torch.Tensor] = packed["z_list"]
    ctx_list: list[torch.Tensor] = packed["ctx_list"]
    batch_size: int = packed["B"]
    action_lat: torch.Tensor | None = packed.get("action_lat")
    state_lat: torch.Tensor | None = packed.get("state_lat")
    frame_state_lat: torch.Tensor | None = packed.get("frame_state")

    sigmas = sample_sigmas(args, batch_size, device)
    sigmas_action = sample_sigmas(args, batch_size, device) if register_action else None
    patch_size = bundle.patch_size
    num_train_timesteps = bundle.num_train_timesteps
    rgb_channels = int(bundle.z_dim)
    action_loss_coef = float(args.action_loss_coef)
    pdtype = torch.bfloat16 if args.precision == "bf16" else torch.float32

    diff_losses: list[torch.Tensor] = []
    depth_losses: list[torch.Tensor] = []
    action_losses: list[torch.Tensor] = []

    with torch.amp.autocast("cuda", dtype=pdtype, enabled=(pdtype == torch.bfloat16)):
        for batch_idx in range(batch_size):
            sigma = sigmas[batch_idx]
            z = z_list[batch_idx].float()
            if autoregressive:
                validate_autoregressive_latent_frames(
                    int(z.shape[1]), args.latent_frames_per_chunk
                )

            epsilon = torch.randn_like(z)
            seq_len = compute_seq_len(tuple(z.shape), patch_size)
            timestep_token, mask = build_per_token_timestep(
                sigma,
                tuple(z.shape),
                seq_len,
                patch_size,
                num_train_timesteps,
                device,
            )
            mask = mask.to(z.dtype)
            z_t = apply_video_flow_noise(z, epsilon, sigma, mask)

            forward_kwargs = {
                "t": timestep_token,
                "context": [ctx_list[batch_idx].to(pdtype)],
                "seq_len": seq_len,
            }
            if autoregressive:
                forward_kwargs["clean_x"] = [z.to(pdtype)]
                forward_kwargs["causal_frame_block_size"] = args.latent_frames_per_chunk

            if register_action:
                register_block = (
                    int(z.shape[1]) - 1
                    if register_one_shot
                    else args.latent_frames_per_chunk
                )
                register_kwargs, register_targets = prepare_register_forward_kwargs(
                    action_b=action_lat[batch_idx],
                    state_b=state_lat[batch_idx],
                    sigma_action=sigmas_action[batch_idx],
                    latent_frames=int(z.shape[1]),
                    latent_frames_per_chunk=register_block,
                    dtype=pdtype,
                )
                forward_kwargs.update(register_kwargs)
                if register_one_shot:
                    forward_kwargs["video_bidirectional"] = True
                result = dit([z_t.to(pdtype)], **forward_kwargs)
                pred = result["video_out"][0]
                action_loss = compute_register_losses(result, register_targets)
                action_losses.append(action_loss)
            else:
                if frame_action:
                    forward_kwargs["frame_state"] = frame_state_lat[
                        batch_idx : batch_idx + 1
                    ]
                pred = dit([z_t.to(pdtype)], **forward_kwargs)[0]

            diff_loss, depth_loss = masked_video_flow_losses(
                pred,
                z,
                epsilon,
                mask,
                use_depth=use_depth,
                rgb_channels=rgb_channels,
            )
            diff_losses.append(diff_loss)
            if depth_loss is not None:
                depth_losses.append(depth_loss)

    diff_loss = torch.stack(diff_losses).mean()
    log_dict: dict[str, float] = {"diff": float(diff_loss.detach().item())}
    total = diff_loss

    if use_depth and depth_losses:
        depth_loss = torch.stack(depth_losses).mean()
        depth_loss_coef = float(getattr(args, "depth_loss_coef", 0.1))
        total = total + depth_loss_coef * depth_loss
        log_dict["depth"] = float(depth_loss.detach().item())
        log_dict["depth_coeff"] = depth_loss_coef

    if use_action and action_losses:
        action_loss = torch.stack(action_losses).mean()
        total = total + action_loss_coef * action_loss
        log_dict["action"] = float(action_loss.detach().item())
        log_dict["action_coef"] = action_loss_coef

    log_dict["total"] = float(total.detach().item())
    return total, log_dict


__all__ = ["flow_matching_loss"]
