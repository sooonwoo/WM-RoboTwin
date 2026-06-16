"""Validation helpers for training losses."""

from __future__ import annotations

import argparse

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from data.action_utils import (
    JOINT_GRIPPER_DIMS,
    JOINT_RELATIVE_DIMS,
    denormalize_q99,
)
from loss.assemble import VAE_TEMPORAL_STRIDE, assemble_dit_inputs
from loss.flow_matching import flow_matching_loss
from loss.video_flow_matching import (
    apply_video_flow_noise,
    build_per_token_timestep,
    compute_seq_len,
)


def _ar_chunked_relative_to_absolute_state(
    relative_action: torch.Tensor,
    ref_state: torch.Tensor,
    latent_frames_per_chunk: int,
    vae_temporal_stride: int,
) -> torch.Tensor:
    frames_per_chunk = int(latent_frames_per_chunk) * int(vae_temporal_stride)
    if frames_per_chunk < 1:
        raise ValueError("frames_per_chunk must be positive")
    if relative_action.dim() != 2 or relative_action.size(-1) != 14:
        raise ValueError(
            "relative_action must have shape (T, 14); "
            f"got {tuple(relative_action.shape)}"
        )
    if ref_state.dim() != 2 or ref_state.size(-1) != 14:
        raise ValueError(
            f"ref_state must have shape (num_chunks, 14); got {tuple(ref_state.shape)}"
        )
    num_chunks = ref_state.size(0)
    expected_actions = num_chunks * frames_per_chunk
    if relative_action.size(0) != expected_actions:
        raise ValueError(
            "relative_action length does not match ref_state chunks: "
            f"got {relative_action.size(0)}, expected {expected_actions}"
        )
    chunked = relative_action.reshape(num_chunks, frames_per_chunk, 14)
    absolute = chunked.clone()
    absolute[..., list(JOINT_RELATIVE_DIMS)] = (
        chunked[..., list(JOINT_RELATIVE_DIMS)]
        + ref_state[:, None, list(JOINT_RELATIVE_DIMS)]
    )
    absolute[..., list(JOINT_GRIPPER_DIMS)] = chunked[..., list(JOINT_GRIPPER_DIMS)]
    return absolute.reshape(expected_actions, 14)


@torch.no_grad()
def predict_delta_states_with_gt_states(
    bundle,
    dit: torch.nn.Module,
    batch: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, torch.Tensor] | None:
    was_training = dit.training
    dit.eval()
    try:
        latent_frames_per_chunk = int(args.latent_frames_per_chunk)
        num_action_per_block = latent_frames_per_chunk * VAE_TEMPORAL_STRIDE
        action_stats = getattr(args, "_action_stats", None)
        state_stats = getattr(args, "_state_stats", None)
        packed = assemble_dit_inputs(
            batch,
            bundle,
            device,
            drop_text=False,
            prompt_prefix=args.prompt_prefix,
            latent_frames_per_chunk=latent_frames_per_chunk,
            action_stats=action_stats,
            state_stats=state_stats,
        )
        z = packed["z_list"][0].float()
        ctx = packed["ctx_list"][0]
        action_b = packed["action_lat"][0].float()
        state_b = packed["state_lat"][0].float()

        sigma = torch.tensor(0.5, device=device, dtype=torch.float32)
        sigma_action = torch.tensor(0.5, device=device, dtype=torch.float32)
        epsilon = torch.randn_like(z)
        action_epsilon = torch.randn_like(action_b)
        seq_len = compute_seq_len(tuple(z.shape), bundle.patch_size)
        timestep_token, mask = build_per_token_timestep(
            sigma,
            tuple(z.shape),
            seq_len,
            bundle.patch_size,
            bundle.num_train_timesteps,
            device,
        )
        z_t = apply_video_flow_noise(z, epsilon, sigma, mask.to(z.dtype))
        action_t = (1.0 - sigma_action) * action_b + sigma_action * action_epsilon
        pdtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
        with torch.amp.autocast(
            "cuda", dtype=pdtype, enabled=(pdtype == torch.bfloat16)
        ):
            result = dit(
                [z_t.to(pdtype)],
                t=timestep_token,
                context=[ctx.to(pdtype)],
                seq_len=seq_len,
                clean_x=[z.to(pdtype)],
                causal_frame_block_size=latent_frames_per_chunk,
                action_register_input=action_t.unsqueeze(0).to(pdtype),
                state_register_input=state_b.unsqueeze(0).to(pdtype),
                sigma_action_raw=sigma_action.view(1),
                decode_action_register=True,
                num_action_per_block=num_action_per_block,
            )
        action_velocity = result["action_noise_pred"][0].float()
        pred_relative = action_t - sigma_action * action_velocity
        if action_stats is not None:
            pred_relative = denormalize_q99(pred_relative, action_stats)

        raw_state = batch["state"][0].to(device=device, dtype=torch.float32)
        frames_per_chunk = latent_frames_per_chunk * VAE_TEMPORAL_STRIDE
        num_chunks = (int(z.shape[1]) - 1) // latent_frames_per_chunk
        ref_idx = torch.arange(num_chunks, device=device) * frames_per_chunk
        raw_ref_state = raw_state[ref_idx].contiguous()
        pred_future = _ar_chunked_relative_to_absolute_state(
            pred_relative, raw_ref_state, latent_frames_per_chunk, VAE_TEMPORAL_STRIDE
        )
        pred_state = torch.cat([raw_state[:1], pred_future], dim=0)
        gt_state = raw_state[: pred_state.size(0)].to(torch.float32)
        return {
            "gt_state": gt_state.detach().cpu(),
            "pred_state": pred_state.detach().cpu(),
        }
    finally:
        if was_training:
            dit.train()


@torch.no_grad()
def evaluate_loss(
    bundle,
    dit: torch.nn.Module,
    val_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
    rank: int,
    world: int,
) -> dict[str, float]:
    """All-reduced mean validation losses as a dict.

    Returns ``{"total": float, "diff": float, "action": float | nan}``.
    ``total`` matches the training objective after the action coefficient.
    ``diff`` is the diffusion MSE. ``action`` is the register-path denoising
    MSE, or ``nan`` when the run has no register path.
    """
    dit.eval()
    total_losses: list[torch.Tensor] = []
    diff_losses: list[torch.Tensor] = []
    action_losses: list[torch.Tensor] = []
    for batch in val_loader:
        total_loss, log = flow_matching_loss(bundle, dit, batch, args, device)
        total_losses.append(total_loss.detach())
        diff_losses.append(total_loss.new_tensor(log["diff"]).detach())
        if "action" in log:
            action_losses.append(total_loss.new_tensor(log["action"]).detach())
    dit.train()

    def _reduce(stack: list[torch.Tensor]) -> float:
        if not stack:
            return float("nan")
        local = torch.stack(stack).mean()
        if world > 1 and dist.is_initialized():
            global_mean = local.clone()
            dist.all_reduce(global_mean, op=dist.ReduceOp.AVG)
            return float(global_mean.item())
        return float(local.item())

    return {
        "total": _reduce(total_losses),
        "diff": _reduce(diff_losses),
        "action": _reduce(action_losses),
    }


__all__ = ["evaluate_loss", "predict_delta_states_with_gt_states"]
