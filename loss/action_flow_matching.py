"""Action/state register helpers for ar_chunked flow-matching training."""

from __future__ import annotations

from dataclasses import dataclass

import torch


VAE_TEMPORAL_STRIDE = 4


@dataclass(frozen=True)
class RegisterLossTargets:
    action_clean: torch.Tensor
    action_epsilon: torch.Tensor


def _validate_action_register_length(
    action: torch.Tensor,
    latent_frames: int,
) -> None:
    expected_actions = (latent_frames - 1) * VAE_TEMPORAL_STRIDE
    if action.size(0) != expected_actions:
        raise ValueError(
            "ar_chunked action register length mismatch: "
            f"got {action.size(0)}, expected {expected_actions}"
        )


def _validate_ar_chunked_state_length(
    state: torch.Tensor,
    latent_frames: int,
    latent_frames_per_chunk: int,
) -> None:
    expected_states = (latent_frames - 1) // latent_frames_per_chunk
    if state.size(0) != expected_states:
        raise ValueError(
            "ar_chunked state register length mismatch: "
            f"got {state.size(0)}, expected {expected_states}"
        )


def prepare_register_forward_kwargs(
    *,
    action_b: torch.Tensor,
    state_b: torch.Tensor | None,
    sigma_action: torch.Tensor,
    latent_frames: int,
    latent_frames_per_chunk: int,
    dtype: torch.dtype,
) -> tuple[dict[str, object], RegisterLossTargets]:
    _validate_action_register_length(action_b, latent_frames)
    if state_b is None:
        raise RuntimeError("ar_chunked register path requires state_lat")
    _validate_ar_chunked_state_length(state_b, latent_frames, latent_frames_per_chunk)

    action_epsilon = torch.randn_like(action_b)
    action_t = (1.0 - sigma_action) * action_b + sigma_action * action_epsilon

    kwargs = {
        "action_register_input": action_t.unsqueeze(0).to(dtype),
        "state_register_input": state_b.unsqueeze(0).to(dtype),
        "sigma_action_raw": sigma_action.unsqueeze(0),
        "decode_action_register": True,
        "num_action_per_block": latent_frames_per_chunk * VAE_TEMPORAL_STRIDE,
    }
    targets = RegisterLossTargets(
        action_clean=action_b,
        action_epsilon=action_epsilon,
    )
    return kwargs, targets


def compute_register_losses(
    result: dict,
    targets: RegisterLossTargets,
) -> torch.Tensor:
    action_noise_pred = result["action_noise_pred"]
    action_target = (targets.action_epsilon - targets.action_clean).to(
        action_noise_pred.dtype
    )
    return (action_noise_pred[0].float() - action_target.float()).pow(2).mean()


__all__ = [
    "compute_register_losses",
    "prepare_register_forward_kwargs",
]
