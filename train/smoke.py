"""Smoke-test helpers for the RoboTwin trainer."""

from __future__ import annotations

import importlib
from pathlib import Path

import torch
import torch.distributed as dist

from data.data_loader import build_loaders


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WAN_CODE_ROOT = PROJECT_ROOT / "Wan2.2"


def run_smoke_test(args, rank: int, world: int, device: torch.device, log) -> None:
    """Validate the launch path without loading the 5B model or writing checkpoints."""
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Wan checkpoint dir not found: {ckpt_dir}")

    required = [
        "config.json",
        "diffusion_pytorch_model.safetensors.index.json",
        "Wan2.2_VAE.pth",
        "models_t5_umt5-xxl-enc-bf16.pth",
    ]
    missing = [name for name in required if not (ckpt_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Wan checkpoint dir is missing required files: {missing}"
        )

    wan_model_module = importlib.import_module("wan.modules.model")
    wan_model_path = Path(wan_model_module.__file__).resolve()
    if WAN_CODE_ROOT.as_posix() not in wan_model_path.as_posix():
        raise RuntimeError(
            f"WanModel is not loaded from local Wan2.2 folder: {wan_model_path}"
        )

    train_loader, val_loader, train_sampler = build_loaders(args, rank, world)
    rank_info = {"rank": rank, "device": str(device)}
    if dist.is_available() and dist.is_initialized():
        gathered: list[dict | None] = [None for _ in range(world)]
        dist.all_gather_object(gathered, rank_info)
        rank_devices = ",".join(
            f"{item['rank']}:{item['device']}" for item in gathered if item
        )
    else:
        rank_devices = f"{rank}:{device}"

    batch = next(iter(train_loader))
    shape_parts = [f"video_shape={tuple(batch['video'].shape)}"]
    if "state" in batch:
        shape_parts.append(f"state_shape={tuple(batch['state'].shape)}")
    if "action" in batch:
        shape_parts.append(f"action_shape={tuple(batch['action'].shape)}")

    log(
        "smoke_test=ok "
        f"mode={args.mode} arch={args.arch} "
        f"world={world} rank_devices={rank_devices} "
        f"wan_model={wan_model_path.relative_to(PROJECT_ROOT)} "
        f"#train={len(train_loader.dataset)} #val={len(val_loader.dataset)} "
        f"distributed_sampler={train_sampler is not None} " + " ".join(shape_parts)
    )


__all__ = ["run_smoke_test"]
