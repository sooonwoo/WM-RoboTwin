"""Checkpoint helpers for the refactored trainer."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist

from utils.distributed import is_main, maybe_barrier


@torch.no_grad()
def gather_full_state_dict(
    dit: torch.nn.Module,
    world: int,
) -> dict[str, torch.Tensor]:
    if world <= 1:
        return {k: v.detach().cpu() for k, v in dit.state_dict().items()}

    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )

    opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
    return get_model_state_dict(dit, options=opts)


def save_checkpoint(
    out_dir: Path,
    dit: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    epoch: int,
    args: argparse.Namespace,
    world: int,
    rank: int,
    save_full_sd: bool = False,
) -> None:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_state_dict,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"

    opts = StateDictOptions(full_state_dict=False, cpu_offload=True)
    model_sd, optim_sd = get_state_dict(dit, optimizer, options=opts)
    dcp.save(
        state_dict={"model": model_sd, "optim": optim_sd},
        checkpoint_id=str(shards_dir),
    )

    if is_main(rank):
        meta = {
            "step": int(step),
            "epoch": int(epoch),
            "scheduler": scheduler.state_dict(),
            "args": vars(args),
        }
        tmp = out_dir / "meta.pt.tmp"
        torch.save(meta, tmp)
        os.replace(tmp, out_dir / "meta.pt")

    if save_full_sd:
        full_sd = gather_full_state_dict(dit, world)
        if is_main(rank):
            tmp = out_dir / "model_full.pt.tmp"
            torch.save({"model": full_sd, "step": int(step)}, tmp)
            os.replace(tmp, out_dir / "model_full.pt")

    maybe_barrier()


def load_checkpoint(
    ckpt_path: Path,
    dit: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rank: int,
    strict: bool = True,
    reset_lr_schedule: bool = False,
) -> tuple[int, int]:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_state_dict,
        set_model_state_dict,
        set_optimizer_state_dict,
    )

    if ckpt_path.is_dir() and (ckpt_path / "shards").is_dir():
        shards_dir = ckpt_path / "shards"
        opts = StateDictOptions(
            full_state_dict=False,
            cpu_offload=True,
            strict=strict,
        )
        if reset_lr_schedule:
            model_sd = get_model_state_dict(dit, options=opts)
            state = {"model": model_sd}
            dcp.load(state_dict=state, checkpoint_id=str(shards_dir))
            set_model_state_dict(dit, state["model"], options=opts)
            return 0, 0

        model_sd, optim_sd = get_state_dict(dit, optimizer, options=opts)

        model_state = {"model": model_sd}
        dcp.load(state_dict=model_state, checkpoint_id=str(shards_dir))
        set_model_state_dict(dit, model_state["model"], options=opts)

        optim_state = {"optim": optim_sd}
        dcp.load(
            state_dict=optim_state,
            checkpoint_id=str(shards_dir),
            planner=DefaultLoadPlanner(allow_partial_load=True),
        )
        set_optimizer_state_dict(
            dit,
            optimizer,
            optim_state_dict=optim_state["optim"],
            options=opts,
        )

        meta_path = ckpt_path / "meta.pt"
        if not meta_path.is_file():
            raise FileNotFoundError(f"meta.pt missing in {ckpt_path}")
        meta = torch.load(meta_path, map_location="cpu", weights_only=False)
        scheduler.load_state_dict(meta["scheduler"])
        return int(meta["step"]), int(meta["epoch"])

    if ckpt_path.is_file() and ckpt_path.suffix == ".pt":
        if is_main(rank):
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = payload["model"]
            step = int(payload.get("step", 0))
            extra = payload.get("extra") or {}
            epoch = int(extra.get("epoch", 0))
        else:
            sd = {}
            step = 0
            epoch = 0

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            obj = [(step, epoch)]
            dist.broadcast_object_list(obj, src=0)
            step, epoch = obj[0]

        opts = StateDictOptions(
            full_state_dict=True,
            broadcast_from_rank0=True,
            cpu_offload=True,
            strict=strict,
        )
        set_model_state_dict(dit, sd, options=opts)

        if reset_lr_schedule:
            return 0, 0

        for _ in range(step):
            scheduler.step()
        return step, epoch

    raise FileNotFoundError(
        "--resume_from must be a checkpoint directory with shards/ or a .pt file. "
        f"Got: {ckpt_path}"
    )


def load_inference_state_dict(
    model_ckpt: str | Path,
    *,
    cache: bool = True,
) -> dict[str, torch.Tensor]:
    """Return a fine-tuned DiT state_dict for single-process inference.

    Accepts the formats the trainer produces (see :func:`save_checkpoint`):

    - a ``.pt`` file (``{"model": sd, ...}`` or a bare state_dict),
    - a checkpoint directory holding ``model_full.pt`` (loaded directly), or
    - a checkpoint directory holding only a ``shards/`` DCP folder, which is
      converted to a full state_dict on the fly.

    When converting from shards and ``cache`` is set, the consolidated tensors
    are also written back to ``<dir>/model_full.pt`` so later runs skip the
    conversion.
    """
    path = Path(model_ckpt)

    def _model_from_payload(payload: object) -> dict[str, torch.Tensor]:
        sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        if not isinstance(sd, dict):
            raise TypeError(f"Unsupported checkpoint payload: {type(sd)!r}")
        return dict(sd)

    if path.is_file():
        return _model_from_payload(
            torch.load(path, map_location="cpu", weights_only=False)
        )

    if path.is_dir():
        full_path = path / "model_full.pt"
        if full_path.is_file():
            return _model_from_payload(
                torch.load(full_path, map_location="cpu", weights_only=False)
            )

        shards_dir = path / "shards"
        if shards_dir.is_dir():
            return _consolidate_shards(path, shards_dir, cache=cache)

    raise FileNotFoundError(
        "--model_ckpt must be a .pt file, or a checkpoint dir with model_full.pt "
        f"or shards/. Got: {path}"
    )


def _consolidate_shards(
    ckpt_dir: Path,
    shards_dir: Path,
    *,
    cache: bool,
) -> dict[str, torch.Tensor]:
    import tempfile

    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

    print(f"[load] converting DCP shards -> full state_dict: {shards_dir}", flush=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_pt = Path(tmp_dir) / "consolidated.pt"
        dcp_to_torch_save(str(shards_dir), str(tmp_pt))
        payload = torch.load(tmp_pt, map_location="cpu", weights_only=False)
    model_sd = payload["model"] if "model" in payload else payload
    model_sd = {k: v.detach().cpu() for k, v in model_sd.items()}

    if cache:
        step = 0
        meta_path = ckpt_dir / "meta.pt"
        if meta_path.is_file():
            meta = torch.load(meta_path, map_location="cpu", weights_only=False)
            step = int(meta.get("step", 0))
        tmp = ckpt_dir / "model_full.pt.tmp"
        torch.save({"model": model_sd, "step": step}, tmp)
        os.replace(tmp, ckpt_dir / "model_full.pt")
        print(f"[load] cached {ckpt_dir / 'model_full.pt'}", flush=True)
    return model_sd


def prune_old_checkpoints(ckpt_dir: Path, keep_last_n: int) -> None:
    if keep_last_n <= 0 or not ckpt_dir.is_dir():
        return
    dirs = [p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("step_")]
    dirs.sort(key=lambda x: x.stat().st_mtime)
    for old in dirs[:-keep_last_n]:
        try:
            shutil.rmtree(old)
        except OSError:
            pass


__all__ = [
    "gather_full_state_dict",
    "load_checkpoint",
    "load_inference_state_dict",
    "prune_old_checkpoints",
    "save_checkpoint",
]
