"""Training and validation loop helpers."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import torch
import wandb
from torch.utils.data import DataLoader

from loss.flow_matching import flow_matching_loss
from loss.validation import evaluate_loss, predict_delta_states_with_gt_states
from model.sampling import generate_validation_videos
from utils.distributed import is_main


def train_one_epoch(
    *,
    args,
    bundle,
    dit: torch.nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    rank: int,
    epoch: int,
    micro_step: int,
    global_step: int,
    use_wandb: bool = False,
) -> tuple[int, int]:
    loss_acc = 0.0
    diff_acc = 0.0
    action_acc = 0.0
    action_count = 0
    loss_count = 0
    last_log_t = time.time()

    for batch in train_loader:
        drop_text = (
            args.text_dropout > 0
            and torch.rand(1, device=device).item() < args.text_dropout
        )
        loss, logs = flow_matching_loss(
            bundle,
            dit,
            batch,
            args,
            device,
            drop_text=drop_text,
        )
        (loss / args.gradient_accumulation_steps).backward()

        loss_acc += float(logs["total"])
        diff_acc += float(logs["diff"])
        if "action" in logs:
            action_acc += float(logs["action"])
            action_count += 1
        loss_count += 1
        micro_step += 1

        if micro_step % args.gradient_accumulation_steps != 0:
            continue

        if args.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(dit.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

        if global_step % args.logging_steps == 0 and is_main(rank):
            dt = time.time() - last_log_t
            avg_loss = loss_acc / max(1, loss_count)
            avg_diff = diff_acc / max(1, loss_count)
            avg_action = action_acc / action_count if action_count else None
            lr = scheduler.get_last_lr()[0]
            extra = f" action={avg_action:.4f}" if avg_action is not None else ""
            print(
                f"[rank0] step={global_step:>7d} epoch={epoch:>3d} "
                f"loss={avg_loss:.4f} diff={avg_diff:.4f}{extra} "
                f"lr={lr:.2e} "
                f"steps/s={args.logging_steps / max(dt, 1e-6):.2f}",
                flush=True,
            )
            if use_wandb:
                payload = {
                    "train/loss": avg_loss,
                    "train/diff_loss": avg_diff,
                    "train/lr": lr,
                    "train/epoch": epoch,
                }
                if avg_action is not None:
                    payload["train/action_loss"] = avg_action
                wandb.log(payload, step=global_step)
            loss_acc = 0.0
            diff_acc = 0.0
            action_acc = 0.0
            action_count = 0
            loss_count = 0
            last_log_t = time.time()

    return micro_step, global_step


def _plot_state_prediction(
    gt_state: torch.Tensor,
    pred_state: torch.Tensor,
    path: Path,
) -> Path | None:
    frames = min(int(gt_state.size(0)), int(pred_state.size(0)))
    dims = min(int(gt_state.size(1)), int(pred_state.size(1)), 14)
    gt = gt_state[:frames, :dims].detach().to(torch.float32).cpu()
    pred = pred_state[:frames, :dims].detach().to(torch.float32).cpu()
    x = list(range(frames))

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    groups = [(0, min(7, dims), "left arm + gripper"), (7, dims, "right arm + gripper")]
    for ax, (lo, hi, title) in zip(axes, groups):
        for dim in range(lo, hi):
            color = f"C{dim - lo}"
            ax.plot(
                x, gt[:, dim].numpy(), color=color, linewidth=1.4, label=f"d{dim} gt"
            )
            ax.plot(
                x,
                pred[:, dim].numpy(),
                color=color,
                linewidth=1.0,
                linestyle="--",
                label=f"d{dim} pred",
            )
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=4, fontsize=7, loc="upper right")
    axes[-1].set_xlabel("selected video frame")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _validation_state_plot(
    *,
    args,
    bundle,
    dit: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    rank: int,
    epoch: int,
    global_step: int,
) -> Path | None:
    try:
        batch = next(iter(val_loader))
    except StopIteration:
        return None
    state_plot = predict_delta_states_with_gt_states(bundle, dit, batch, args, device)
    if state_plot is None or not is_main(rank):
        return None
    plot_dir = (
        Path(args.output_dir)
        / "validation"
        / f"epoch_{int(epoch):04d}_step_{int(global_step):08d}"
    )
    return _plot_state_prediction(
        state_plot["gt_state"],
        state_plot["pred_state"],
        plot_dir / "state_pred_plot_using_gt.png",
    )


def _validation_rollout_state_plot(
    *,
    args,
    samples: list[dict],
    rank: int,
    epoch: int,
    global_step: int,
) -> Path | None:
    if not is_main(rank):
        return None
    for sample in samples:
        gt_state = sample.get("gt_state")
        pred_state = sample.get("pred_state")
        if gt_state is None or pred_state is None:
            continue
        plot_dir = (
            Path(args.output_dir)
            / "validation"
            / f"epoch_{int(epoch):04d}_step_{int(global_step):08d}"
        )
        return _plot_state_prediction(
            gt_state,
            pred_state,
            plot_dir / "state_pred_plot.png",
        )
    return None


def _generate_validation_artifacts(
    *,
    args,
    bundle,
    dit: torch.nn.Module,
    val_loader: DataLoader,
    val_gen_samples: list[dict],
    device: torch.device,
    rank: int,
    world: int,
    epoch: int,
    global_step: int,
    should_generate_samples: bool,
) -> dict:
    samples = (
        generate_validation_videos(
            bundle,
            dit,
            val_gen_samples,
            args,
            device,
            rank,
            world,
            epoch=epoch,
            global_step=global_step,
        )
        if should_generate_samples
        else []
    )

    register_active = should_generate_samples and args.mode == "action_predict"
    is_autoregressive = str(getattr(args, "arch", "bidirectional")) == "autoregressive"
    state_pred_plot_using_gt_path = None
    state_pred_plot_path = None
    # The GT-teacher-forcing state plot is autoregressive-only; the
    # predicted-rollout state plot works for both arches (bidirectional
    # action_predict decodes its one-shot predicted action into a state
    # trajectory).
    if register_active and is_autoregressive:
        state_pred_plot_using_gt_path = _validation_state_plot(
            args=args,
            bundle=bundle,
            dit=dit,
            val_loader=val_loader,
            device=device,
            rank=rank,
            epoch=epoch,
            global_step=global_step,
        )
    if register_active:
        state_pred_plot_path = _validation_rollout_state_plot(
            args=args,
            samples=samples,
            rank=rank,
            epoch=epoch,
            global_step=global_step,
        )
    return {
        "samples": samples,
        "state_pred_plot_using_gt": state_pred_plot_using_gt_path,
        "state_pred_plot": state_pred_plot_path,
    }


def validate_and_log(
    *,
    args,
    bundle,
    dit: torch.nn.Module,
    val_loader: DataLoader,
    val_gen_samples: list[dict],
    device: torch.device,
    rank: int,
    world: int,
    epoch: int,
    global_step: int,
    validation_count: int,
    should_generate_samples: bool,
    use_wandb: bool,
    log: Callable[[str], None],
) -> int:
    metrics = evaluate_loss(bundle, dit, val_loader, args, device, rank, world)
    val_diff = metrics["diff"]
    val_action = metrics.get("action", float("nan"))
    artifacts = _generate_validation_artifacts(
        args=args,
        bundle=bundle,
        dit=dit,
        val_loader=val_loader,
        val_gen_samples=val_gen_samples,
        device=device,
        rank=rank,
        world=world,
        epoch=epoch,
        global_step=global_step,
        should_generate_samples=should_generate_samples,
    )
    samples = artifacts["samples"]
    state_pred_plot_using_gt_path = artifacts["state_pred_plot_using_gt"]
    state_pred_plot_path = artifacts["state_pred_plot"]
    gen_mses = [
        float(sample["gen_mse"])
        for sample in samples
        if sample.get("gen_mse") is not None
    ]
    val_gen_mse = sum(gen_mses) / len(gen_mses) if gen_mses else None
    action_part = (
        f" val_action={float(val_action):.4f}"
        if not torch.isnan(torch.tensor(val_action))
        else ""
    )
    if val_gen_mse is None:
        log(f"epoch={epoch} val_diff={val_diff:.4f}{action_part}")
    else:
        log(
            f"epoch={epoch} val_diff={val_diff:.4f}{action_part} "
            f"val_gen_mse={val_gen_mse:.4f}"
        )

    if use_wandb:
        logs = {
            "val/diff": val_diff,
            "val/loss": metrics["total"],
            "val/epoch": epoch,
        }
        if not torch.isnan(torch.tensor(val_action)):
            logs["val/action_loss"] = float(val_action)
        if state_pred_plot_using_gt_path is not None:
            logs["val/state_pred_plot_using_gt"] = wandb.Image(
                str(state_pred_plot_using_gt_path)
            )
        if state_pred_plot_path is not None:
            logs["val/state_pred_plot"] = wandb.Image(str(state_pred_plot_path))
        if val_gen_mse is not None:
            logs["val/gen_mse"] = val_gen_mse
        upload_gt_videos = validation_count == 0
        for i, sample in enumerate(samples):
            prompt = sample["prompt"]
            logs[f"samples/video_{i}"] = wandb.Video(
                sample["gen"],
                fps=args.validation_fps,
                format="mp4",
                caption=prompt,
            )
            if upload_gt_videos and sample.get("gt") is not None:
                logs[f"samples/gt_video_{i}"] = wandb.Video(
                    sample["gt"],
                    fps=args.validation_fps,
                    format="mp4",
                    caption=f"GT - {prompt}",
                )
        wandb.log(logs, step=global_step)

    dit.train()
    return validation_count + 1


__all__ = ["train_one_epoch", "validate_and_log"]
