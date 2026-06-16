"""Entrypoint for fine-tuning a Video World Model with Wan2.2 on RoboTwin.

The actual work lives in small modules under this project. This file is
kept as the launchable orchestration layer.

Launch examples:
    python -m train.main --mode video
    torchrun --standalone --nproc_per_node=8 -m train.main --mode action_predict
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.distributed as dist

from data.action_utils import load_stats
from data.data_loader import build_loaders
from model.sampling import pick_validation_prompts
from model.wan_bundle import build_model
from train.config import parse_args
from train.optim import build_optimizer_and_scheduler
from train.smoke import run_smoke_test
from train.trainer import train_one_epoch, validate_and_log
from utils.checkpoint import (
    load_checkpoint,
    prune_old_checkpoints,
    save_checkpoint,
)
from utils.distributed import (
    is_main,
    maybe_barrier,
    seed_everything,
    setup_distributed,
)
from utils.logging import finish_wandb, init_wandb, rank0_logger


def _default_action_stats_path(args) -> Path:
    stats_root = Path(args.data_root).resolve().parent
    return stats_root / "action_q99_stats_joint_ar_chunked.json"


def _default_state_stats_path(args) -> Path:
    stats_root = Path(args.data_root).resolve().parent
    return stats_root / "state_q99_stats_joint.json"


def _prepare_action_processing(args) -> None:
    if args.mode == "video":
        return

    state_stats_path = (
        Path(args.state_stats_path)
        if args.state_stats_path is not None
        else _default_state_stats_path(args)
    )

    if args.mode == "action_input":
        # Frame-level conditioning only needs absolute joint-state stats.
        if not state_stats_path.is_file():
            state_cmd = (
                "python -m data.compute_action_stats "
                f"--root {args.data_root} --kind state "
                f"--clip_sampling {args.clip_sampling} "
                f"--num_frames {args.num_train_frames}"
            )
            raise FileNotFoundError(
                "q99 state stats are required for --mode action_input. "
                f"Missing: {state_stats_path}. Build them with:\n  {state_cmd}"
            )
        args._action_stats = None
        args._state_stats = load_stats(state_stats_path)
        args.state_stats_path = str(state_stats_path)
        return

    action_stats_path = (
        Path(args.action_stats_path)
        if args.action_stats_path is not None
        else _default_action_stats_path(args)
    )
    missing = [p for p in (action_stats_path, state_stats_path) if not p.is_file()]
    if missing:
        # Bidirectional action_predict denoises the whole action sequence relative to the
        # first frame (one block), so its q99 stats must be computed with a
        # single chunk spanning the clip, not the autoregressive chunk size.
        if args.arch == "bidirectional":
            stats_chunk = (args.num_train_frames - 1) // 4
        else:
            stats_chunk = args.latent_frames_per_chunk
        action_cmd = (
            "python -m data.compute_action_stats "
            f"--root {args.data_root} --kind action --ar_chunked "
            f"--clip_sampling {args.clip_sampling} "
            f"--num_frames {args.num_train_frames} "
            f"--latent_frames_per_chunk {stats_chunk}"
        )
        state_cmd = (
            "python -m data.compute_action_stats "
            f"--root {args.data_root} --kind state --ar_chunked "
            f"--clip_sampling {args.clip_sampling} "
            f"--num_frames {args.num_train_frames} "
            f"--latent_frames_per_chunk {stats_chunk}"
        )
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            "DreamZero q99 stats are required for --mode action_predict. "
            f"Missing: {missing_str}. Build them with:\n"
            f"  {action_cmd}\n"
            f"  {state_cmd}"
        )

    args._action_stats = load_stats(action_stats_path)
    args._state_stats = load_stats(state_stats_path)
    args.action_stats_path = str(action_stats_path)
    args.state_stats_path = str(state_stats_path)


def main() -> None:
    rank, world, local_rank = setup_distributed()
    args = parse_args(rank, world)
    device = (
        torch.device("cuda", local_rank)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    seed_everything(args.seed, rank)

    log = rank0_logger(rank)
    _prepare_action_processing(args)

    if args.smoke_test:
        run_smoke_test(args, rank, world, device, log)
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    out_dir = Path(args.output_dir)
    ckpt_root = out_dir / "checkpoints"
    if is_main(rank):
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_root.mkdir(parents=True, exist_ok=True)
    maybe_barrier()

    log(f"world={world} device={device} ckpt_dir={args.ckpt_dir}")

    bundle, dit = build_model(args, device, world)
    train_loader, val_loader, train_sampler = build_loaders(args, rank, world)

    should_generate_samples = (
        args.num_validation_videos > 0 and args.report_to == "wandb"
    )

    val_gen_samples: list[dict] = []
    if should_generate_samples:
        val_gen_samples = pick_validation_prompts(
            val_dataset=val_loader.dataset,
            num_samples=args.num_validation_videos,
            prompt_prefix=args.prompt_prefix,
            num_frames=args.num_val_frames,
            clip_sampling=args.clip_sampling,
        )

    optimizer, scheduler, steps_per_epoch, max_train_steps = (
        build_optimizer_and_scheduler(args, dit, train_loader)
    )

    start_epoch = 1
    global_step = 0
    if args.resume_from:
        resume_path = Path(args.resume_from)
        mode = "weights-only" if args.reset_lr_schedule else "full"
        log(f"resuming from {resume_path} [{mode}]")
        global_step, last_epoch = load_checkpoint(
            resume_path,
            dit,
            optimizer,
            scheduler,
            rank,
            strict=args.strict_load,
            reset_lr_schedule=args.reset_lr_schedule,
        )
        if args.reset_lr_schedule:
            global_step, last_epoch = 0, 0
        start_epoch = last_epoch + 1

    use_wandb = init_wandb(
        args,
        out_dir,
        enabled=(args.report_to == "wandb" and is_main(rank)),
    )

    log(
        f"#train={len(train_loader.dataset)} #val={len(val_loader.dataset)} "
        f"epochs={args.num_train_epochs} steps/epoch={steps_per_epoch} "
        f"max_steps={max_train_steps} batch={args.batch_size} "
        f"grad_accum={args.gradient_accumulation_steps} "
        f"arch={args.arch} clip_sampling={args.clip_sampling} "
        f"latent_frames_per_chunk={args.latent_frames_per_chunk}"
    )

    optimizer.zero_grad(set_to_none=True)
    micro_step = global_step * args.gradient_accumulation_steps
    validation_count = 0
    if args.validate_before_training:
        validation_count = validate_and_log(
            args=args,
            bundle=bundle,
            dit=dit,
            val_loader=val_loader,
            val_gen_samples=val_gen_samples,
            device=device,
            rank=rank,
            world=world,
            epoch=start_epoch - 1,
            global_step=global_step,
            validation_count=validation_count,
            should_generate_samples=should_generate_samples,
            use_wandb=use_wandb,
            log=log,
        )

    for epoch in range(start_epoch, args.num_train_epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        micro_step, global_step = train_one_epoch(
            args=args,
            bundle=bundle,
            dit=dit,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            rank=rank,
            epoch=epoch,
            micro_step=micro_step,
            global_step=global_step,
            use_wandb=use_wandb,
        )

        if epoch % args.validate_every_n_epochs == 0:
            validation_count = validate_and_log(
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
                validation_count=validation_count,
                should_generate_samples=should_generate_samples,
                use_wandb=use_wandb,
                log=log,
            )

        if epoch % args.save_every_n_epochs == 0:
            ckpt_path = ckpt_root / f"step_{global_step:08d}"
            save_checkpoint(
                ckpt_path,
                dit,
                optimizer,
                scheduler,
                step=global_step,
                epoch=epoch,
                args=args,
                world=world,
                rank=rank,
                save_full_sd=False,
            )
            log(f"saved {ckpt_path}")
            if is_main(rank):
                prune_old_checkpoints(ckpt_root, args.keep_last_n)
            maybe_barrier()

    final_path = ckpt_root / "final"
    save_checkpoint(
        final_path,
        dit,
        optimizer,
        scheduler,
        step=global_step,
        epoch=args.num_train_epochs,
        args=args,
        world=world,
        rank=rank,
        save_full_sd=args.save_full_sd_at_final,
    )
    log(f"saved {final_path}")

    finish_wandb(use_wandb)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
