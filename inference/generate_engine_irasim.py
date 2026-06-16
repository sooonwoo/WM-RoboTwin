"""Frame-state WM inference (action_input): init frame + instruction + joint state -> video.

For ``--mode action_input`` *bidirectional* checkpoints that condition every
AdaLN gate on per-latent-frame absolute joint states. This is the frame-state
counterpart to :mod:`inference.generate_engine`, which targets the
autoregressive joint-register (action_predict / DreamZero) path instead.

Input sources (``--input_source``):

- ``validation``: the RoboTwin training held-out split (HDF5 -> GT joint state).
- ``data_engine`` / ``policy_evaluator``: track2-style input trees. The episode's
  GT ``joint_action/vector`` is fed as ``frame_state`` and the model renders the
  video; this is a pure render of a given action trajectory (no closed loop).

A flat single-task directory can also be passed directly via ``--source_root``
(``<root>/data/episode*.hdf5`` + ``<root>/instructions/episode*.json``).

The checkpoint is loaded by :func:`inference.common.build_inference_bundle`,
which accepts a consolidated ``model_full.pt`` or converts a ``shards/`` DCP
directory on the fly.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WAN_DIR = PROJECT_ROOT / "Wan2.2"
for import_root in (PROJECT_ROOT, WAN_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "hf" / "ckpts"))
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / "hf" / "ckpts" / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(PROJECT_ROOT / "hf" / "ckpts" / "hub"))

from data.action_utils import load_action_array, load_stats  # noqa: E402
from inference.common import (  # noqa: E402
    EpisodeInput,
    TRACK1_CANONICAL_PREFIX,
    add_common_model_args,
    add_common_sampling_args,
    add_input_source_args,
    atomic_write_json,
    build_inference_bundle,
    cleanup_distributed,
    load_engine_prompt,
    load_episode_first_frame,
    maybe_barrier,
    resolve_input_episodes,
    resolve_output_dir,
    save_video_mp4,
    setup_inference_device,
    validate_basic_generation_args,
    write_model_log,
)
from model.sampling import i2v_sample  # noqa: E402

DEFAULT_STATE_STATS = PROJECT_ROOT / "hf" / "data" / "state_q99_stats_joint.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frame-state (action_input) WM inference: init frame + instruction + joint state."
    )
    add_common_model_args(parser)
    add_input_source_args(parser)
    parser.add_argument(
        "--source_root",
        default=None,
        help=(
            "Optional flat single-task dir (data/episode*.hdf5 + "
            "instructions/episode*.json); overrides --input_source when set."
        ),
    )
    parser.add_argument(
        "--prompt_prefix",
        default=None,
        help="None uses the Track 1 canonical prefix; '' disables prefixing.",
    )
    add_common_sampling_args(parser, include_prompt_prefix=False)
    parser.add_argument(
        "--state_stats_path",
        default=str(DEFAULT_STATE_STATS),
        help="q99 absolute joint-state stats used to normalize frame_state.",
    )
    parser.add_argument(
        "--use_state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Feed the joint-state trajectory as frame_state (off = text+image only).",
    )

    args = parser.parse_args()
    validate_basic_generation_args(args)
    return args


def resolve_prefix(args: argparse.Namespace) -> str:
    if args.prompt_prefix is None:
        return TRACK1_CANONICAL_PREFIX
    return str(args.prompt_prefix)


def collect_flat_episodes(source_root: Path) -> list[EpisodeInput]:
    """Collect episodes from a flat ``<root>/{data,instructions}`` task dir."""
    data_dir = source_root / "data"
    instr_dir = source_root / "instructions"
    if not data_dir.is_dir() or not instr_dir.is_dir():
        raise FileNotFoundError(f"data/ and instructions/ required under {source_root}")
    episodes: list[EpisodeInput] = []
    for hdf5_path in sorted(data_dir.glob("episode*.hdf5")):
        try:
            episode = int(hdf5_path.stem.removeprefix("episode"))
        except ValueError:
            continue
        json_path = instr_dir / f"episode{episode}.json"
        if not json_path.is_file():
            print(f"WARN missing instruction for episode{episode}", file=sys.stderr)
            continue
        episodes.append(
            EpisodeInput(
                task=source_root.name,
                episode=episode,
                instruction_path=json_path,
                hdf5_path=hdf5_path,
                first_frame_png=None,
            )
        )
    return sorted(episodes, key=lambda e: e.episode)


def load_state_resampled(hdf5_path: Path, num_frames: int) -> torch.Tensor:
    raw = load_action_array(hdf5_path, source="joint")
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")
    if raw.shape[0] != num_frames:
        idx = np.linspace(0, raw.shape[0] - 1, num=num_frames).round().astype(np.int64)
        raw = raw[idx]
    return torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32))


def serializable_args(args: argparse.Namespace) -> dict:
    return {key: value for key, value in vars(args).items() if not key.startswith("_")}


def main() -> None:
    args = parse_args()
    args.frame_state_mode = bool(args.use_state)
    if args.use_state and not Path(args.state_stats_path).is_file():
        raise FileNotFoundError(f"state stats missing: {args.state_stats_path}")
    args._state_stats = load_stats(args.state_stats_path) if args.use_state else None

    rank, world, device = setup_inference_device()
    main_proc = rank == 0
    output_dir = resolve_output_dir(args, rank, world, prefix="action_input_")
    videos_dir = output_dir / "videos"
    meta_dir = output_dir / "meta"

    effective_prefix = resolve_prefix(args)
    if main_proc:
        videos_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            output_dir / "resolved_eval_config.json", serializable_args(args)
        )
        write_model_log(
            output_dir,
            args,
            title="WorldArena frame-state WM (action_input) inference run",
            extra_lines=[
                f"input_source:      {args.input_source}",
                f"source_root:       {args.source_root}",
                f"camera:            {args.camera}",
                f"use_state:         {args.use_state}",
                f"state_stats_path:  {args.state_stats_path}",
                f"effective_prefix:  {effective_prefix!r}",
            ],
        )
        print(f"[output_dir] {output_dir}", flush=True)
    maybe_barrier()

    if args.source_root:
        episodes = collect_flat_episodes(Path(args.source_root))
    else:
        episodes = resolve_input_episodes(args)
    if args.limit > 0:
        episodes = episodes[: args.limit]
    if not episodes:
        if main_proc:
            print("No episodes found for the selected input source", file=sys.stderr)
        cleanup_distributed(world)
        return

    my_episodes = episodes[rank::world]
    if main_proc:
        print(
            f"world_size={world} total_episodes={len(episodes)} "
            f"per_rank={len(my_episodes)} out={output_dir}",
            flush=True,
        )
        print(f"[prefix] effective: {effective_prefix!r}", flush=True)

    bundle = build_inference_bundle(args, device)

    print(f"[rank {rank}] generating {len(my_episodes)} episodes", flush=True)
    start_time = time.time()
    rendered = 0
    skipped = 0
    for index, rec in enumerate(my_episodes):
        out_path = videos_dir / f"{rec.task}_episode{rec.episode}.mp4"
        if out_path.exists() and out_path.stat().st_size > 0 and not args.overwrite:
            skipped += 1
            continue

        raw_prompt = load_engine_prompt(rec.instruction_path)
        if not raw_prompt:
            print(f"[rank {rank}] WARN empty prompt for {out_path.stem}", flush=True)
            continue
        prompt = (
            f"{effective_prefix} {raw_prompt}".strip()
            if effective_prefix
            else raw_prompt
        )

        try:
            image = load_episode_first_frame(rec, args.camera)
            state = (
                load_state_resampled(rec.hdf5_path, int(args.num_frames))
                if args.use_state and rec.hdf5_path is not None
                else None
            )
            video = i2v_sample(
                inf_model=bundle.dit,
                bundle=bundle,
                prompt=prompt,
                image=image,
                args=args,
                device=device,
                seed=args.seed,
                frame_count=int(args.num_frames),
                state=state,
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"[rank {rank}] {rec.task}/episode{rec.episode} failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
            continue

        save_video_mp4(video, args.validation_fps, out_path)
        atomic_write_json(
            meta_dir / f"{rec.task}_episode{rec.episode}.json",
            {
                "prompt": prompt,
                "raw_prompt": raw_prompt,
                "task": rec.task,
                "episode": rec.episode,
                "source_hdf5": str(rec.hdf5_path) if rec.hdf5_path else None,
                "num_frames": int(video.shape[1]),
                "requested_num_frames": int(args.num_frames),
                "height": int(args.height),
                "width": int(args.width),
                "camera": args.camera,
                "use_state": bool(args.use_state and rec.hdf5_path is not None),
                "input_source": args.input_source,
                "seed": int(args.seed),
                "model_ckpt": str(args.model_ckpt),
            },
        )

        rendered += 1
        elapsed = time.time() - start_time
        rate = rendered / elapsed if elapsed > 0 else 0.0
        remaining = (
            (len(my_episodes) - (index + 1)) / rate if rate > 0 else float("inf")
        )
        print(
            f"[rank {rank}] {index + 1}/{len(my_episodes)} {out_path.stem} "
            f"({rate:.2f} ep/s, ~{remaining / 60:.1f} min left) -> {out_path.name}",
            flush=True,
        )

    print(
        f"[rank {rank}] done in {(time.time() - start_time) / 60:.1f} min "
        f"(rendered {rendered}, skipped {skipped})",
        flush=True,
    )
    cleanup_distributed(world)


if __name__ == "__main__":
    main()
