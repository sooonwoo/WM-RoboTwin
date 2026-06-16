"""Compute DreamZero q99 stats for RoboTwin joint action/state streams.

Typical World Action Model setup::

    python -m data.compute_action_stats --kind action --ar_chunked
    python -m data.compute_action_stats --kind state --ar_chunked

Action stats are computed after converting non-gripper joint dims to the
chunk-start-relative representation used by the ar_chunked register path.
Gripper dims stay absolute, matching DreamZero's joint-relative/gripper-absolute
convention.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.action_utils import (  # noqa: E402
    JOINT_GRIPPER_DIMS,
    compute_q99_stats,
    load_action_array,
    save_stats,
    to_relative_joint_action,
)
from data.dataset import _sample_clip_indices  # noqa: E402


EMBODIMENT = "aloha-agilex_clean_50"
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "hf" / "data" / "train"
VAE_TEMPORAL_STRIDE = 4


def _scan_hdf5_paths(
    root: str | Path,
    embodiment: str = EMBODIMENT,
    tasks: list[str] | None = None,
) -> list[Path]:
    root = Path(root)
    if tasks is None:
        tasks = sorted(p.name for p in root.iterdir() if p.is_dir())
    paths: list[Path] = []
    for task in tasks:
        data_dir = root / task / embodiment / "data"
        if not data_dir.is_dir():
            continue
        paths.extend(sorted(data_dir.glob("episode*.hdf5")))
    return paths


def _validate_temporal_args(
    num_frames: int, latent_frames_per_chunk: int, stride: int
) -> None:
    if num_frames < 1:
        raise ValueError("--num_frames must be positive")
    if (num_frames - 1) % stride != 0:
        raise ValueError("--num_frames must satisfy (num_frames - 1) % 4 == 0")
    latent_frames = (num_frames - 1) // stride + 1
    if latent_frames_per_chunk < 1:
        raise ValueError("--latent_frames_per_chunk must be >= 1")
    if (latent_frames - 1) % latent_frames_per_chunk != 0:
        raise ValueError(
            "ar_chunked stats require (latent_frames - 1) divisible by "
            f"--latent_frames_per_chunk; got latent_frames={latent_frames}, "
            f"latent_frames_per_chunk={latent_frames_per_chunk}"
        )


def _iter_window_starts(
    total_frames: int,
    num_frames: int,
    *,
    window_stride: int,
    max_windows_per_episode: int,
) -> list[int]:
    if total_frames <= num_frames:
        return [0]
    max_start = total_frames - num_frames
    stride = max(1, int(window_stride))
    starts = list(range(0, max_start + 1, stride))
    if starts[-1] != max_start:
        starts.append(max_start)
    if max_windows_per_episode > 0 and len(starts) > max_windows_per_episode:
        pick = np.linspace(0, len(starts) - 1, max_windows_per_episode)
        starts = [starts[int(round(i))] for i in pick]
    return starts


def _iter_selected_indices(
    total_frames: int,
    *,
    num_frames: int,
    clip_sampling: str,
    window_stride: int,
    max_windows_per_episode: int,
) -> list[np.ndarray]:
    if clip_sampling == "uniform":
        return [
            _sample_clip_indices(
                total_frames,
                num_frames,
                pad_short=True,
                clip_sampling="uniform",
            )
        ]
    if clip_sampling != "window":
        raise ValueError(f"unknown clip_sampling: {clip_sampling!r}")
    return [
        _sample_clip_indices(
            total_frames,
            num_frames,
            pad_short=True,
            clip_sampling="window",
            window_start=start,
        )
        for start in _iter_window_starts(
            total_frames,
            num_frames,
            window_stride=window_stride,
            max_windows_per_episode=max_windows_per_episode,
        )
    ]


def _ar_chunk_refs(
    selected: np.ndarray, latent_frames_per_chunk: int, stride: int
) -> np.ndarray:
    latent_frames = (selected.shape[0] - 1) // stride + 1
    frames_per_chunk = latent_frames_per_chunk * stride
    num_chunks = (latent_frames - 1) // latent_frames_per_chunk
    ref_idx = np.arange(num_chunks, dtype=np.int64) * frames_per_chunk
    return selected[ref_idx]


def _ar_chunk_relative_actions(
    selected: np.ndarray,
    latent_frames_per_chunk: int,
    stride: int,
) -> np.ndarray:
    latent_frames = (selected.shape[0] - 1) // stride + 1
    frames_per_chunk = latent_frames_per_chunk * stride
    num_chunks = (latent_frames - 1) // latent_frames_per_chunk
    expected_frames = num_chunks * frames_per_chunk + 1
    selected = selected[:expected_frames]
    refs = _ar_chunk_refs(selected, latent_frames_per_chunk, stride)
    targets = selected[1:expected_frames].reshape(num_chunks, frames_per_chunk, 14)
    relative = to_relative_joint_action(targets, refs[:, None, :])
    relative[..., list(JOINT_GRIPPER_DIMS)] = targets[..., list(JOINT_GRIPPER_DIMS)]
    return relative.reshape(-1, 14)


def _default_output_path(args: argparse.Namespace) -> Path:
    root = Path(args.root).resolve().parent
    if args.kind == "state":
        return root / "state_q99_stats_joint.json"
    if args.ar_chunked:
        return root / "action_q99_stats_joint_ar_chunked.json"
    if args.relative_joint_actions:
        return root / "action_q99_stats_joint_relative.json"
    return root / "action_q99_stats_joint.json"


def _collect_arrays(args: argparse.Namespace) -> tuple[list[np.ndarray], str, bool]:
    hdf5_paths = _scan_hdf5_paths(Path(args.root), args.embodiment, args.tasks)
    if args.max_episodes > 0:
        hdf5_paths = hdf5_paths[: args.max_episodes]
    if not hdf5_paths:
        raise SystemExit(f"No HDF5 episodes under {args.root}")

    arrays: list[np.ndarray] = []
    for hdf5_path in hdf5_paths:
        joint = load_action_array(hdf5_path, source="joint")
        selections = _iter_selected_indices(
            joint.shape[0],
            num_frames=args.num_frames,
            clip_sampling=args.clip_sampling,
            window_stride=args.window_stride,
            max_windows_per_episode=args.max_windows_per_episode,
        )
        for sel in selections:
            selected = joint[np.clip(sel, 0, joint.shape[0] - 1)]
            if args.kind == "state":
                arrays.append(
                    _ar_chunk_refs(
                        selected,
                        args.latent_frames_per_chunk,
                        VAE_TEMPORAL_STRIDE,
                    )
                    if args.ar_chunked
                    else selected
                )
            elif args.ar_chunked:
                arrays.append(
                    _ar_chunk_relative_actions(
                        selected,
                        args.latent_frames_per_chunk,
                        VAE_TEMPORAL_STRIDE,
                    )
                )
            elif args.relative_joint_actions:
                arrays.append(to_relative_joint_action(selected, selected[0]))
            else:
                arrays.append(selected)

    if args.kind == "state":
        reference = "ar_chunk_start" if args.ar_chunked else None
        relative = False
    elif args.ar_chunked:
        reference = "ar_chunk_start"
        relative = True
    elif args.relative_joint_actions:
        reference = "clip_first"
        relative = True
    else:
        reference = None
        relative = False
    return arrays, reference, relative


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--root", default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--embodiment", default=EMBODIMENT)
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--kind", choices=["action", "state"], default="action")
    p.add_argument("--out", default=None)
    p.add_argument("--num_frames", type=int, default=121)
    p.add_argument("--clip_sampling", choices=["uniform", "window"], default="uniform")
    p.add_argument("--window_stride", type=int, default=1)
    p.add_argument("--max_windows_per_episode", type=int, default=0)
    p.add_argument("--max_episodes", type=int, default=0)
    p.add_argument("--ar_chunked", action="store_true")
    p.add_argument("--latent_frames_per_chunk", type=int, default=2)
    p.add_argument(
        "--relative_joint_actions",
        action="store_true",
        help=(
            "For non-ar action stats, subtract selected[0] on non-gripper "
            "joint dims and keep grippers absolute. --ar_chunked implies this."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.ar_chunked:
        _validate_temporal_args(
            args.num_frames,
            args.latent_frames_per_chunk,
            VAE_TEMPORAL_STRIDE,
        )
    if args.kind == "state" and args.relative_joint_actions:
        raise SystemExit(
            "--relative_joint_actions is only meaningful for --kind action"
        )

    arrays, reference, relative = _collect_arrays(args)
    if not arrays:
        raise SystemExit("No joint_action/vector arrays found for stats")
    stats = compute_q99_stats(
        arrays,
        source="joint",
        kind=args.kind,
        relative_joint_actions=relative,
        reference=reference,
    )
    out_path = Path(args.out) if args.out is not None else _default_output_path(args)
    save_stats(stats, out_path)
    print(f"saved {out_path}")
    print(f"  kind={stats.kind} reference={stats.reference} count={stats.count}")
    print(f"  q01={np.round(stats.q01, 4).tolist()}")
    print(f"  q99={np.round(stats.q99, 4).tolist()}")


if __name__ == "__main__":
    main()
