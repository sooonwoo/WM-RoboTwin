"""Shared helpers for refactored Robotwin inference scripts."""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from data.action_utils import ACTION_DIMS
from data.data_loader import split_train_val_refs
from data.dataset import EMBODIMENT, scan_episodes
from model.wan_bundle import WanTI2VBundle
from utils.checkpoint import load_inference_state_dict
from utils.distributed import setup_distributed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WAN_CKPT_DEFAULT = PROJECT_ROOT / "hf" / "ckpts" / "Wan2.2-TI2V-5B"

DEFAULT_MODEL_CKPT = (
    PROJECT_ROOT
    / "outputs"
    / "codes_refector_run"
    / "checkpoints"
    / "final"
    / "model_full.pt"
)
DEFAULT_TEST_ROOT = (
    PROJECT_ROOT / "data" / "WorldArena_Robotwin2.0" / "extracted" / "test_dataset"
)
DEFAULT_TASK_MATCH_JSON = (
    PROJECT_ROOT
    / "data"
    / "WorldArena_Robotwin2.0"
    / "extracted"
    / "test_dataset_task_match.json"
)
DEFAULT_TRACK2_ROOT = (
    PROJECT_ROOT
    / "data"
    / "WorldArena_Robotwin2.0"
    / "extracted"
    / "track2_data_engine_test"
    / "track2_data_engine_test"
)
DEFAULT_TRAIN_ROOT = PROJECT_ROOT / "hf" / "data" / "train"
DEFAULT_POLICY_EVAL_ROOT = (
    PROJECT_ROOT
    / "data"
    / "WorldArena_Robotwin2.0"
    / "extracted"
    / "policy_evaluator_test"
)

TRACK1_CANONICAL_PREFIX = (
    "In a fixed robotic workspace, generate a rigid, physically consistent "
    "embodied robotic arm. The arm maintains high stability with no "
    "deformation and enters the frame to"
)

SUBSET_EPISODES: tuple[int, ...] = (1, 2, 3, 4, 5, 7, 8, 9, 10, 11)


@dataclass
class EpisodeInput:
    """One episode to generate, normalized across input sources.

    ``hdf5_path`` (when present) is the source of the GT joint-state trajectory
    and, for the ``validation`` source, also the first-frame image. ``first_frame_png``
    is used by the track2-style sources (data_engine / policy_evaluator).
    """

    task: str
    episode: int
    instruction_path: Path
    hdf5_path: Path | None = None
    first_frame_png: Path | None = None


def add_input_source_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input_source",
        choices=["validation", "data_engine", "policy_evaluator"],
        default="validation",
        help=(
            "validation: RoboTwin training held-out split (has GT joint state). "
            "data_engine / policy_evaluator: track2-style input trees "
            "(first_frame.png + instruction + optional data/episode*.hdf5)."
        ),
    )
    parser.add_argument(
        "--input_root",
        default=None,
        help="Override the dataset root for --input_source (else a per-source default).",
    )
    parser.add_argument("--task_dir", default="fixed_scene_task")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--embodiment", default=EMBODIMENT)
    parser.add_argument("--camera", default="head_camera")
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.05,
        help="Validation fraction; must match training to reproduce the held-out split.",
    )


def _collect_track2_episodes(
    root: Path,
    task_dir: str,
    tasks: list[str] | None,
) -> list[EpisodeInput]:
    if not root.is_dir():
        raise FileNotFoundError(f"input root not found: {root}")
    task_dirs = (
        sorted(p for p in root.iterdir() if p.is_dir())
        if tasks is None
        else [root / t for t in tasks]
    )
    episodes: list[EpisodeInput] = []
    for task_path in task_dirs:
        base = task_path / task_dir
        instr_dir = base / "instructions"
        first_frame_dir = base / "first_frame"
        if not instr_dir.is_dir() or not first_frame_dir.is_dir():
            continue
        for json_path in sorted(instr_dir.glob("episode*.json")):
            try:
                episode = int(json_path.stem.removeprefix("episode"))
            except ValueError:
                continue
            png = first_frame_dir / f"episode{episode}.png"
            if not png.exists():
                continue
            hdf5 = base / "data" / f"episode{episode}.hdf5"
            episodes.append(
                EpisodeInput(
                    task=task_path.name,
                    episode=episode,
                    instruction_path=json_path,
                    hdf5_path=hdf5 if hdf5.is_file() else None,
                    first_frame_png=png,
                )
            )
    return sorted(episodes, key=lambda e: (e.task, e.episode))


def resolve_input_episodes(args: argparse.Namespace) -> list[EpisodeInput]:
    """Normalize the selected --input_source into a flat list of EpisodeInput."""
    if args.input_source == "validation":
        root = Path(args.input_root) if args.input_root else DEFAULT_TRAIN_ROOT
        refs = scan_episodes(root, args.embodiment, args.tasks)
        if not refs:
            raise FileNotFoundError(f"no episodes under {root}")
        _, val_refs = split_train_val_refs(refs, args.val_ratio, args.seed)
        return [
            EpisodeInput(
                task=r.task,
                episode=r.episode_idx,
                instruction_path=r.instruction_path,
                hdf5_path=r.hdf5_path,
                first_frame_png=None,
            )
            for r in sorted(val_refs, key=lambda r: (r.task, r.episode_idx))
        ]

    default_root = (
        DEFAULT_TRACK2_ROOT
        if args.input_source == "data_engine"
        else DEFAULT_POLICY_EVAL_ROOT
    )
    root = Path(args.input_root) if args.input_root else default_root
    return _collect_track2_episodes(root, args.task_dir, args.tasks)


def load_episode_first_frame(rec: EpisodeInput, camera: str) -> Image.Image:
    """Load the init frame: track2 PNG if present, else head-camera HDF5 frame 0."""
    if rec.first_frame_png is not None and rec.first_frame_png.exists():
        return Image.open(rec.first_frame_png).convert("RGB")
    if rec.hdf5_path is not None and rec.hdf5_path.is_file():
        with h5py.File(rec.hdf5_path, "r") as f:
            key = f"observation/{camera}/rgb"
            if key not in f:
                available = list(f.get("observation", {}).keys())
                raise KeyError(f"{key} not in {rec.hdf5_path}; cameras: {available}")
            raw = bytes(f[key][0])
        return Image.open(io.BytesIO(raw)).convert("RGB")
    raise FileNotFoundError(
        f"episode {rec.task}/{rec.episode} has no first-frame source "
        "(neither first_frame.png nor hdf5)"
    )


def add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--wan_ckpt_dir",
        "--ckpt_dir",
        dest="wan_ckpt_dir",
        default=str(WAN_CKPT_DEFAULT),
        help="Wan2.2 TI2V checkpoint directory.",
    )
    parser.add_argument("--config_name", default="ti2v-5B")
    parser.add_argument(
        "--model_ckpt",
        default=str(DEFAULT_MODEL_CKPT),
        help="Fine-tuned DiT checkpoint. Expected format: {'model': state_dict}.",
    )
    parser.add_argument(
        "--use_base_wan",
        action="store_true",
        help="Skip --model_ckpt and use the base Wan2.2 DiT weights.",
    )
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--output_dir", default=None)


def add_common_sampling_args(
    parser: argparse.ArgumentParser,
    *,
    include_prompt_prefix: bool = True,
) -> None:
    parser.add_argument("--num_frames", type=int, default=121)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--validation_inference_steps", type=int, default=50)
    parser.add_argument("--validation_fps", type=int, default=24)
    parser.add_argument("--flow_shift", type=float, default=5.0)
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    if include_prompt_prefix:
        parser.add_argument("--prompt_prefix", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validation_guidance_scale", type=float, default=5.0)
    parser.add_argument(
        "--strict_load",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use strict state_dict loading after dropping known train-only keys.",
    )


def validate_basic_generation_args(args: argparse.Namespace) -> None:
    if args.height % 32 != 0 or args.width % 32 != 0:
        raise SystemExit("--height and --width must be multiples of 32.")
    if (args.num_frames - 1) % 4 != 0:
        raise SystemExit("--num_frames must satisfy (num_frames - 1) % 4 == 0.")
    if args.validation_inference_steps < 1:
        raise SystemExit("--validation_inference_steps must be >= 1.")
    if args.limit < 0:
        raise SystemExit("--limit must be >= 0.")


def setup_inference_device() -> tuple[int, int, torch.device]:
    rank, world, local_rank = setup_distributed()
    device = (
        torch.device("cuda", local_rank)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    return rank, world, device


def resolve_output_dir(
    args: argparse.Namespace,
    rank: int,
    world: int,
    *,
    prefix: str = "",
) -> Path:
    if args.output_dir is not None:
        return Path(args.output_dir)

    timestamp = [datetime.now().strftime("%Y%m%d_%H%M%S")] if rank == 0 else [None]
    if world > 1 and dist.is_initialized():
        dist.broadcast_object_list(timestamp, src=0)

    run_suffix = f"_{args.run_name}" if args.run_name else ""
    name = f"{prefix}{timestamp[0]}{run_suffix}"
    return PROJECT_ROOT / "outputs" / "test" / name


def maybe_barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def cleanup_distributed(world: int) -> None:
    if world > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def load_prompt(json_path: Path) -> str:
    with json_path.open() as f:
        data = json.load(f)
    if isinstance(data, str):
        return data
    return data.get("instruction") or data.get("prompt") or ""


def load_engine_prompt(json_path: Path) -> str:
    with json_path.open() as f:
        data = json.load(f)
    if isinstance(data, str):
        return data
    seen = data.get("seen")
    if isinstance(seen, list) and seen:
        return str(seen[0])
    if isinstance(seen, str):
        return seen
    return data.get("instruction") or data.get("prompt") or ""


def load_task_match(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    with path.open() as f:
        data = json.load(f)
    mapping = data.get("mapping", {})
    return {str(k).split(".")[0]: str(v) for k, v in mapping.items()}


def save_video_mp4(video: torch.Tensor, fps: int, path: Path) -> None:
    import imageio.v3 as iio

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = ((video.clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).cpu().numpy()
    arr = np.transpose(arr, (1, 2, 3, 0))
    tmp = path.with_name(f"{path.stem}.tmp.mp4")
    iio.imwrite(str(tmp), arr, fps=fps, codec="libx264")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def video_frame_to_pil(video: torch.Tensor, frame_idx: int = -1) -> Image.Image:
    frame = video[:, frame_idx].detach().clamp(-1, 1)
    arr = ((frame + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr, mode="RGB")


def _drop_unsupported_state_keys(
    sd: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> None:
    prefixes = [
        "gf_projector.",
    ]
    use_register = getattr(args, "action_source", None) is not None
    use_frame_state = bool(getattr(args, "frame_state_mode", False))
    if not use_register:
        prefixes.extend(
            [
                "action_register_encoder.",
                "action_decoder.",
                "state_encoder.",
                "state_decoder.",
            ]
        )
    elif getattr(args, "state_source", None) is None:
        prefixes.extend(["state_encoder.", "state_decoder."])
    if not use_frame_state:
        prefixes.append("frame_state_encoder.")
    for prefix in prefixes:
        keys = [k for k in sd if k.startswith(prefix)]
        if keys:
            print(
                f"[load] dropping {len(keys)} {prefix}* keys "
                "(not supported by codes_refector single-view inference)",
                flush=True,
            )
            for key in keys:
                sd.pop(key)


def build_inference_bundle(
    args: argparse.Namespace,
    device: torch.device,
) -> WanTI2VBundle:
    use_register = getattr(args, "action_source", None) is not None
    action_register_dim = (
        ACTION_DIMS[getattr(args, "action_source", "joint")] if use_register else None
    )
    state_source = getattr(args, "state_source", None)
    state_register_dim = (
        ACTION_DIMS[state_source] if use_register and state_source is not None else None
    )
    frame_state_dim = (
        ACTION_DIMS["joint"] if bool(getattr(args, "frame_state_mode", False)) else None
    )
    bundle = WanTI2VBundle(
        config_name=args.config_name,
        ckpt_dir=args.wan_ckpt_dir,
        device=device,
        text_encoder_on_cpu=False,
        vae_on_gpu=True,
        dit_load_dtype=torch.float32,
        enable_depth=False,
        action_register_dim=action_register_dim,
        state_register_dim=state_register_dim,
        frame_state_dim=frame_state_dim,
    )

    if args.use_base_wan:
        print("[load] --use_base_wan set; using base Wan2.2 weights", flush=True)
    else:
        print(f"[load] reading {args.model_ckpt}", flush=True)
        sd = load_inference_state_dict(args.model_ckpt)
        _drop_unsupported_state_keys(sd, args)
        missing, unexpected = bundle.dit.load_state_dict(sd, strict=args.strict_load)
        if missing or unexpected:
            print(
                f"[load] missing={len(missing)} unexpected={len(unexpected)}",
                flush=True,
            )

    pdtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    bundle.dit = bundle.dit.to(device=device, dtype=pdtype).eval()
    return bundle


def write_model_log(
    output_dir: Path,
    args: argparse.Namespace,
    *,
    title: str,
    extra_lines: list[str] | None = None,
) -> None:
    lines: list[str] = [
        title,
        "=" * max(40, len(title)),
        f"written_at:        {datetime.now().isoformat(timespec='seconds')}",
        "",
        "Model",
        "-" * 40,
    ]
    if args.use_base_wan:
        lines.append("source:            BASE WAN (no fine-tune)")
        lines.append("model_ckpt:        <not loaded>")
    else:
        ckpt = Path(args.model_ckpt).resolve()
        lines.append("source:            FINE-TUNED")
        lines.append(f"model_ckpt:        {ckpt}")
        if ckpt.is_file():
            stat = ckpt.stat()
            lines.append(f"size:              {stat.st_size / (1024 * 1024):.1f} MB")
            lines.append(
                "mtime:             "
                f"{datetime.fromtimestamp(stat.st_mtime).isoformat(timespec='seconds')}"
            )
        else:
            lines.append("size:              <missing>")
            lines.append("mtime:             <missing>")
    lines.extend(
        [
            f"wan_ckpt_dir:      {Path(args.wan_ckpt_dir).resolve()}",
            f"config_name:       {args.config_name}",
            "",
            "Inference config",
            "-" * 40,
            f"num_frames:        {args.num_frames}",
            f"resolution:        {args.width} x {args.height}",
            f"fps:               {args.validation_fps}",
            f"inference_steps:   {args.validation_inference_steps}",
            f"guidance_scale:    {args.validation_guidance_scale}",
            f"flow_shift:        {args.flow_shift}",
            f"precision:         {args.precision}",
            f"seed:              {args.seed}",
        ]
    )
    if extra_lines:
        lines.extend(extra_lines)
    (output_dir / "MODEL.txt").write_text("\n".join(lines) + "\n")
