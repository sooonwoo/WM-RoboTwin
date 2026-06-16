"""Track 2 data-engine inference for the refactored WorldArena VWM.

This entrypoint mirrors ``codes_master/inference/generate_engine.py`` for the
Track 2 layout, but loads refactored ``model_full.pt`` checkpoints. The default
checkpoint is the 20260606 WAM run:

    outputs/train/20260606_013902_wam/checkpoints/step_00000814/model_full.pt

The target checkpoint is an autoregressive joint-register model. Track 2 only
ships the first joint state in each HDF5, so register inference rolls out latent
blocks: each block keeps previously generated video latents as clean context and
conditions on the latest known/predicted joint state reference.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORLDARENA_ROOT = PROJECT_ROOT.parent
WAN_DIR = PROJECT_ROOT / "Wan2.2"
for import_root in (PROJECT_ROOT, WAN_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "hf" / "ckpts"))
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / "hf" / "ckpts" / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(PROJECT_ROOT / "hf" / "ckpts" / "hub"))

from data.action_utils import (  # noqa: E402
    ACTION_DIMS,
    JOINT_RELATIVE_DIMS,
    clamp_joint_grippers,
    denormalize_q99,
    load_action_array,
    load_stats,
    preprocess_joint_state,
)
from data.data_loader import split_train_val_refs  # noqa: E402
from data.dataset import EMBODIMENT, scan_episodes  # noqa: E402
from inference.common import (  # noqa: E402
    DEFAULT_TRACK2_ROOT,
    DEFAULT_TRAIN_ROOT,
    TRACK1_CANONICAL_PREFIX,
    EpisodeInput,
    add_common_model_args,
    add_common_sampling_args,
    atomic_write_json,
    build_inference_bundle,
    cleanup_distributed,
    load_engine_prompt,
    load_episode_first_frame,
    maybe_barrier,
    resolve_output_dir,
    save_video_mp4,
    setup_inference_device,
    validate_basic_generation_args,
    write_model_log,
)
from model.sampling import (  # noqa: E402
    _build_i2v_scheduler,
    _timestep_tokens_from_mask,
    i2v_rollout,
    i2v_sample,
)

DEFAULT_ENGINE_MODEL_CKPT = (
    PROJECT_ROOT
    / "outputs"
    / "train"
    / "20260606_013902_wam"
    / "checkpoints"
    / "step_00000814"
    / "model_full.pt"
)
DEFAULT_ENGINE_TRACK2_ROOT = (
    WORLDARENA_ROOT
    / "data"
    / "WorldArena_Robotwin2.0"
    / "extracted"
    / "track2_data_engine_test"
    / "track2_data_engine_test"
)
DEFAULT_ACTION_STATS = (
    PROJECT_ROOT / "hf" / "data" / "action_q99_stats_joint_ar_chunked.json"
)
DEFAULT_STATE_STATS = PROJECT_ROOT / "hf" / "data" / "state_q99_stats_joint.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Track 2 data-engine videos with codes_refector."
    )
    add_common_model_args(parser)
    parser.set_defaults(model_ckpt=str(DEFAULT_ENGINE_MODEL_CKPT))

    parser.add_argument(
        "--input_source",
        default="data_engine",
        choices=["data_engine", "validation"],
        help=(
            "data_engine: track2 input tree under --track2_root. "
            "validation: RoboTwin training held-out split under --train_root "
            "(GT joint state from HDF5 enables the prediction-vs-GT state plot)."
        ),
    )
    parser.add_argument(
        "--track2_root",
        default=str(
            DEFAULT_ENGINE_TRACK2_ROOT
            if DEFAULT_ENGINE_TRACK2_ROOT.is_dir()
            else DEFAULT_TRACK2_ROOT
        ),
    )
    parser.add_argument("--train_root", default=str(DEFAULT_TRAIN_ROOT))
    parser.add_argument("--embodiment", default=EMBODIMENT)
    parser.add_argument("--camera", default="head_camera")
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.05,
        help="Validation fraction; match training to reproduce the held-out split.",
    )
    parser.add_argument("--task_dir", default="fixed_scene_task")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument(
        "--prompt_prefix",
        default=None,
        help=(
            "None uses the Track 1 canonical prefix for bare Track 2 prompts; "
            "'' disables prefixing."
        ),
    )
    parser.add_argument("--no_auto_prefix", action="store_true")
    parser.add_argument(
        "--clip_sampling",
        default="window",
        choices=["window", "linspace"],
        help=(
            "window uses i2v_rollout-style autoregressive chunks and treats "
            "--num_frames as the final output length. linspace samples the "
            "full clip in one pass for bidirectional/action-free runs."
        ),
    )
    parser.add_argument(
        "--rollout_target_frames",
        type=int,
        default=None,
        help="Optional final frame count for --clip_sampling=window.",
    )
    parser.add_argument(
        "--arch",
        default="autoregressive",
        choices=["autoregressive", "bidirectional"],
    )
    parser.add_argument(
        "--latent_frames_per_chunk",
        type=int,
        default=2,
        help="Latent chunk size used by the autoregressive WAM checkpoint.",
    )
    add_common_sampling_args(parser, include_prompt_prefix=False)
    parser.add_argument(
        "--validation_action_cfg_scale",
        type=float,
        default=0.0,
        help="Accepted for command compatibility; register rollout uses text CFG.",
    )

    parser.add_argument(
        "--action_injection",
        default="register",
        choices=["none", "register"],
        help="Use register for the 20260606 WAM checkpoint; none runs text+image.",
    )
    parser.add_argument("--action_source", default="joint", choices=["joint"])
    parser.add_argument(
        "--state_source",
        default="joint",
        choices=["none", "joint"],
        help=(
            "Input state stream source. 'none' does not read a full Track 2 "
            "state trajectory; state-register checkpoints still use the first "
            "joint state and predicted chunk-end states as references."
        ),
    )
    parser.add_argument("--action_stats_path", default=str(DEFAULT_ACTION_STATS))
    parser.add_argument("--state_stats_path", default=str(DEFAULT_STATE_STATS))
    parser.add_argument(
        "--condition_first_action",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Read joint_action/vector[0] from Track 2 HDF5 as the rollout reference.",
    )
    parser.add_argument(
        "--save_actions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist decoded raw joint trajectories under output_dir/actions.",
    )
    parser.add_argument(
        "--conditioning_state_hdf5",
        default=None,
        help=(
            "Use a full joint_action/vector trajectory as the state-register "
            "conditioning stream. Pass a path for one shared HDF5, or 'auto' "
            "to use each selected episode's HDF5. When --gt_state_root is set, "
            "'auto' resolves under that root."
        ),
    )
    parser.add_argument(
        "--gt_state_root",
        default=None,
        help=(
            "Optional root containing full GT joint_action/vector HDF5 files. "
            "Resolved as <gt_state_root>/<task>/<task_dir>/data/episodeN.hdf5 "
            "for state plots, and for --conditioning_state_hdf5=auto."
        ),
    )

    args = parser.parse_args()
    validate_basic_generation_args(args)
    if args.rollout_target_frames is not None:
        if args.rollout_target_frames < 1:
            raise SystemExit("--rollout_target_frames must be >= 1")
        if args.clip_sampling != "window":
            raise SystemExit(
                "--rollout_target_frames is only supported with "
                "--clip_sampling=window"
            )
    if args.arch == "autoregressive":
        if args.latent_frames_per_chunk < 1:
            raise SystemExit("--latent_frames_per_chunk must be >= 1")
        if args.clip_sampling != "window":
            raise SystemExit(
                "--arch autoregressive requires i2v_rollout-style "
                "--clip_sampling=window"
            )
    elif args.clip_sampling != "linspace":
        raise SystemExit("--arch bidirectional requires --clip_sampling=linspace")
    if args.action_injection == "register" and args.arch != "autoregressive":
        raise SystemExit("--action_injection register requires --arch autoregressive")
    return args


def collect_engine_episodes(
    track2_root: Path,
    task_dir: str,
    tasks: list[str] | None,
) -> list[tuple[str, int, Path, Path, Path]]:
    if not track2_root.is_dir():
        raise FileNotFoundError(f"Track 2 root not found: {track2_root}")

    task_dirs = (
        sorted(path for path in track2_root.iterdir() if path.is_dir())
        if tasks is None
        else [track2_root / task for task in tasks]
    )
    episodes: list[tuple[str, int, Path, Path, Path]] = []
    for task_path in task_dirs:
        task = task_path.name
        if not task_path.is_dir():
            print(f"WARN task dir not found: {task_path}", file=sys.stderr)
            continue
        base = task_path / task_dir
        instr_dir = base / "instructions"
        first_frame_dir = base / "first_frame"
        if not instr_dir.is_dir() or not first_frame_dir.is_dir():
            print(
                f"WARN skipping {task}: missing instructions/ or first_frame/",
                file=sys.stderr,
            )
            continue
        for json_path in sorted(instr_dir.glob("episode*.json")):
            try:
                episode = int(json_path.stem.removeprefix("episode"))
            except ValueError:
                continue
            first_frame = first_frame_dir / f"episode{episode}.png"
            if not first_frame.exists():
                print(
                    f"WARN missing first_frame for {task}/episode{episode}",
                    file=sys.stderr,
                )
                continue
            data_path = base / "data" / f"episode{episode}.hdf5"
            episodes.append((task, episode, json_path, first_frame, data_path))
    return sorted(episodes, key=lambda item: (item[0], item[1]))


def collect_validation_episodes(
    train_root: Path,
    embodiment: str,
    tasks: list[str] | None,
    val_ratio: float,
    seed: int,
) -> list[tuple[str, int, Path, Path | None, Path]]:
    """Held-out training split as (task, episode, json, first_frame=None, hdf5)."""
    refs = scan_episodes(train_root, embodiment, tasks)
    if not refs:
        raise FileNotFoundError(f"no episodes under {train_root}")
    _, val_refs = split_train_val_refs(refs, val_ratio, seed)
    return [
        (r.task, r.episode_idx, r.instruction_path, None, r.hdf5_path)
        for r in sorted(val_refs, key=lambda r: (r.task, r.episode_idx))
    ]


def collect_input_episodes(
    args: argparse.Namespace,
) -> list[tuple[str, int, Path, Path | None, Path]]:
    if args.input_source == "validation":
        return collect_validation_episodes(
            Path(args.train_root),
            args.embodiment,
            args.tasks,
            args.val_ratio,
            args.seed,
        )
    return collect_engine_episodes(Path(args.track2_root), args.task_dir, args.tasks)


def resolve_prefix(args: argparse.Namespace) -> str:
    if args.no_auto_prefix:
        return ""
    if args.prompt_prefix is None:
        return TRACK1_CANONICAL_PREFIX
    return str(args.prompt_prefix)


def checkpoint_has_prefix(path: Path, prefix: str) -> bool:
    if not path.is_file():
        return False
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    state_dict = (
        payload["model"]
        if isinstance(payload, dict) and "model" in payload
        else payload
    )
    return isinstance(state_dict, dict) and any(
        k.startswith(prefix) for k in state_dict
    )


def prepare_register_args(args: argparse.Namespace) -> None:
    """Normalize CLI fields to the bundle/sampling contract in-place."""
    args._requested_state_source = args.state_source
    if args.state_source == "none":
        args.state_source = None

    if args.action_injection != "register":
        args.action_source = None
        args.state_source = None
        args.use_action = False
        args._state_register_inferred = False
        return

    args.use_action = True
    ckpt = Path(args.model_ckpt)
    has_state_register = checkpoint_has_prefix(ckpt, "state_encoder.")
    args._state_register_inferred = False
    if has_state_register and args.state_source is None:
        # Track 2 has no full future state stream, but the checkpoint was
        # trained with state registers. Attach the joint state modules for
        # strict load; rollout supplies chunk reference states explicitly.
        args.state_source = "joint"
        args._state_register_inferred = True


def load_register_stats(
    args: argparse.Namespace,
) -> tuple[object | None, object | None]:
    if args.action_injection != "register":
        args._action_stats = None
        args._state_stats = None
        return None, None

    action_stats_path = Path(args.action_stats_path)
    state_stats_path = Path(args.state_stats_path)
    if not action_stats_path.is_file():
        raise FileNotFoundError(f"action stats missing: {action_stats_path}")
    if args.state_source is not None and not state_stats_path.is_file():
        raise FileNotFoundError(f"state stats missing: {state_stats_path}")

    action_stats = load_stats(action_stats_path)
    state_stats = (
        load_stats(state_stats_path) if args.state_source is not None else None
    )
    args._action_stats = action_stats
    args._state_stats = state_stats
    args.action_stats_path = str(action_stats_path)
    args.state_stats_path = str(state_stats_path)
    return action_stats, state_stats


def load_first_joint_state(hdf5_path: Path) -> np.ndarray | None:
    if not hdf5_path.is_file():
        return None
    try:
        raw = load_action_array(
            hdf5_path,
            source="joint",
            frame_indices=np.asarray([0], dtype=np.int64),
        )
    except (OSError, KeyError, ValueError) as exc:
        print(
            f"[warn] failed to read first joint state from {hdf5_path}: {exc}",
            file=sys.stderr,
        )
        return None
    if raw.shape != (1, ACTION_DIMS["joint"]):
        print(
            f"[warn] unexpected first joint state shape at {hdf5_path}: {raw.shape}",
            file=sys.stderr,
        )
        return None
    return np.ascontiguousarray(raw[0], dtype=np.float32)


def load_resampled_joint_state(hdf5_path: Path, target_frames: int) -> np.ndarray:
    raw = load_action_array(hdf5_path, source="joint")
    if target_frames < 1:
        raise ValueError("target_frames must be >= 1")
    if raw.shape[0] == target_frames:
        return np.ascontiguousarray(raw, dtype=np.float32)
    idx = np.linspace(0, raw.shape[0] - 1, num=target_frames).round().astype(np.int64)
    return np.ascontiguousarray(raw[idx], dtype=np.float32)


def resolve_gt_state_hdf5(
    gt_state_root: str | None,
    task: str,
    task_dir: str,
    episode: int,
) -> Path | None:
    if gt_state_root is None:
        return None

    root = Path(gt_state_root)
    names = (f"episode{episode}.hdf5", f"episode_{episode}.hdf5")
    candidates: list[Path] = []
    for name in names:
        candidates.append(root / task / task_dir / "data" / name)
        candidates.extend(sorted((root / task).glob(f"*/data/{name}")))
        candidates.extend(sorted(root.glob(f"*/data/{name}")))

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    checked = "\n".join(str(path) for path in candidates[:12])
    if len(candidates) > 12:
        checked += "\n..."
    raise FileNotFoundError(
        "GT state HDF5 not found for "
        f"{task}/episode{episode} under {root}. Checked:\n{checked}"
    )


def resolve_conditioning_state_hdf5(
    value: str | None,
    episode_hdf5: Path,
    gt_state_hdf5: Path | None = None,
) -> Path | None:
    if value is None:
        return None
    if value == "auto":
        return gt_state_hdf5 if gt_state_hdf5 is not None else episode_hdf5
    return Path(value)


def conditioning_state_reference_label(
    value: str | None,
    gt_state_root: str | None = None,
) -> str:
    if value is None:
        return "first_or_predicted_chunk_state"
    if value == "auto":
        return (
            "gt_state_root_episode_hdf5"
            if gt_state_root is not None
            else "episode_data_hdf5"
        )
    return "conditioning_state_hdf5"


def decode_relative_action_chunk(
    action_model: torch.Tensor,
    action_stats: object,
    reference_state: np.ndarray,
) -> np.ndarray:
    """Convert model-space ar_chunked relative actions to raw joint states."""
    model_np = action_model.detach().to(torch.float32).cpu().numpy()
    rel = denormalize_q99(model_np, action_stats)
    ref = np.asarray(reference_state, dtype=np.float32)
    out = rel.astype(np.float32, copy=True)
    out[..., list(JOINT_RELATIVE_DIMS)] += ref[..., list(JOINT_RELATIVE_DIMS)]
    out = clamp_joint_grippers(out)
    return np.ascontiguousarray(out, dtype=np.float32)


def sample_text_only(
    *,
    bundle,
    prompt: str,
    image: Image.Image,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
    frame_count: int,
) -> torch.Tensor:
    return i2v_sample(
        inf_model=bundle.dit,
        bundle=bundle,
        prompt=prompt,
        image=image,
        args=args,
        device=device,
        seed=seed,
        frame_count=frame_count,
    )


def sample_text_rollout(
    *,
    bundle,
    prompt: str,
    image: Image.Image,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
    target_frames: int,
) -> tuple[torch.Tensor, int]:
    rollout_args = argparse.Namespace(**vars(args))
    rollout_args.num_val_frames = int(target_frames)
    video, rollout_chunks, _ = i2v_rollout(
        inf_model=bundle.dit,
        bundle=bundle,
        prompt=prompt,
        image=image,
        args=rollout_args,
        device=device,
        seed=seed,
    )
    return video, rollout_chunks


@torch.no_grad()
def sample_register_rollout(
    *,
    bundle,
    prompt: str,
    image: Image.Image,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
    first_state: np.ndarray,
    action_stats: object,
    target_frames: int,
    conditioning_state: np.ndarray | None = None,
) -> tuple[torch.Tensor, np.ndarray, int]:
    """Roll out register-conditioned blocks with clean latent context."""
    if target_frames < 1:
        raise ValueError("rollout target frame count must be >= 1")
    if getattr(bundle, "action_register_dim", None) is None:
        raise AssertionError("register rollout requires bundle.action_register_dim")

    inf_model = bundle.dit
    if not hasattr(inf_model, "state_encoder"):
        raise AssertionError("register rollout requires inf_model.state_encoder")

    import torchvision.transforms.functional as TF

    vae_t_stride = int(bundle.vae_stride[0])
    if vae_t_stride < 1:
        raise ValueError(f"invalid temporal VAE stride: {vae_t_stride}")
    if (target_frames - 1) % vae_t_stride != 0:
        raise ValueError(
            "latent-context rollout requires target_frames aligned to the VAE "
            f"stride {vae_t_stride}: got {target_frames}"
        )

    latent_block = int(args.latent_frames_per_chunk)
    if latent_block < 1:
        raise ValueError("--latent_frames_per_chunk must be >= 1 for rollout")
    total_latent_frames = (target_frames - 1) // vae_t_stride + 1
    target_latent_frames = total_latent_frames - 1
    if target_latent_frames < latent_block:
        raise ValueError(
            "latent-context rollout requires at least one full target block: "
            f"latent_frames={total_latent_frames}, "
            f"latent_frames_per_chunk={latent_block}"
        )
    if target_latent_frames % latent_block != 0:
        raise ValueError(
            "latent-context rollout requires (latent_frames - 1) divisible by "
            "--latent_frames_per_chunk: "
            f"latent_frames={total_latent_frames}, "
            f"latent_frames_per_chunk={latent_block}"
        )

    z_dim = bundle.z_dim
    vae_stride = bundle.vae_stride
    patch_size = bundle.patch_size
    h_lat = args.height // vae_stride[1]
    w_lat = args.width // vae_stride[2]
    pdtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    guidance = float(args.validation_guidance_scale)
    num_train_timesteps = bundle.num_train_timesteps
    num_chunks = target_latent_frames // latent_block
    num_action_per_block = latent_block * vae_t_stride
    action_dim = int(bundle.action_register_dim)
    if conditioning_state is not None:
        conditioning_state = np.ascontiguousarray(conditioning_state, dtype=np.float32)
        if conditioning_state.shape != (target_frames, action_dim):
            raise ValueError(
                "conditioning_state must have shape "
                f"({target_frames}, {action_dim}); got {conditioning_state.shape}"
            )
        first_state = conditioning_state[0]

    img_t = TF.to_tensor(image.resize((args.width, args.height), Image.LANCZOS))
    img_t = img_t.sub_(0.5).div_(0.5).to(device).unsqueeze(1)
    known_latent = bundle.vae.encode([img_t])[0].to(
        device=device, dtype=torch.float32
    )
    if known_latent.dim() != 4 or int(known_latent.size(1)) != 1:
        raise RuntimeError(
            "first-frame VAE encode must produce a single latent frame; "
            f"got {tuple(known_latent.shape)}"
        )

    ctx = bundle.encode_text([prompt])
    ctx_null = bundle.encode_text([""])
    action_known: torch.Tensor | None = None
    action_parts: list[np.ndarray] = [
        np.ascontiguousarray(first_state[None, :], dtype=np.float32)
    ]
    current_state = np.ascontiguousarray(first_state, dtype=np.float32)

    inf_model.eval()
    with torch.amp.autocast(
        "cuda",
        dtype=pdtype,
        enabled=(pdtype == torch.bfloat16),
    ):
        for chunk_idx in range(num_chunks):
            prefix_latent_frames = int(known_latent.size(1))
            current_latent_frames = prefix_latent_frames + latent_block
            seq_len = (
                current_latent_frames
                * (h_lat // patch_size[1])
                * (w_lat // patch_size[2])
            )

            generator = torch.Generator(device=device).manual_seed(
                int(seed) + chunk_idx
            )
            latent = torch.randn(
                z_dim,
                current_latent_frames,
                h_lat,
                w_lat,
                dtype=torch.float32,
                device=device,
                generator=generator,
            )
            latent[:, :prefix_latent_frames] = known_latent

            prefix_context = torch.zeros_like(latent)
            prefix_context[:, :prefix_latent_frames] = known_latent
            denoise_mask = torch.zeros_like(latent)
            denoise_mask[:, prefix_latent_frames:] = 1.0

            current_action = torch.randn(
                1,
                num_action_per_block,
                action_dim,
                dtype=torch.float32,
                device=device,
                generator=generator,
            )
            action_latent = (
                current_action
                if action_known is None
                else torch.cat([action_known, current_action], dim=1)
            )

            state_frames = (current_latent_frames - 1) * vae_t_stride + 1
            if conditioning_state is not None:
                state_np = conditioning_state[:state_frames]
                reference_state = conditioning_state[chunk_idx * num_action_per_block]
            else:
                known_states = np.concatenate(action_parts, axis=0)
                if known_states.shape[0] > state_frames:
                    raise RuntimeError(
                        "predicted state prefix is longer than the latent rollout "
                        f"window: states={known_states.shape[0]}, need={state_frames}"
                    )
                if known_states.shape[0] < state_frames:
                    pad = np.repeat(
                        current_state[None, :],
                        state_frames - known_states.shape[0],
                        axis=0,
                    )
                    state_np = np.concatenate([known_states, pad], axis=0)
                else:
                    state_np = known_states
                reference_state = current_state

            state = torch.from_numpy(
                np.ascontiguousarray(state_np, dtype=np.float32)
            )
            state_latent, _ = preprocess_joint_state(
                state.to(device=device, dtype=torch.float32).unsqueeze(0),
                latent_frames=current_latent_frames,
                latent_frames_per_chunk=latent_block,
                vae_temporal_stride=vae_t_stride,
                action_stats=None,
                state_stats=getattr(args, "_state_stats", None),
            )
            state_latent = state_latent.to(device=device, dtype=torch.float32)

            scheduler = _build_i2v_scheduler(bundle, args, device)
            action_scheduler = _build_i2v_scheduler(bundle, args, device)
            for timestep in scheduler.timesteps:
                t_batch = torch.stack([timestep]).to(device)
                t_tok = _timestep_tokens_from_mask(
                    denoise_mask,
                    t_batch,
                    seq_len,
                    patch_size,
                )
                latent_input = [latent.to(pdtype)]

                sigma_action_raw = (
                    timestep.to(device=device, dtype=torch.float32)
                    / float(num_train_timesteps)
                ).clamp(min=1e-6)
                sigma_action_scaled = timestep.to(
                    device=device, dtype=torch.float32
                ).view(1)
                action_emb = inf_model.action_register_encoder(
                    action_latent.to(torch.float32),
                    sigma_action_raw.view(1),
                )
                action_len = int(action_emb.size(1))
                state_emb = inf_model.state_encoder(state_latent.to(torch.float32))
                state_len = int(state_emb.size(1))
                register_tokens = torch.cat([action_emb, state_emb], dim=1)
                register_kwargs = {
                    "register_tokens": register_tokens.to(pdtype),
                    "sigma_action": sigma_action_scaled,
                    "register_action_slice": (0, action_len),
                    "register_state_slice": (action_len, action_len + state_len),
                    "num_action_per_block": num_action_per_block,
                    "causal_frame_block_size": latent_block,
                }
                pred_null_result = inf_model(
                    latent_input,
                    t=t_tok,
                    context=[ctx_null[0].to(pdtype)],
                    seq_len=seq_len,
                    **register_kwargs,
                )
                pred_text_result = inf_model(
                    latent_input,
                    t=t_tok,
                    context=[ctx[0].to(pdtype)],
                    seq_len=seq_len,
                    **register_kwargs,
                )
                pred_null = pred_null_result["video_out"][0]
                pred_text = pred_text_result["video_out"][0]
                pred = pred_null + guidance * (pred_text - pred_null)

                a_start = action_len - num_action_per_block
                action_null = inf_model.action_decoder(
                    pred_null_result["register_out"][:, a_start:action_len]
                )[0]
                action_text = inf_model.action_decoder(
                    pred_text_result["register_out"][:, a_start:action_len]
                )[0]
                action_pred_current = action_null + guidance * (
                    action_text - action_null
                )

                x0 = scheduler.step(
                    pred.unsqueeze(0),
                    timestep,
                    latent.unsqueeze(0),
                    return_dict=False,
                    generator=generator,
                )[0]
                latent = x0.squeeze(0)
                latent = (
                    (1.0 - denoise_mask) * prefix_context
                    + denoise_mask * latent
                )

                prefix_action_tokens = (
                    0 if action_known is None else int(action_known.size(1))
                )
                action_model_input = action_latent[
                    :,
                    prefix_action_tokens : prefix_action_tokens
                    + num_action_per_block,
                ]
                action_x0 = action_scheduler.step(
                    action_pred_current.unsqueeze(0),
                    timestep,
                    action_model_input.unsqueeze(0),
                    return_dict=False,
                    generator=generator,
                )[0]
                action_current = action_x0.squeeze(0)
                action_latent = (
                    action_current
                    if action_known is None
                    else torch.cat([action_known, action_current], dim=1)
                )

            known_latent = latent.detach()
            action_known = action_latent.detach()
            action_current = action_known[:, -num_action_per_block:].squeeze(0)
            action_future = decode_relative_action_chunk(
                action_current,
                action_stats,
                reference_state,
            )
            action_parts.append(action_future)
            if conditioning_state is not None:
                next_ref_idx = min(
                    (chunk_idx + 1) * num_action_per_block,
                    target_frames - 1,
                )
                current_state = np.ascontiguousarray(
                    conditioning_state[next_ref_idx], dtype=np.float32
                )
            else:
                current_state = np.ascontiguousarray(
                    action_future[-1], dtype=np.float32
                )

    video = bundle.vae.decode([known_latent])[0][:, :target_frames].detach().cpu()
    action = np.concatenate(action_parts, axis=0)[:target_frames]
    if action.shape[0] != target_frames:
        raise RuntimeError(
            f"rollout action length mismatch: got {action.shape[0]}, "
            f"expected {target_frames}"
        )
    return video, np.ascontiguousarray(action, dtype=np.float32), num_chunks


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_stem = path.with_name(f"{path.stem}.tmp")
    np.save(tmp_stem, array)
    tmp = tmp_stem.with_suffix(".tmp.npy")
    tmp.replace(path)


def save_action_prediction_plot(
    gt_action: np.ndarray,
    pred_action: np.ndarray,
    path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    gt_np = np.asarray(gt_action, dtype=np.float32)
    pred_np = np.asarray(pred_action, dtype=np.float32)
    frames = min(int(gt_np.shape[0]), int(pred_np.shape[0]))
    dims = min(int(gt_np.shape[1]), int(pred_np.shape[1]), 14)
    if frames < 1 or dims < 1:
        raise ValueError(
            "action plot requires non-empty (T, D) arrays; "
            f"got gt={gt_np.shape}, pred={pred_np.shape}"
        )

    gt = gt_np[:frames, :dims]
    pred = pred_np[:frames, :dims]
    x = list(range(frames))

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    groups = [(0, min(7, dims), "left arm + gripper"), (7, dims, "right arm + gripper")]
    for ax, (lo, hi, title) in zip(axes, groups):
        for dim in range(lo, hi):
            color = f"C{dim - lo}"
            ax.plot(x, gt[:, dim], color=color, linewidth=1.4, label=f"d{dim} gt")
            ax.plot(
                x,
                pred[:, dim],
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


def serializable_args(args: argparse.Namespace) -> dict:
    return {key: value for key, value in vars(args).items() if not key.startswith("_")}


def main() -> None:
    args = parse_args()
    if args.input_source == "validation" and args.conditioning_state_hdf5 is None:
        # The val episode HDF5 holds the full GT joint trajectory; route it as the
        # conditioning + GT-for-plot source so the prediction-vs-GT plot is drawn.
        args.conditioning_state_hdf5 = "auto"
    prepare_register_args(args)
    action_stats, _ = load_register_stats(args)

    rank, world, device = setup_inference_device()
    main_proc = rank == 0
    output_dir = resolve_output_dir(args, rank, world, prefix="track2_")
    videos_dir = output_dir / "videos"
    meta_dir = output_dir / "meta"
    actions_dir = output_dir / "actions"
    actions_pred_dir = output_dir / "actions_pred"
    actions_gt_dir = output_dir / "actions_gt"
    action_plots_dir = output_dir / "action_plots"
    states_pred_dir = output_dir / "states_pred"
    states_gt_dir = output_dir / "states_gt"

    effective_prefix = resolve_prefix(args)
    if main_proc:
        videos_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)
        if args.action_injection == "register" and args.save_actions:
            actions_dir.mkdir(parents=True, exist_ok=True)
            actions_pred_dir.mkdir(parents=True, exist_ok=True)
            actions_gt_dir.mkdir(parents=True, exist_ok=True)
            action_plots_dir.mkdir(parents=True, exist_ok=True)
            states_pred_dir.mkdir(parents=True, exist_ok=True)
            states_gt_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            output_dir / "resolved_eval_config.json", serializable_args(args)
        )
        write_model_log(
            output_dir,
            args,
            title="WorldArena Track 2 data-engine WAM inference run",
            extra_lines=[
                f"track2_root:       {Path(args.track2_root).resolve()}",
                f"tasks:             {args.tasks if args.tasks else '<all>'}",
                f"task_dir:          {args.task_dir}",
                f"clip_sampling:     {args.clip_sampling}",
                f"rollout_target:    {args.rollout_target_frames}",
                f"arch:              {args.arch}",
                f"latent_frames_per_chunk: {args.latent_frames_per_chunk}",
                f"effective_prefix:  {effective_prefix!r}",
                f"action_injection:  {args.action_injection}",
                f"action_source:     {args.action_source}",
                f"requested_state_source: {args._requested_state_source}",
                f"state_source_for_load: {args.state_source}",
                f"state_register_inferred: {args._state_register_inferred}",
                f"action_stats_path: {args.action_stats_path}",
                f"state_stats_path:  {args.state_stats_path}",
                f"conditioning_state_hdf5: {args.conditioning_state_hdf5 or '<none>'}",
                f"gt_state_root:     {args.gt_state_root or '<none>'}",
            ],
        )
        print(f"[output_dir] {output_dir}", flush=True)
    maybe_barrier()

    episodes = collect_input_episodes(args)
    if args.limit > 0:
        episodes = episodes[: args.limit]
    if not episodes:
        if main_proc:
            print(f"No episodes found under {args.track2_root}", file=sys.stderr)
        cleanup_distributed(world)
        return

    my_episodes = episodes[rank::world]
    if main_proc:
        print(
            f"world_size={world} total_episodes={len(episodes)} "
            f"tasks={len({task for task, *_ in episodes})} "
            f"per_rank={len(my_episodes)} out={output_dir}",
            flush=True,
        )
        print(f"[prefix] effective: {effective_prefix!r}", flush=True)

    bundle = build_inference_bundle(args, device)
    use_register = args.action_injection == "register"
    target_frames = (
        int(args.rollout_target_frames)
        if args.rollout_target_frames is not None
        else int(args.num_frames)
    )

    print(f"[rank {rank}] generating {len(my_episodes)} episodes", flush=True)
    start_time = time.time()
    rendered = 0
    skipped = 0
    for index, (task, episode, json_path, first_frame_path, data_path) in enumerate(
        my_episodes
    ):
        task_video_dir = videos_dir / task
        task_meta_dir = meta_dir / task
        task_action_dir = actions_dir / task
        task_action_pred_dir = actions_pred_dir / task
        task_action_gt_dir = actions_gt_dir / task
        task_action_plot_dir = action_plots_dir / task
        task_state_pred_dir = states_pred_dir / task
        task_state_gt_dir = states_gt_dir / task
        out_path = task_video_dir / f"episode{episode}.mp4"
        action_path = task_action_dir / f"episode{episode}.npy"
        action_pred_path = task_action_pred_dir / f"episode{episode}.npy"
        action_gt_path = task_action_gt_dir / f"episode{episode}.npy"
        action_plot_path = task_action_plot_dir / f"episode{episode}.png"
        state_pred_path = task_state_pred_dir / f"episode{episode}.npy"
        state_gt_path = task_state_gt_dir / f"episode{episode}.npy"
        if out_path.exists() and out_path.stat().st_size > 0 and not args.overwrite:
            skipped += 1
            continue

        task_video_dir.mkdir(parents=True, exist_ok=True)
        task_meta_dir.mkdir(parents=True, exist_ok=True)
        if use_register and args.save_actions:
            task_action_dir.mkdir(parents=True, exist_ok=True)
            task_action_pred_dir.mkdir(parents=True, exist_ok=True)
            task_action_gt_dir.mkdir(parents=True, exist_ok=True)
            task_action_plot_dir.mkdir(parents=True, exist_ok=True)
            task_state_pred_dir.mkdir(parents=True, exist_ok=True)
            task_state_gt_dir.mkdir(parents=True, exist_ok=True)

        raw_prompt = load_engine_prompt(json_path)
        if not raw_prompt:
            print(
                f"[rank {rank}] WARN empty prompt for {task}/episode{episode}; skipping",
                flush=True,
            )
            continue
        prompt = (
            f"{effective_prefix} {raw_prompt}".strip()
            if effective_prefix
            else raw_prompt
        )
        image = Image.open(first_frame_path).convert("RGB")

        action_raw: np.ndarray | None = None
        action_gt_raw: np.ndarray | None = None
        gt_state_hdf5_for_plot: Path | None = None
        rollout_chunks = 1
        try:
            if use_register:
                assert action_stats is not None
                gt_state_hdf5 = resolve_gt_state_hdf5(
                    args.gt_state_root,
                    task,
                    args.task_dir,
                    episode,
                )
                conditioning_state_hdf5 = resolve_conditioning_state_hdf5(
                    args.conditioning_state_hdf5,
                    data_path,
                    gt_state_hdf5,
                )
                conditioning_state = (
                    load_resampled_joint_state(
                        conditioning_state_hdf5,
                        target_frames,
                    )
                    if conditioning_state_hdf5 is not None
                    else None
                )
                gt_state_hdf5_for_plot = (
                    gt_state_hdf5
                    if gt_state_hdf5 is not None
                    else conditioning_state_hdf5
                )
                if gt_state_hdf5_for_plot is None:
                    action_gt_raw = None
                elif (
                    conditioning_state_hdf5 is not None
                    and gt_state_hdf5_for_plot == conditioning_state_hdf5
                ):
                    action_gt_raw = conditioning_state
                else:
                    action_gt_raw = load_resampled_joint_state(
                        gt_state_hdf5_for_plot,
                        target_frames,
                    )
                first_state = (
                    load_first_joint_state(data_path)
                    if args.condition_first_action
                    else None
                )
                if first_state is None:
                    print(
                        f"[rank {rank}] WARN missing first joint state for "
                        f"{task}/episode{episode}; using zeros",
                        file=sys.stderr,
                        flush=True,
                    )
                    first_state = np.zeros(ACTION_DIMS["joint"], dtype=np.float32)

                video, action_raw, rollout_chunks = sample_register_rollout(
                    bundle=bundle,
                    prompt=prompt,
                    image=image,
                    args=args,
                    device=device,
                    seed=args.seed,
                    first_state=first_state,
                    action_stats=action_stats,
                    target_frames=target_frames,
                    conditioning_state=conditioning_state,
                )
            elif args.arch == "autoregressive" and args.clip_sampling == "window":
                video, rollout_chunks = sample_text_rollout(
                    bundle=bundle,
                    prompt=prompt,
                    image=image,
                    args=args,
                    device=device,
                    seed=args.seed,
                    target_frames=target_frames,
                )
            else:
                video = sample_text_only(
                    bundle=bundle,
                    prompt=prompt,
                    image=image,
                    args=args,
                    device=device,
                    seed=args.seed,
                    frame_count=target_frames,
                )
        except Exception as exc:
            print(
                f"[rank {rank}] {task}/episode{episode} failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
            continue

        save_video_mp4(video, args.validation_fps, out_path)

        action_meta = None
        state_meta = None
        if action_raw is not None and args.save_actions:
            pred_state_raw = action_raw
            gt_state_raw = action_gt_raw
            atomic_save_npy(action_path, pred_state_raw)
            atomic_save_npy(action_pred_path, pred_state_raw)
            atomic_save_npy(state_pred_path, pred_state_raw)
            gt_meta = None
            state_gt_meta = None
            plot_meta = None
            if gt_state_raw is not None:
                atomic_save_npy(action_gt_path, gt_state_raw)
                atomic_save_npy(state_gt_path, gt_state_raw)
                save_action_prediction_plot(gt_state_raw, pred_state_raw, action_plot_path)
                gt_meta = {
                    "path": str(action_gt_path.relative_to(output_dir)),
                    "shape": list(gt_state_raw.shape),
                    "dtype": str(gt_state_raw.dtype),
                    "source_hdf5": (
                        str(gt_state_hdf5_for_plot)
                        if gt_state_hdf5_for_plot is not None
                        else None
                    ),
                }
                state_gt_meta = {
                    "path": str(state_gt_path.relative_to(output_dir)),
                    "shape": list(gt_state_raw.shape),
                    "dtype": str(gt_state_raw.dtype),
                    "source_hdf5": (
                        str(gt_state_hdf5_for_plot)
                        if gt_state_hdf5_for_plot is not None
                        else None
                    ),
                }
                plot_meta = str(action_plot_path.relative_to(output_dir))
            state_meta = {
                "pred_path": str(state_pred_path.relative_to(output_dir)),
                "gt": state_gt_meta,
                "plot_path": plot_meta,
                "shape": list(pred_state_raw.shape),
                "dtype": str(pred_state_raw.dtype),
                "source": "joint",
                "units": "raw_joint_state_vector",
                "reference": conditioning_state_reference_label(
                    args.conditioning_state_hdf5,
                    args.gt_state_root,
                ),
                "prediction_rule": "chunk_reference_state_plus_predicted_relative_action",
            }
            action_meta = {
                "path": str(action_path.relative_to(output_dir)),
                "pred_path": str(action_pred_path.relative_to(output_dir)),
                "gt": gt_meta,
                "plot_path": plot_meta,
                "shape": list(pred_state_raw.shape),
                "dtype": str(pred_state_raw.dtype),
                "source": "joint",
                "units": "raw_joint_state_vector",
                "reference": conditioning_state_reference_label(
                    args.conditioning_state_hdf5,
                    args.gt_state_root,
                ),
                "note": "legacy action path; payload is decoded predicted state trajectory",
            }

        atomic_write_json(
            task_meta_dir / f"episode{episode}.json",
            {
                "prompt": prompt,
                "raw_prompt": raw_prompt,
                "task": task,
                "episode": episode,
                "num_frames": int(video.shape[1]),
                "requested_num_frames": int(args.num_frames),
                "target_frames": int(target_frames),
                "clip_sampling": args.clip_sampling,
                "rollout_chunks": int(rollout_chunks),
                "height": int(args.height),
                "width": int(args.width),
                "seed": int(args.seed),
                "model_ckpt": str(args.model_ckpt),
                "action": action_meta,
                "state": state_meta,
            },
        )

        rendered += 1
        elapsed = time.time() - start_time
        rate = rendered / elapsed if elapsed > 0 else 0.0
        remaining = (
            (len(my_episodes) - (index + 1)) / rate if rate > 0 else float("inf")
        )
        print(
            f"[rank {rank}] {index + 1}/{len(my_episodes)} {task}/ep{episode} "
            f"({rate:.2f} ep/s, ~{remaining / 60:.1f} min left) -> "
            f"{task}/{out_path.name}",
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
