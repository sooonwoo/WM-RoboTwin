"""RoboTwin dataset definitions and per-sample loading."""

from __future__ import annotations

import io
import json
import random
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.action_utils import (
    ACTION_DIMS,
    load_action_array,
    normalize_q99,
    to_relative_joint_action,
)


EMBODIMENT = "aloha-agilex_clean_50"
DEFAULT_CAMERA = "head_camera"
AVAILABLE_CAMERAS: tuple[str, ...] = (
    "head_camera",
    "front_camera",
    "left_camera",
    "right_camera",
)
AVAILABLE_MODALITIES: tuple[str, ...] = ("rgb", "depth")
DEPTH_PERCENTILE_LO = 2.0
DEPTH_PERCENTILE_HI = 98.0


@dataclass
class EpisodeRef:
    """Lightweight pointer to one episode's on-disk artifacts.

    `hdf5_path` is the source of truth for both frames (per-camera JPEG byte
    streams under `observation/{cam}/rgb`) and any future state streams.
    `video_path` is kept for downstream tools but is not read by this loader.
    """

    task: str
    episode_idx: int
    video_path: Path
    instruction_path: Path
    hdf5_path: Path | None = None


def scan_episodes(
    root: str | Path,
    embodiment: str = EMBODIMENT,
    tasks: list[str] | None = None,
) -> list[EpisodeRef]:
    """Discover every (task, episode) under `root/task/embodiment/` with the
    required mp4 + instruction json + hdf5 trio. Returns a flat list of
    `EpisodeRef`; tasks default to all subdirectories of `root`.
    """
    root = Path(root)
    if tasks is None:
        tasks = sorted(p.name for p in root.iterdir() if p.is_dir())

    refs: list[EpisodeRef] = []
    for task in tasks:
        emb_dir = root / task / embodiment
        video_dir = emb_dir / "video"
        instr_dir = emb_dir / "instructions"
        data_dir = emb_dir / "data"
        if not (video_dir.is_dir() and instr_dir.is_dir()):
            continue
        for vp in sorted(video_dir.glob("episode*.mp4")):
            ep_idx = int(vp.stem.removeprefix("episode"))
            ip = instr_dir / f"{vp.stem}.json"
            hp = data_dir / f"{vp.stem}.hdf5"
            if ip.exists() and hp.is_file():
                refs.append(EpisodeRef(task, ep_idx, vp, ip, hp))
    return refs


def _load_camera_frames(
    hdf5_path: Path,
    requested_frame_count: int,
    camera: str = DEFAULT_CAMERA,
    sel: np.ndarray | None = None,
    pad_short: bool = False,
    clip_sampling: str = "uniform",
    window_start: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read `requested_frame_count` JPEG-encoded frames from `observation/{camera}/rgb`.

    Returns `(frames (T,H,W,3) uint8, sel (T,) int64)`. Pass `sel` from the
    primary camera so every aux view shares an identical frame-time grid;
    RoboTwin 2.0 cameras are length-synchronized within an episode.

    ``pad_short`` is forwarded to ``_sample_clip_indices`` only when ``sel``
    is computed here (i.e. for the primary camera). Aux views always re-use
    the primary sel so the pad mode is implicitly inherited.
    """
    with h5py.File(str(hdf5_path), "r") as f:
        rgb_ds = f[f"observation/{camera}/rgb"]
        if sel is None:
            T0 = int(rgb_ds.shape[0])
            sel = _sample_clip_indices(
                T0,
                requested_frame_count,
                pad_short=pad_short,
                clip_sampling=clip_sampling,
                window_start=window_start,
            )
        frames = [
            np.array(Image.open(io.BytesIO(bytes(rgb_ds[int(i)]))).convert("RGB"))
            for i in sel
        ]
    return np.stack(frames, axis=0), sel


def _sample_clip_indices(
    num_total: int,
    num_target: int,
    pad_short: bool = True,
    clip_sampling: str = "uniform",
    window_start: int | None = None,
) -> np.ndarray:
    """Sample `num_target` frame indices from an episode.

    ``uniform`` covers the full episode with evenly spaced indices. Long
    episodes skip frames; short episodes can repeat frames. When
    ``pad_short=True``, short episodes keep natural playback first and then
    freeze on the last frame until ``num_target`` is reached.

    ``window`` samples a contiguous local horizon instead of compressing the
    full episode. Training uses a random valid start when ``window_start`` is
    omitted; validation can pass an explicit start for deterministic clips. If
    the episode is shorter than ``num_target``, ``window`` also freezes the
    last frame because a full contiguous window is unavailable.

    Wan's temporal latent grid requires frame counts of the form ``4k + 1``.
    Therefore ``num_target`` must satisfy ``(num_target - 1) % 4 == 0``.
    """
    assert num_total > 0, "num_total must be positive; empty episodes are invalid"
    assert num_target > 0, "num_target must be positive"
    assert (num_target - 1) % 4 == 0, (
        "Wan temporal latent grid requires num_target to satisfy "
        "(num_target - 1) % 4 == 0"
    )
    if clip_sampling not in ("uniform", "window"):
        raise ValueError(
            f"clip_sampling must be 'uniform' or 'window'; got {clip_sampling!r}"
        )
    if clip_sampling == "window":
        if num_total <= num_target:
            head = np.arange(num_total, dtype=np.int64)
            tail = np.full(num_target - num_total, num_total - 1, dtype=np.int64)
            return np.concatenate([head, tail])
        max_start = num_total - num_target
        start = (
            random.randint(0, max_start)
            if window_start is None
            else int(np.clip(window_start, 0, max_start))
        )
        return np.arange(start, start + num_target, dtype=np.int64)
    if pad_short and num_total < num_target:
        head = np.arange(num_total, dtype=np.int64)
        tail = np.full(num_target - num_total, num_total - 1, dtype=np.int64)
        return np.concatenate([head, tail])
    idx = np.linspace(0, num_total - 1, num=num_target).round().astype(np.int64)
    return np.clip(idx, 0, num_total - 1)


def _resize_chw(frames_thwc: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Bilinear resize a (T,H,W,3) uint8 array to (T,H',W',3) uint8 via torch."""
    t = torch.from_numpy(frames_thwc).permute(0, 3, 1, 2).float()  # (T,3,H,W)
    t = torch.nn.functional.interpolate(
        t, size=size_hw, mode="bilinear", align_corners=False
    )
    t = t.clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    return t.numpy()


def normalize_depth(
    depth: np.ndarray,
    ref: np.ndarray | None = None,
    p_low: float = DEPTH_PERCENTILE_LO,
    p_high: float = DEPTH_PERCENTILE_HI,
) -> np.ndarray:
    """Map raw inverse-depth to float32 in [-1, 1] via percentile clip.

    ``ref`` provides the percentile statistics; defaults to ``depth`` itself.
    At train time pass the episode's first frame as ``ref`` so the same stats
    are reused for every frame; at inference time the first-frame depth is the
    only signal available, so passing it as both ``depth`` and ``ref`` keeps
    the train/test normalization rule identical.
    """
    src = ref if ref is not None else depth
    lo = float(np.percentile(src, p_low))
    hi = float(np.percentile(src, p_high))
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    d = np.clip(depth, lo, hi)
    return (2.0 * (d - lo) / (hi - lo) - 1.0).astype(np.float32)


def _depth_cache_path(
    cache_root: Path,
    task: str,
    embodiment: str,
    camera: str,
    ep_idx: int,
) -> Path:
    """Depth cache path nested under each train episode embodiment directory."""
    return (
        cache_root
        / task
        / embodiment
        / "cache"
        / "depth"
        / camera
        / f"episode{ep_idx}.npy"
    )


def _head_rgb_cache_path(
    cache_root: Path,
    task: str,
    embodiment: str,
    ep_idx: int,
) -> Path:
    """FlashVSR head_camera cache path nested under each embodiment directory."""
    return (
        cache_root
        / task
        / embodiment
        / "cache"
        / "flashvsr"
        / DEFAULT_CAMERA
        / f"episode{ep_idx}.hdf5"
    )


def _resolve_head_hdf5_path(
    cache_root: Path | None,
    ref: EpisodeRef,
    embodiment: str,
) -> Path:
    """Pick which HDF5 holds the primary head_camera RGB stream.

    With ``cache_root`` set (default), we route head_camera reads to the
    FlashVSR 640×480 cache; aux cameras and action streams still come from
    ``ref.hdf5_path``. With ``cache_root=None``, the source 320×240 HDF5 is
    used and the trainer must resize.

    Missing cache files raise FileNotFoundError on purpose — silently falling
    back to the source would mask a stale/partial cache and quietly regress
    sharpness. Build the cache first, or pass ``head_rgb_cache_root=None``.
    """
    if cache_root is None:
        return ref.hdf5_path
    cache_path = _head_rgb_cache_path(
        cache_root,
        ref.task,
        embodiment,
        ref.episode_idx,
    )
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"FlashVSR head_rgb cache missing for {ref.task}/episode{ref.episode_idx}: "
            f"{cache_path}\n"
            "Run `python -u -m utils.preprocesss_flashvsr train` "
            "first, or pass head_rgb_cache_root=None to fall back to the "
            "source 320×240 HDF5 (+ on-the-fly bilinear upscale)."
        )
    return cache_path


def _load_depth_clip(
    cache_path: Path,
    sel: np.ndarray,
    size_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a cached inverse-depth episode, subsample with ``sel``, resize, normalize.

    Returns ``(depth_clip (T,1,H',W') in [-1,1], depth_first (1,H',W'))``. The
    first frame after subsampling drives the percentile clip stats used on the
    whole clip — same rule applies at inference time (first frame -> stats ->
    apply to every future frame), keeping train/test normalization identical.
    """
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"depth cache missing: {cache_path}. Run "
            f"`python -m utils.preprocess train` first."
        )
    arr = np.load(cache_path).astype(np.float32, copy=False)  # (T0, H, W)
    if arr.ndim != 3:
        raise ValueError(f"unexpected depth cache shape at {cache_path}: {arr.shape}")
    sub = arr[sel]  # (T, H, W)
    first = sub[0]  # (H, W)
    norm = normalize_depth(sub, ref=first)  # (T, H, W) in [-1, 1]

    t = torch.from_numpy(norm).unsqueeze(1).float()  # (T, 1, H, W)
    t = torch.nn.functional.interpolate(
        t,
        size=size_hw,
        mode="bilinear",
        align_corners=False,
    )
    t = t.clamp(-1.0, 1.0)
    first_t = t[0].clone()  # (1, H', W')
    return t, first_t


def _load_action_clip(
    hdf5_path: Path,
    source: str,
    sel: np.ndarray,
    stats: object | None = None,
    relative_joint_actions: bool = False,
) -> tuple[torch.Tensor, bool]:
    """Load ``joint_action/vector`` aligned to the RGB frame indices ``sel``.

    Returns ``(action (T_pixel, D) float32, has_action: bool)``. On HDF5
    read failure, ``action`` is zeroed and ``has_action=False`` so the
    sample is silently routed through the unconditional action branch. When
    q99 ``stats`` are supplied, normalization is applied after any relative
    conversion, matching DreamZero's transform order.
    """
    D = ACTION_DIMS[source]
    T = int(sel.shape[0])
    try:
        arr = load_action_array(hdf5_path, source=source, frame_indices=sel)
    except (OSError, KeyError, ValueError):
        return torch.zeros(T, D, dtype=torch.float32), False

    if arr.shape != (T, D):
        return torch.zeros(T, D, dtype=torch.float32), False

    if source == "joint" and relative_joint_actions:
        arr = to_relative_joint_action(arr, arr[0])
    if stats is not None:
        arr = normalize_q99(arr, stats)

    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)), True


class RobotwinVideoDataset(Dataset):
    """Robotwin 2.0 train split for text+image video diffusion FT.

    Returns a primary ``head_camera`` clip plus optional aux camera clips
    sharing the same temporal indices, and (when ``"depth"`` is in
    ``modalities``) a cached Depth-Anything-V2 inverse-depth clip aligned to
    the same indices. The returned dict always has the same keys (including
    ``aux_views``) so downstream collation/assembly is shape-stable regardless
    of which cameras / modalities were requested. Depth keys are only present
    when depth was requested — assemble.py keys off ``"depth" in batch``.

    Wan VAE has temporal stride 4: caller must pick `num_train_frames` such that
    `(num_train_frames - 1)` is divisible by 4 for clean latent alignment.

    Primary head_camera RGB can be read from the FlashVSR-upscaled cache by
    passing ``head_rgb_cache_root``; otherwise the source HDF5 stream is read
    and resized on the fly. Aux cameras and action streams always come from
    the source HDF5.

    __getitem__ returns:
        {
          "video":        FloatTensor (T, 3, H, W) in [-1, 1]   - primary head_camera
          "first_frame":  FloatTensor (3, H, W)    in [-1, 1]   - head_camera[0]
          "prompt":       str
          "task":         str
          "episode":      int
          "aux_views":    dict[str, FloatTensor (T, 3, H, W)]   - always present,
                                                                  empty when no aux cams

          # only present when "depth" in modalities
          "depth":              FloatTensor (T, 1, H, W) in [-1, 1]   - primary cam depth
          "depth_first_frame":  FloatTensor (1, H, W)    in [-1, 1]

          # only present when load_joint_state=True (DreamZero register path)
          "state":      FloatTensor (T_pixel, 14) float32 - raw joint_action/vector
          "has_state":  bool                               - False = HDF5 missing / read fail
        }

    State stream notes
    ------------------
    ``load_joint_state`` adds the raw 14D ``joint_action/vector`` stream used by
    the ar_chunked DreamZero register path. Normalization is applied later after
    chunk references are selected.
    """

    def __init__(
        self,
        root: str | Path,
        embodiment: str = EMBODIMENT,
        tasks: list[str] | None = None,
        num_train_frames: int = 49,
        video_size: tuple[int, int] = (480, 832),
        instruction_pool: str = "filtered_seen",
        training: bool = True,
        refs: list[EpisodeRef] | None = None,
        cameras: list[str] | tuple[str, ...] = (DEFAULT_CAMERA,),
        modalities: list[str] | tuple[str, ...] = ("rgb",),
        depth_cache_root: str | Path | None = None,
        embodiment_for_depth: str | None = None,
        load_joint_state: bool = False,
        head_rgb_cache_root: str | Path | None = None,
        pad_short: bool = False,
        clip_sampling: str = "uniform",
    ) -> None:
        modalities = tuple(modalities)
        unknown_mod = [m for m in modalities if m not in AVAILABLE_MODALITIES]
        if unknown_mod:
            raise ValueError(
                f"unknown modality {unknown_mod}; available {AVAILABLE_MODALITIES}"
            )
        if "rgb" not in modalities:
            raise ValueError(f"'rgb' must always be in modalities; got {modalities!r}")

        cameras = tuple(cameras)
        if len(cameras) == 0 or cameras[0] != DEFAULT_CAMERA:
            raise ValueError(
                f"cameras[0] must be {DEFAULT_CAMERA!r} (primary view); got {cameras!r}"
            )
        aux = cameras[1:]
        unknown = [c for c in aux if c not in AVAILABLE_CAMERAS]
        if unknown:
            raise ValueError(
                f"unknown aux camera(s) {unknown}; available: {AVAILABLE_CAMERAS}"
            )
        if DEFAULT_CAMERA in aux:
            raise ValueError(
                f"{DEFAULT_CAMERA!r} is the primary view and cannot also appear "
                f"in cameras[1:]; got {cameras!r}"
            )
        # aux-view depth not wired yet — keep behavior obvious if requested.
        if "depth" in modalities and aux:
            raise NotImplementedError(
                "depth + aux cameras not yet supported; current depth cache is "
                "primary-camera only"
            )
        if clip_sampling not in ("uniform", "window"):
            raise ValueError(
                f"clip_sampling must be 'uniform' or 'window'; got {clip_sampling!r}"
            )

        self.root = Path(root)
        self.embodiment = embodiment
        self.num_train_frames = num_train_frames
        self.video_size = video_size
        self.instruction_pool = instruction_pool
        self.training = training
        self.cameras: tuple[str, ...] = cameras
        self.aux_cameras: tuple[str, ...] = aux
        self.modalities: tuple[str, ...] = modalities
        self.depth_cache_root = (
            Path(depth_cache_root) if depth_cache_root is not None else None
        )
        # Depth cache layout uses the embodiment dir name; allow override only
        # if someone reorganizes the cache, otherwise reuse the train embodiment.
        self.embodiment_for_depth = embodiment_for_depth or embodiment
        self.load_joint_state: bool = bool(load_joint_state)
        self.head_rgb_cache_root: Path | None = (
            Path(head_rgb_cache_root) if head_rgb_cache_root is not None else None
        )
        self.pad_short: bool = bool(pad_short)
        self.clip_sampling: str = clip_sampling

        self.refs = (
            refs
            if refs is not None
            else scan_episodes(
                self.root,
                embodiment,
                tasks,
            )
        )
        if not self.refs:
            raise FileNotFoundError(f"No episodes found under {self.root}")

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> dict:
        ref = self.refs[idx]

        # Primary head view drives `sel` so all aux views share the exact same
        # frame-time grid for any future state/aux supervision.
        # FlashVSR cache (default) ships head_camera at 640×480 already, so we
        # skip the bilinear upscale step when native resolution matches the
        # requested video_size (also avoids a needless float<->uint8 roundtrip).
        head_hdf5 = _resolve_head_hdf5_path(
            self.head_rgb_cache_root,
            ref,
            self.embodiment,
        )
        window_start = (
            0 if (self.clip_sampling == "window" and not self.training) else None
        )
        frames, sel = _load_camera_frames(
            head_hdf5,
            self.num_train_frames,
            camera=DEFAULT_CAMERA,
            pad_short=self.pad_short,
            clip_sampling=self.clip_sampling,
            window_start=window_start,
        )
        if frames.shape[1:3] != tuple(self.video_size):
            frames = _resize_chw(frames, self.video_size)
        video = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        first_frame = video[0].clone()

        with open(ref.instruction_path) as f:
            instr = json.load(f)
        pool = instr.get(self.instruction_pool) or instr.get("seen") or []
        prompt = (
            random.choice(pool)
            if (self.training and pool)
            else (pool[0] if pool else "")
        )

        # Aux cameras stay on the source HDF5 (FlashVSR cache is head-only for v1).
        # They share `sel` with the primary view so all cameras align temporally.
        aux_views: dict[str, torch.Tensor] = {}
        for cam in self.aux_cameras:
            aux_frames, _ = _load_camera_frames(
                ref.hdf5_path,
                self.num_train_frames,
                camera=cam,
                sel=sel,
            )
            if aux_frames.shape[1:3] != tuple(self.video_size):
                aux_frames = _resize_chw(aux_frames, self.video_size)
            aux_v = (
                torch.from_numpy(aux_frames).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            )
            aux_views[cam] = aux_v

        item = {
            "video": video,
            "first_frame": first_frame,
            "prompt": prompt,
            "task": ref.task,
            "episode": ref.episode_idx,
            "aux_views": aux_views,
        }

        if "depth" in self.modalities:
            if self.depth_cache_root is None:
                raise ValueError(
                    "depth_cache_root is required when depth modality is enabled"
                )
            depth_path = _depth_cache_path(
                self.depth_cache_root,
                ref.task,
                self.embodiment_for_depth,
                DEFAULT_CAMERA,
                ref.episode_idx,
            )
            depth_clip, depth_first = _load_depth_clip(
                depth_path,
                sel,
                self.video_size,
            )
            item["depth"] = depth_clip
            item["depth_first_frame"] = depth_first

        if self.load_joint_state:
            state, has_state = _load_action_clip(ref.hdf5_path, "joint", sel)
            item["state"] = state
            item["has_state"] = has_state

        return item


def collate_videos(batch: list[dict]) -> dict:
    """Stack per-sample tensors into batches; pass through string/int lists.

    `aux_views` is always present per-sample (possibly empty); the collated
    output mirrors it as `dict[str, (B,T,3,H,W)]` (empty when no aux cams).
    Depth keys are stacked only when present on every sample — assemble.py
    reads them via ``batch.get("depth")`` so absence is the RGB-only signal.
    """
    out: dict = {
        "video": torch.stack([b["video"] for b in batch], dim=0),
        "first_frame": torch.stack([b["first_frame"] for b in batch], dim=0),
        "prompt": [b["prompt"] for b in batch],
        "task": [b["task"] for b in batch],
        "episode": [b["episode"] for b in batch],
    }
    aux_keys = list(batch[0]["aux_views"].keys())
    out["aux_views"] = {
        k: torch.stack([b["aux_views"][k] for b in batch], dim=0) for k in aux_keys
    }
    if "depth" in batch[0]:
        out["depth"] = torch.stack([b["depth"] for b in batch], dim=0)
        out["depth_first_frame"] = torch.stack(
            [b["depth_first_frame"] for b in batch],
            dim=0,
        )
    if "action" in batch[0]:
        out["action"] = torch.stack([b["action"] for b in batch], dim=0)
        out["has_action"] = torch.tensor(
            [bool(b["has_action"]) for b in batch],
            dtype=torch.bool,
        )
    if "state" in batch[0]:
        out["state"] = torch.stack([b["state"] for b in batch], dim=0)
        out["has_state"] = torch.tensor(
            [bool(b["has_state"]) for b in batch],
            dtype=torch.bool,
        )
    return out
