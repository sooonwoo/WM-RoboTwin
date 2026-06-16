"""Joint action/state loading and DreamZero-style normalization.

Only the simulator ``joint_action/vector`` stream is supported. It is a
14-D vector: six joint values plus one gripper per arm, concatenated as
left arm then right arm.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - torch is present in training.
    torch = None


ACTION_SOURCES = ("joint",)
ACTION_DIMS = {"joint": 14}
JOINT_GRIPPER_DIMS = (6, 13)
JOINT_RELATIVE_MASK = np.ones(ACTION_DIMS["joint"], dtype=bool)
JOINT_RELATIVE_MASK[list(JOINT_GRIPPER_DIMS)] = False
JOINT_RELATIVE_DIMS = tuple(int(i) for i in np.nonzero(JOINT_RELATIVE_MASK)[0])


def _check_joint14(x: np.ndarray, name: str) -> None:
    if x.ndim == 0 or x.shape[-1] != ACTION_DIMS["joint"]:
        raise ValueError(
            f"{name} must have last dim {ACTION_DIMS['joint']}, got {x.shape}"
        )


def to_relative_joint_action(
    action: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Convert joint14 actions to reference-relative joint values.

    Joint dims ``0:6`` and ``7:13`` become ``action - reference``. Gripper
    dims ``6`` and ``13`` stay absolute.
    """
    action_np = np.asarray(action, dtype=np.float32)
    ref_np = np.asarray(reference, dtype=np.float32)
    _check_joint14(action_np, "action")
    _check_joint14(ref_np, "reference")
    out = action_np.copy()
    out[..., JOINT_RELATIVE_MASK] = (
        action_np[..., JOINT_RELATIVE_MASK] - ref_np[..., JOINT_RELATIVE_MASK]
    )
    return out.astype(np.float32, copy=False)


def clamp_joint_grippers(action: np.ndarray) -> np.ndarray:
    """Clamp joint14 gripper dims to the valid ``[0, 1]`` range."""
    action_np = np.asarray(action, dtype=np.float32)
    _check_joint14(action_np, "action")
    out = action_np.copy()
    out[..., list(JOINT_GRIPPER_DIMS)] = np.clip(
        out[..., list(JOINT_GRIPPER_DIMS)], 0.0, 1.0
    )
    return out.astype(np.float32, copy=False)


@dataclass(frozen=True)
class ActionStats:
    """Per-dimension q99 statistics for joint action/state streams."""

    source: str
    mode: str
    q01: np.ndarray
    q99: np.ndarray
    minimum: np.ndarray | None = None
    maximum: np.ndarray | None = None
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    kind: str = "action"
    relative_joint_actions: bool = False
    reference: str | None = None
    count: int | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "ActionStats":
        mode = str(d.get("mode", "q99"))
        if mode != "q99":
            raise ValueError(f"only q99 stats are supported, got mode={mode!r}")
        if "q01" not in d or "q99" not in d:
            raise ValueError("q99 stats JSON must contain 'q01' and 'q99'")
        source = str(d.get("source", "joint"))
        stats = cls(
            source=source,
            mode=mode,
            q01=np.asarray(d["q01"], dtype=np.float32),
            q99=np.asarray(d["q99"], dtype=np.float32),
            minimum=(np.asarray(d["min"], dtype=np.float32) if "min" in d else None),
            maximum=(np.asarray(d["max"], dtype=np.float32) if "max" in d else None),
            mean=(np.asarray(d["mean"], dtype=np.float32) if "mean" in d else None),
            std=(np.asarray(d["std"], dtype=np.float32) if "std" in d else None),
            kind=str(d.get("kind", "action")),
            relative_joint_actions=bool(d.get("relative_joint_actions", False)),
            reference=d.get("reference"),
            count=(int(d["count"]) if d.get("count") is not None else None),
        )
        _check_stats_dim(stats)
        return stats

    def to_dict(self) -> dict:
        payload = {
            "source": self.source,
            "mode": self.mode,
            "kind": self.kind,
            "relative_joint_actions": self.relative_joint_actions,
            "reference": self.reference,
            "count": self.count,
            "q01": self.q01.tolist(),
            "q99": self.q99.tolist(),
        }
        optional = {
            "min": self.minimum,
            "max": self.maximum,
            "mean": self.mean,
            "std": self.std,
        }
        for key, value in optional.items():
            if value is not None:
                payload[key] = value.tolist()
        return payload


def _coerce_stats(stats: ActionStats | dict) -> ActionStats:
    return stats if isinstance(stats, ActionStats) else ActionStats.from_dict(stats)


def _check_stats_dim(stats: ActionStats) -> None:
    D = ACTION_DIMS.get(stats.source)
    if D is None:
        raise ValueError(
            f"stats source must be one of {ACTION_SOURCES}, got {stats.source!r}"
        )
    if stats.q01.shape != (D,) or stats.q99.shape != (D,):
        raise ValueError(
            f"q99 stats for {stats.source!r} must have shape ({D},), "
            f"got q01={stats.q01.shape} q99={stats.q99.shape}"
        )


def _is_torch_tensor(x: object) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def normalize_q99(x, stats: ActionStats | dict):
    """Normalize with DreamZero's q99 rule and clamp to ``[-1, 1]``.

    The formula is ``2 * (x - q01) / (q99 - q01) - 1``. If ``q01 == q99`` for a
    dimension, DreamZero leaves that dimension unchanged before clamping.
    """
    st = _coerce_stats(stats)
    _check_stats_dim(st)
    if _is_torch_tensor(x):
        q01 = torch.as_tensor(st.q01, dtype=x.dtype, device=x.device)
        q99 = torch.as_tensor(st.q99, dtype=x.dtype, device=x.device)
        mask = q01 != q99
        normalized = torch.zeros_like(x)
        normalized[..., mask] = (
            2.0 * ((x[..., mask] - q01[mask]) / (q99[mask] - q01[mask])) - 1.0
        )
        normalized[..., ~mask] = x[..., ~mask]
        return torch.clamp(normalized, -1.0, 1.0)

    arr = np.asarray(x, dtype=np.float32)
    _check_joint14(arr, "x")
    q01 = st.q01.astype(np.float32, copy=False)
    q99 = st.q99.astype(np.float32, copy=False)
    mask = q01 != q99
    normalized = np.zeros_like(arr, dtype=np.float32)
    normalized[..., mask] = (
        2.0 * ((arr[..., mask] - q01[mask]) / (q99[mask] - q01[mask])) - 1.0
    )
    normalized[..., ~mask] = arr[..., ~mask]
    return np.clip(normalized, -1.0, 1.0).astype(np.float32, copy=False)


def denormalize_q99(x, stats: ActionStats | dict):
    """Inverse of :func:`normalize_q99` for q99 statistics."""
    st = _coerce_stats(stats)
    _check_stats_dim(st)
    if _is_torch_tensor(x):
        q01 = torch.as_tensor(st.q01, dtype=x.dtype, device=x.device)
        q99 = torch.as_tensor(st.q99, dtype=x.dtype, device=x.device)
        return (x + 1.0) / 2.0 * (q99 - q01) + q01

    arr = np.asarray(x, dtype=np.float32)
    _check_joint14(arr, "x")
    q01 = st.q01.astype(np.float32, copy=False)
    q99 = st.q99.astype(np.float32, copy=False)
    return ((arr + 1.0) / 2.0 * (q99 - q01) + q01).astype(
        np.float32,
        copy=False,
    )


def preprocess_joint_state(
    joint_state,
    latent_frames: int,
    latent_frames_per_chunk: int,
    vae_temporal_stride: int = 4,
    *,
    action_stats=None,
    state_stats=None,
):
    """Build chunk reference states and chunk-relative actions (register path).

    ``joint_state`` is raw ``joint_action/vector`` at selected video-frame rate,
    shape ``(B, T, 14)``. Each autoregressive chunk is anchored by its first
    state. Non-gripper joint dims are represented relative to that anchor;
    gripper dims stay absolute. q99 stats, when supplied, are applied after this
    raw-space conversion, matching DreamZero. Returns ``(ref_state, action)``.
    """
    if joint_state.dim() != 3 or joint_state.size(-1) != 14:
        raise ValueError(
            f"joint_state must have shape (B, T, 14); got {tuple(joint_state.shape)}"
        )
    if latent_frames_per_chunk < 1:
        raise ValueError("latent_frames_per_chunk must be >= 1")
    if vae_temporal_stride != 4:
        raise ValueError("vae_temporal_stride must be 4 (Wan 2.2)")

    target_latent_frames = int(latent_frames) - 1
    if target_latent_frames < latent_frames_per_chunk:
        raise ValueError(
            "ar_chunked joint registers require at least one full target chunk: "
            f"latent_frames={latent_frames}, latent_frames_per_chunk={latent_frames_per_chunk}"
        )
    if target_latent_frames % latent_frames_per_chunk != 0:
        raise ValueError(
            "ar_chunked joint registers require (latent_frames - 1) divisible "
            f"by latent_frames_per_chunk; got latent_frames={latent_frames}, "
            f"latent_frames_per_chunk={latent_frames_per_chunk}"
        )

    frames_per_chunk = latent_frames_per_chunk * vae_temporal_stride
    num_chunks = target_latent_frames // latent_frames_per_chunk
    expected_frames = num_chunks * frames_per_chunk + 1
    if joint_state.size(1) != expected_frames:
        raise ValueError(
            "joint_state frame count must match the selected video window for "
            "ar_chunked registers: "
            f"state_frames={joint_state.size(1)}, expected={expected_frames}"
        )

    ref_idx = torch.arange(num_chunks, device=joint_state.device) * frames_per_chunk
    ref_state = joint_state[:, ref_idx].contiguous()
    target_state = joint_state[:, 1:expected_frames].reshape(
        joint_state.size(0), num_chunks, frames_per_chunk, joint_state.size(-1)
    )
    relative_action = target_state.clone()
    relative_action[..., list(JOINT_RELATIVE_DIMS)] = (
        target_state[..., list(JOINT_RELATIVE_DIMS)]
        - ref_state[:, :, None, list(JOINT_RELATIVE_DIMS)]
    )
    relative_action[..., list(JOINT_GRIPPER_DIMS)] = target_state[
        ..., list(JOINT_GRIPPER_DIMS)
    ]
    if state_stats is not None:
        ref_state = normalize_q99(ref_state, state_stats)
    if action_stats is not None:
        relative_action = normalize_q99(relative_action, action_stats)
    return ref_state, relative_action.reshape(
        joint_state.size(0), -1, joint_state.size(-1)
    )


def select_frame_state(
    joint_state,
    latent_frames: int,
    vae_temporal_stride: int = 4,
    *,
    state_stats=None,
):
    """Sample one absolute joint state per latent frame for frame-level AdaLN.

    Wan's causal VAE maps latent frame ``i`` to raw frame ``i * stride`` (latent
    0 = first frame). Returns ``(B, latent_frames, 14)``. q99 state stats, when
    supplied, normalize the result to the encoder's expected scale.
    """
    if joint_state.dim() != 3 or joint_state.size(-1) != 14:
        raise ValueError(
            f"joint_state must have shape (B, T, 14); got {tuple(joint_state.shape)}"
        )
    expected_frames = (int(latent_frames) - 1) * vae_temporal_stride + 1
    if joint_state.size(1) != expected_frames:
        raise ValueError(
            "joint_state frame count must match the selected video window: "
            f"state_frames={joint_state.size(1)}, expected={expected_frames}"
        )
    idx = torch.arange(int(latent_frames), device=joint_state.device) * vae_temporal_stride
    frame_state = joint_state[:, idx].contiguous()
    if state_stats is not None:
        frame_state = normalize_q99(frame_state, state_stats)
    return frame_state


def compute_q99_stats(
    arrays: list[np.ndarray],
    *,
    source: str = "joint",
    kind: str = "action",
    relative_joint_actions: bool = False,
    reference: str | None = None,
) -> ActionStats:
    """Compute min/max/mean/std/q01/q99 from a list of ``(N, 14)`` arrays."""
    if source != "joint":
        raise ValueError("only source='joint' is supported")
    if not arrays:
        raise ValueError("no arrays supplied for stats computation")

    D = ACTION_DIMS[source]
    flat: list[np.ndarray] = []
    for arr in arrays:
        arr_np = np.asarray(arr, dtype=np.float32)
        _check_joint14(arr_np, "stats array")
        flat.append(arr_np.reshape(-1, D))
    data = np.concatenate(flat, axis=0)
    if data.shape[0] == 0:
        raise ValueError("stats arrays contain no rows")

    return ActionStats(
        source=source,
        mode="q99",
        q01=np.quantile(data, 0.01, axis=0).astype(np.float32),
        q99=np.quantile(data, 0.99, axis=0).astype(np.float32),
        minimum=np.min(data, axis=0).astype(np.float32),
        maximum=np.max(data, axis=0).astype(np.float32),
        mean=np.mean(data, axis=0).astype(np.float32),
        std=np.std(data, axis=0).astype(np.float32),
        kind=kind,
        relative_joint_actions=bool(relative_joint_actions),
        reference=reference,
        count=int(data.shape[0]),
    )


def load_stats(path: str | Path) -> ActionStats:
    """Read a q99 stats JSON file."""
    with Path(path).open() as f:
        return ActionStats.from_dict(json.load(f))


def save_stats(stats: ActionStats, path: str | Path) -> None:
    """Write a q99 stats JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(stats.to_dict(), f, indent=2)


def load_action_array(
    hdf5_path: str | Path,
    source: str = "joint",
    frame_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Load ``joint_action/vector`` as a ``(T, 14)`` float32 array."""
    if source != "joint":
        raise ValueError("only source='joint' is supported for joint_vector loading")

    with h5py.File(str(hdf5_path), "r") as f:
        arr = np.asarray(f["joint_action/vector"][:], dtype=np.float32)

    if arr.ndim != 2 or arr.shape[1] != ACTION_DIMS["joint"]:
        raise ValueError(
            f"joint_action/vector must have shape (T, {ACTION_DIMS['joint']}), "
            f"got {arr.shape}"
        )

    if frame_indices is not None:
        idx = np.clip(np.asarray(frame_indices, dtype=np.int64), 0, arr.shape[0] - 1)
        arr = arr[idx]

    return arr.astype(np.float32, copy=False)
