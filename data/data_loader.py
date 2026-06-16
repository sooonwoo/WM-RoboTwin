"""RoboTwin DataLoader construction and train/val splitting."""

from __future__ import annotations

import random
from pathlib import Path

from torch.utils.data import DataLoader, DistributedSampler

from data.dataset import (
    DEFAULT_CAMERA,
    EMBODIMENT,
    EpisodeRef,
    RobotwinVideoDataset,
    collate_videos,
    scan_episodes,
)


def _default_cache_root(data_root: str | Path) -> Path:
    """Caches live under data_root/<task>/<embodiment>/cache/."""
    return Path(data_root).resolve()


def _make_loader(
    dataset: RobotwinVideoDataset,
    batch_size: int,
    num_workers: int,
    *,
    shuffle: bool = False,
    sampler: DistributedSampler | None = None,
    drop_last: bool = False,
) -> DataLoader:
    """Create a DataLoader with the project collate function and defaults.

    When ``sampler`` is given (distributed runs) it owns shuffling, so the
    DataLoader's own ``shuffle`` is forced off.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_videos,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
    )


def split_train_val_refs(
    refs: list[EpisodeRef],
    val_ratio: float,
    seed: int,
) -> tuple[list[EpisodeRef], list[EpisodeRef]]:
    """Deterministically split episode refs into train and validation subsets."""
    rng = random.Random(seed)
    refs = list(refs)
    rng.shuffle(refs)
    n_val = max(1, int(round(len(refs) * val_ratio)))
    return refs[n_val:], refs[:n_val]


def build_train_val_dataloaders(
    root: str | Path,
    embodiment: str = EMBODIMENT,
    tasks: list[str] | None = None,
    num_train_frames: int = 49,
    video_size: tuple[int, int] = (480, 832),
    batch_size: int = 1,
    val_batch_size: int = 1,
    num_workers: int = 4,
    val_num_workers: int = 0,
    val_ratio: float = 0.05,
    instruction_pool: str = "filtered_seen",
    seed: int = 42,
    cameras: list[str] | tuple[str, ...] = (DEFAULT_CAMERA,),
    modalities: list[str] | tuple[str, ...] = ("rgb",),
    head_rgb_cache_root: str | Path | None = None,
    depth_cache_root: str | Path | None = None,
    load_joint_state: bool = False,
    pad_short: bool = False,
    clip_sampling: str = "uniform",
) -> tuple[DataLoader, DataLoader]:
    """Build train/val DataLoaders sharing one deterministic episode split.

    ``cameras`` applies to the train split. Validation always uses only the
    primary head camera so sampled validation videos match the single-view test
    input format.
    """
    all_refs = scan_episodes(Path(root), embodiment, tasks)
    if not all_refs:
        raise FileNotFoundError(f"No episodes under {root}")
    train_refs, val_refs = split_train_val_refs(all_refs, val_ratio, seed)

    train_ds = RobotwinVideoDataset(
        root=root,
        embodiment=embodiment,
        num_train_frames=num_train_frames,
        video_size=video_size,
        instruction_pool=instruction_pool,
        training=True,
        refs=train_refs,
        cameras=cameras,
        modalities=modalities,
        depth_cache_root=depth_cache_root,
        load_joint_state=load_joint_state,
        head_rgb_cache_root=head_rgb_cache_root,
        pad_short=pad_short,
        clip_sampling=clip_sampling,
    )
    val_ds = RobotwinVideoDataset(
        root=root,
        embodiment=embodiment,
        num_train_frames=num_train_frames,
        video_size=video_size,
        instruction_pool=instruction_pool,
        training=False,
        refs=val_refs,
        cameras=(DEFAULT_CAMERA,),
        modalities=modalities,
        depth_cache_root=depth_cache_root,
        load_joint_state=load_joint_state,
        head_rgb_cache_root=head_rgb_cache_root,
        pad_short=pad_short,
        clip_sampling=clip_sampling,
    )
    return (
        _make_loader(
            train_ds, batch_size, num_workers, shuffle=True, drop_last=True
        ),
        _make_loader(val_ds, val_batch_size, val_num_workers, shuffle=False),
    )


def build_loaders(
    args,
    rank: int,
    world: int,
) -> tuple[DataLoader, DataLoader, DistributedSampler | None]:
    """Build train/val loaders and wrap them with DistributedSamplers if needed."""
    modalities = tuple(m.strip() for m in args.modalities.split(",") if m.strip())
    head_rgb_cache_root = (
        None
        if args.resize_method == "bilinear"
        else _default_cache_root(args.data_root)
    )
    depth_cache_root = (
        _default_cache_root(args.data_root)
        if "depth" in modalities
        else None
    )
    load_joint_state = bool(getattr(args, "use_action", False))

    train_loader, val_loader = build_train_val_dataloaders(
        root=args.data_root,
        num_train_frames=args.num_train_frames,
        video_size=(args.height, args.width),
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        num_workers=args.num_workers,
        val_num_workers=args.val_num_workers,
        val_ratio=args.val_ratio,
        instruction_pool=args.instruction_pool,
        seed=args.seed,
        tasks=args.tasks,
        modalities=modalities,
        head_rgb_cache_root=head_rgb_cache_root,
        depth_cache_root=depth_cache_root,
        load_joint_state=load_joint_state,
        pad_short=args.pad_short_clip,
        clip_sampling=args.clip_sampling,
    )

    if world <= 1:
        return train_loader, val_loader, None

    train_sampler = DistributedSampler(
        train_loader.dataset,
        num_replicas=world,
        rank=rank,
        shuffle=True,
        seed=args.seed,
        drop_last=True,
    )
    val_sampler = DistributedSampler(
        val_loader.dataset,
        num_replicas=world,
        rank=rank,
        shuffle=False,
        drop_last=False,
    )
    train_loader = _make_loader(
        train_loader.dataset,
        args.batch_size,
        args.num_workers,
        sampler=train_sampler,
        drop_last=True,
    )
    val_loader = _make_loader(
        val_loader.dataset,
        args.val_batch_size,
        args.val_num_workers,
        sampler=val_sampler,
        drop_last=False,
    )
    return train_loader, val_loader, train_sampler


__all__ = [
    "build_loaders",
    "build_train_val_dataloaders",
    "split_train_val_refs",
]
