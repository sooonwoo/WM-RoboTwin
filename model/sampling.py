"""Validation sampling helpers."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from wan.utils.utils import masks_like

from data.action_utils import (
    JOINT_GRIPPER_DIMS,
    JOINT_RELATIVE_DIMS,
    denormalize_q99,
    preprocess_joint_state,
    select_frame_state,
)
from data.dataset import (
    DEFAULT_CAMERA,
    _load_camera_frames,
    _resize_chw,
    _resolve_head_hdf5_path,
)
from model.wan_bundle import WanTI2VBundle
from utils.distributed import is_main, maybe_barrier

if TYPE_CHECKING:
    from torch.utils.data import Dataset


def _build_i2v_scheduler(
    bundle: WanTI2VBundle,
    args: argparse.Namespace,
    device: torch.device,
) -> FlowUniPCMultistepScheduler:
    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=bundle.num_train_timesteps,
        shift=1,
        use_dynamic_shifting=False,
    )
    scheduler.set_timesteps(
        args.validation_inference_steps,
        device=device,
        shift=args.flow_shift,
    )
    return scheduler


def _timestep_tokens_from_mask(
    denoise_mask: torch.Tensor,
    timestep: torch.Tensor,
    seq_len: int,
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    temp_ts = (
        denoise_mask[0][:, :: patch_size[1], :: patch_size[2]] * timestep
    ).flatten()
    pad = seq_len - temp_ts.size(0)
    if pad > 0:
        temp_ts = torch.cat([temp_ts, temp_ts.new_ones(pad) * timestep])
    return temp_ts.unsqueeze(0)


def _decode_relative_action_to_raw_state(
    action_model: torch.Tensor,
    action_stats,
    reference_state: torch.Tensor,
) -> torch.Tensor:
    if action_model.dim() != 2 or int(action_model.size(-1)) != 14:
        raise ValueError(
            f"action_model must have shape (T, 14); got {tuple(action_model.shape)}"
        )
    if reference_state.dim() != 1 or int(reference_state.size(0)) != 14:
        raise ValueError(
            f"reference_state must have shape (14,); got {tuple(reference_state.shape)}"
        )

    relative_action = action_model.detach().to(
        device=reference_state.device, dtype=torch.float32
    )
    if action_stats is not None:
        relative_action = denormalize_q99(relative_action, action_stats)

    reference = reference_state.to(
        device=relative_action.device, dtype=relative_action.dtype
    )
    absolute_state = relative_action.clone()
    relative_dims = list(JOINT_RELATIVE_DIMS)
    gripper_dims = list(JOINT_GRIPPER_DIMS)
    absolute_state[..., relative_dims] = (
        absolute_state[..., relative_dims] + reference[relative_dims]
    )
    absolute_state[..., gripper_dims] = absolute_state[..., gripper_dims].clamp(
        0.0, 1.0
    )
    return absolute_state.contiguous()


def _decode_rollout_action_states(
    action_model: torch.Tensor,
    gt_state: torch.Tensor | None,
    args: argparse.Namespace,
    bundle: WanTI2VBundle,
    actions_per_block: int | None = None,
) -> torch.Tensor | None:
    if gt_state is None:
        return None
    if action_model.dim() != 2 or int(action_model.size(-1)) != 14:
        raise ValueError(
            "rollout action_model must have shape (T, 14); "
            f"got {tuple(action_model.shape)}"
        )
    if gt_state.dim() != 2 or int(gt_state.size(-1)) != 14:
        raise ValueError(
            f"rollout gt_state must have shape (T, 14); got {tuple(gt_state.shape)}"
        )
    action_stats = getattr(args, "_action_stats", None)
    if action_stats is None:
        raise ValueError("rollout state decoding requires action q99 stats")

    vae_t_stride = int(bundle.vae_stride[0])
    # Bidirectional one-shot action_predict denoises the whole action sequence as
    # one block anchored at the first frame; callers pass actions_per_block to
    # integrate it as a single chunk rather than the autoregressive per-chunk layout.
    if actions_per_block is not None:
        num_action_per_block = int(actions_per_block)
    else:
        num_action_per_block = int(args.latent_frames_per_chunk) * vae_t_stride
    if num_action_per_block < 1:
        raise ValueError("num_action_per_block must be positive")
    if int(action_model.size(0)) % num_action_per_block != 0:
        raise ValueError(
            "rollout action length must be divisible by num_action_per_block: "
            f"actions={int(action_model.size(0))}, "
            f"num_action_per_block={num_action_per_block}"
        )

    state_feedback = str(getattr(args, "validation_state_feedback", "gt"))
    if state_feedback not in {"gt", "predicted"}:
        raise ValueError(
            "validation_state_feedback must be one of: gt, predicted; "
            f"got {state_feedback!r}"
        )

    gt = gt_state.detach().to(device=action_model.device, dtype=torch.float32)
    parts = [gt[0:1].contiguous()]
    current_state = gt[0].contiguous()
    num_chunks = int(action_model.size(0)) // num_action_per_block
    for chunk_idx in range(num_chunks):
        lo = chunk_idx * num_action_per_block
        hi = lo + num_action_per_block
        action_chunk = action_model[lo:hi]
        if state_feedback == "gt":
            if int(gt.size(0)) <= lo:
                raise ValueError(
                    "GT state is too short for rollout action decoding: "
                    f"need reference index {lo}, got {int(gt.size(0))} frames"
                )
            reference_state = gt[lo]
        else:
            reference_state = current_state
        future_state = _decode_relative_action_to_raw_state(
            action_chunk,
            action_stats,
            reference_state,
        )
        parts.append(future_state.detach())
        current_state = future_state[-1].detach()

    return torch.cat(parts, dim=0).contiguous()


@torch.no_grad()
def i2v_sample(
    inf_model: torch.nn.Module,
    bundle: WanTI2VBundle,
    prompt: str,
    image: Image.Image,
    args: argparse.Namespace,
    device: torch.device,
    seed: int = 0,
    *,
    frame_count: int | None = None,
    state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generate one full-clip image-to-video sample.

    In ``--mode action_input`` with ``state`` supplied, per-latent-frame absolute
    joint states condition every AdaLN gate, matching training; otherwise the
    sample is action-free.
    """

    import torchvision.transforms.functional as TF

    img_t = TF.to_tensor(image.resize((args.width, args.height), Image.LANCZOS))
    img_t = img_t.sub_(0.5).div_(0.5).to(device).unsqueeze(1)

    z_dim = bundle.z_dim
    vae_stride = bundle.vae_stride
    patch_size = bundle.patch_size

    sample_frame_count = (
        int(frame_count) if frame_count is not None else int(args.num_frames)
    )
    f_lat = (sample_frame_count - 1) // vae_stride[0] + 1
    h_lat = args.height // vae_stride[1]
    w_lat = args.width // vae_stride[2]
    seq_len = f_lat * (h_lat // patch_size[1]) * (w_lat // patch_size[2])

    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(
        z_dim,
        f_lat,
        h_lat,
        w_lat,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )

    ctx = bundle.encode_text([prompt])
    ctx_null = bundle.encode_text([""])
    z_first = bundle.vae.encode([img_t])[0].to(device)
    _, mask2 = masks_like([noise], zero=True)
    mask2 = mask2[0].to(device)

    latent = (1.0 - mask2) * z_first + mask2 * noise
    pdtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    guidance = float(args.validation_guidance_scale)
    scheduler = _build_i2v_scheduler(bundle, args, device)

    frame_state = None
    if state is not None and getattr(bundle, "frame_state_dim", None) is not None:
        frame_state = select_frame_state(
            state.to(device=device, dtype=torch.float32).unsqueeze(0),
            latent_frames=f_lat,
            vae_temporal_stride=int(vae_stride[0]),
            state_stats=getattr(args, "_state_stats", None),
        )

    inf_model.eval()
    with torch.amp.autocast(
        "cuda",
        dtype=pdtype,
        enabled=(pdtype == torch.bfloat16),
    ):
        for timestep in scheduler.timesteps:
            t_batch = torch.stack([timestep]).to(device)
            temp_ts = (
                mask2[0][:, :: patch_size[1], :: patch_size[2]] * t_batch
            ).flatten()
            pad = seq_len - temp_ts.size(0)
            if pad > 0:
                temp_ts = torch.cat([temp_ts, temp_ts.new_ones(pad) * t_batch])
            t_tok = temp_ts.unsqueeze(0)

            latent_input = [latent.to(pdtype)]
            pred_null = inf_model(
                latent_input,
                t=t_tok,
                context=[ctx_null[0].to(pdtype)],
                seq_len=seq_len,
                frame_state=frame_state,
            )[0]
            pred_text = inf_model(
                latent_input,
                t=t_tok,
                context=[ctx[0].to(pdtype)],
                seq_len=seq_len,
                frame_state=frame_state,
            )[0]
            pred = pred_null + guidance * (pred_text - pred_null)

            x0 = scheduler.step(
                pred.unsqueeze(0),
                timestep,
                latent.unsqueeze(0),
                return_dict=False,
                generator=generator,
            )[0]
            latent = x0.squeeze(0)
            latent = (1.0 - mask2) * z_first + mask2 * latent

    return bundle.vae.decode([latent])[0]


@torch.no_grad()
def _i2v_action_register_sample(
    inf_model: torch.nn.Module,
    bundle: WanTI2VBundle,
    prompt: str,
    image: Image.Image,
    args: argparse.Namespace,
    device: torch.device,
    seed: int = 0,
    *,
    state: torch.Tensor | None = None,
    frame_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate one full clip with bidirectional one-shot action-register denoising.

    Video tokens attend to the whole clip (no causal/chunk structure) while the
    entire action sequence is denoised in a single block anchored at the first
    frame, mirroring ``--mode action_predict --arch bidirectional`` training.
    """
    if getattr(bundle, "action_register_dim", None) is None:
        raise AssertionError(
            "action-register sampling requires bundle.action_register_dim"
        )

    import torchvision.transforms.functional as TF

    img_t = TF.to_tensor(image.resize((args.width, args.height), Image.LANCZOS))
    img_t = img_t.sub_(0.5).div_(0.5).to(device).unsqueeze(1)

    z_dim = bundle.z_dim
    vae_stride = bundle.vae_stride
    patch_size = bundle.patch_size
    num_train_timesteps = bundle.num_train_timesteps
    vae_temporal_stride = int(vae_stride[0])

    sample_frame_count = int(frame_count)
    f_lat = (sample_frame_count - 1) // vae_stride[0] + 1
    h_lat = args.height // vae_stride[1]
    w_lat = args.width // vae_stride[2]
    seq_len = f_lat * (h_lat // patch_size[1]) * (w_lat // patch_size[2])

    # One block spanning the whole target (num_chunks == 1).
    latent_frames_per_chunk = f_lat - 1
    num_action_per_block = latent_frames_per_chunk * vae_temporal_stride

    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(
        z_dim,
        f_lat,
        h_lat,
        w_lat,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )

    ctx = bundle.encode_text([prompt])
    ctx_null = bundle.encode_text([""])
    z_first = bundle.vae.encode([img_t])[0].to(device)
    _, mask2 = masks_like([noise], zero=True)
    mask2 = mask2[0].to(device)

    latent = (1.0 - mask2) * z_first + mask2 * noise
    pdtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    guidance = float(args.validation_guidance_scale)

    scheduler = _build_i2v_scheduler(bundle, args, device)
    action_scheduler = _build_i2v_scheduler(bundle, args, device)

    action_dim = int(bundle.action_register_dim)
    target_latent_frames = f_lat - 1
    if target_latent_frames < latent_frames_per_chunk:
        raise ValueError(
            "ar_chunked validation sampling requires at least one "
            "full target chunk: "
            f"latent_frames={f_lat}, latent_frames_per_chunk={latent_frames_per_chunk}"
        )
    if target_latent_frames % latent_frames_per_chunk != 0:
        raise ValueError(
            "ar_chunked validation sampling requires "
            "(latent_frames - 1) divisible by latent_frames_per_chunk; "
            f"latent_frames={f_lat}, latent_frames_per_chunk={latent_frames_per_chunk}"
        )
    action_tokens = (
        target_latent_frames // latent_frames_per_chunk
    ) * num_action_per_block
    if action_tokens < 1:
        raise ValueError("register denoise requires at least one action token")
    action_latent = torch.randn(
        1,
        int(action_tokens),
        action_dim,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    if state is None:
        raise ValueError(
            "ar_chunked validation sampling requires a clean state "
            "trajectory for chunk reference state registers"
        )
    if not hasattr(inf_model, "state_encoder"):
        raise AssertionError(
            "ar_chunked validation sampling requires inf_model.state_encoder"
        )
    ref_state, _ = preprocess_joint_state(
        state.to(device=device, dtype=torch.float32).unsqueeze(0),
        latent_frames=f_lat,
        latent_frames_per_chunk=latent_frames_per_chunk,
        vae_temporal_stride=vae_temporal_stride,
        action_stats=None,
        state_stats=getattr(args, "_state_stats", None),
    )
    state_latent = ref_state.to(device=device, dtype=torch.float32)

    inf_model.eval()
    with torch.amp.autocast(
        "cuda",
        dtype=pdtype,
        enabled=(pdtype == torch.bfloat16),
    ):
        for timestep in scheduler.timesteps:
            t_batch = torch.stack([timestep]).to(device)
            temp_ts = (
                mask2[0][:, :: patch_size[1], :: patch_size[2]] * t_batch
            ).flatten()
            pad = seq_len - temp_ts.size(0)
            if pad > 0:
                temp_ts = torch.cat([temp_ts, temp_ts.new_ones(pad) * t_batch])
            t_tok = temp_ts.unsqueeze(0)

            latent_input = [latent.to(pdtype)]
            sigma_action_raw = (
                timestep.to(device=device, dtype=torch.float32)
                / float(num_train_timesteps)
            ).clamp(min=1e-6)
            sigma_action_scaled = timestep.to(device=device, dtype=torch.float32).view(
                1
            )
            action_emb = inf_model.action_register_encoder(
                action_latent.to(torch.float32),
                sigma_action_raw.view(1),
            )
            action_len = int(action_emb.size(1))

            state_emb = inf_model.state_encoder(state_latent.to(torch.float32))
            state_len = int(state_emb.size(1))
            register_tokens = torch.cat([action_emb, state_emb], dim=1)
            register_state_slice = (action_len, action_len + state_len)

            register_kwargs = {
                "register_tokens": register_tokens.to(pdtype),
                "sigma_action": sigma_action_scaled,
                "register_action_slice": (0, action_len),
                "register_state_slice": register_state_slice,
                "num_action_per_block": num_action_per_block,
                "video_bidirectional": True,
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

            x0 = scheduler.step(
                pred.unsqueeze(0),
                timestep,
                latent.unsqueeze(0),
                return_dict=False,
                generator=generator,
            )[0]
            latent = x0.squeeze(0)
            latent = (1.0 - mask2) * z_first + mask2 * latent

            a_start, a_end = 0, action_len
            action_null = inf_model.action_decoder(
                pred_null_result["register_out"][:, a_start:a_end]
            )[0]
            action_text = inf_model.action_decoder(
                pred_text_result["register_out"][:, a_start:a_end]
            )[0]
            action_pred = action_null + guidance * (action_text - action_null)
            action_x0 = action_scheduler.step(
                action_pred.unsqueeze(0),
                timestep,
                action_latent.unsqueeze(0),
                return_dict=False,
                generator=generator,
            )[0]
            action_latent = action_x0.squeeze(0)

    video = bundle.vae.decode([latent])[0]
    return video, action_latent.squeeze(0)


def _load_validation_gt_video(
    val_dataset: "Dataset",
    ref,
    num_val_frames: int,
    clip_sampling: str,
) -> torch.Tensor:
    head_hdf5 = _resolve_head_hdf5_path(
        val_dataset.head_rgb_cache_root,
        ref,
        val_dataset.embodiment,
    )
    frames, _ = _load_camera_frames(
        head_hdf5,
        num_val_frames,
        camera=DEFAULT_CAMERA,
        pad_short=val_dataset.pad_short,
        clip_sampling=clip_sampling,
        window_start=0 if clip_sampling == "window" else None,
    )
    if frames.shape[1:3] != tuple(val_dataset.video_size):
        frames = _resize_chw(frames, val_dataset.video_size)
    return torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 127.5 - 1.0


def pick_validation_prompts(
    val_dataset: "Dataset",
    num_samples: int,
    num_frames: int,
    prompt_prefix: str = "",
    clip_sampling: str = "uniform",
) -> list[dict]:
    """Pick deterministic validation samples for end-of-epoch sampling."""
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")

    out: list[dict] = []
    pool_name = val_dataset.instruction_pool
    for idx, ref in enumerate(val_dataset.refs):
        with open(ref.instruction_path) as f:
            instr = json.load(f)
        pool = instr.get(pool_name) or instr.get("seen") or []
        if not pool:
            continue
        item = val_dataset[idx]
        first_frame = item["first_frame"].clamp(-1, 1).add(1).mul(127.5).to(torch.uint8)
        first_frame_np = first_frame.permute(1, 2, 0).cpu().numpy()
        gt_video = item["video"]
        if num_frames != int(gt_video.size(0)):
            gt_video = _load_validation_gt_video(
                val_dataset,
                ref,
                num_frames,
                clip_sampling,
            )
        raw_prompt = pool[0]
        prompt = (
            f"{prompt_prefix} {raw_prompt}".strip() if prompt_prefix else raw_prompt
        )
        sample = {
            "prompt": prompt,
            "image": Image.fromarray(first_frame_np),
            "gt_video": gt_video,
        }
        if "state" in item:
            sample["state"] = item["state"][:num_frames].clone()
            sample["first_state"] = sample["state"][0].clone()
        out.append(sample)
        if len(out) >= num_samples:
            break
    return out


def _save_video(video: torch.Tensor, fps: int, path: Path | None = None) -> str:
    import imageio.v3 as iio

    arr = ((video.clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).cpu().numpy()
    arr = np.transpose(arr, (1, 2, 3, 0))
    if path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp.close()
        out_path = Path(tmp.name)
    else:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(str(out_path), arr, fps=fps, codec="libx264")
    return str(out_path)


@torch.no_grad()
def i2v_rollout(
    inf_model: torch.nn.Module,
    bundle: WanTI2VBundle,
    prompt: str,
    image: Image.Image,
    args: argparse.Namespace,
    device: torch.device,
    target_frames: int,
    seed: int = 0,
    *,
    state: torch.Tensor | None = None,  # gt states: [# frames, 14]
) -> tuple[torch.Tensor, int, torch.Tensor | None]:
    """Autoregressively generate while preserving generated latent context."""
    import torchvision.transforms.functional as TF

    vae_t_stride = int(bundle.vae_stride[0])
    latent_block = int(args.latent_frames_per_chunk)

    total_latent_frames = (target_frames - 1) // vae_t_stride + 1
    target_latent_frames = total_latent_frames - 1

    use_action = args.use_action
    state_feedback = args.validation_state_feedback

    action_stats = getattr(args, "_action_stats", None)
    predicted_state_parts: list[torch.Tensor] | None = None
    current_state: torch.Tensor | None = None
    if use_action:
        if state_feedback == "predicted":
            current_state = state[0].to(device=device, dtype=torch.float32).contiguous()
            predicted_state_parts = [current_state.unsqueeze(0)]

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

    img_t = TF.to_tensor(image.resize((args.width, args.height), Image.LANCZOS))
    img_t = img_t.sub_(0.5).div_(0.5).to(device).unsqueeze(1)  # [C,1,H,W]
    known_latent = bundle.vae.encode([img_t])[0].to(device=device, dtype=torch.float32)
    if known_latent.dim() != 4 or int(known_latent.size(1)) != 1:
        raise RuntimeError(
            "first-frame VAE encode must produce a single latent frame; "
            f"got {tuple(known_latent.shape)}"
        )

    ctx = bundle.encode_text([prompt])
    ctx_null = bundle.encode_text([""])
    action_known: torch.Tensor | None = None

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

            state_latent = None
            action_latent = None
            chunk_reference_state = None
            if use_action:
                action_dim = int(bundle.action_register_dim)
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
                if state_feedback == "gt":
                    state_for_register = state[:state_frames].to(
                        device=device, dtype=torch.float32
                    )
                else:
                    known_states = torch.cat(predicted_state_parts, dim=0)

                    if int(known_states.size(0)) < state_frames:
                        pad = current_state.view(1, -1).expand(
                            state_frames - int(known_states.size(0)), -1
                        )
                        state_for_register = torch.cat(
                            [known_states, pad.contiguous()], dim=0
                        )
                    else:
                        state_for_register = known_states
                    chunk_reference_state = current_state

                ref_state, _ = preprocess_joint_state(
                    state_for_register.unsqueeze(0),
                    latent_frames=current_latent_frames,
                    latent_frames_per_chunk=latent_block,
                    vae_temporal_stride=vae_t_stride,
                    action_stats=None,
                    state_stats=getattr(args, "_state_stats", None),
                )
                state_latent = ref_state.to(device=device, dtype=torch.float32)

            scheduler = _build_i2v_scheduler(bundle, args, device)
            action_scheduler = (
                _build_i2v_scheduler(bundle, args, device) if use_action else None
            )
            for timestep in scheduler.timesteps:
                t_batch = torch.stack([timestep]).to(device)
                t_tok = _timestep_tokens_from_mask(
                    denoise_mask,
                    t_batch,
                    seq_len,
                    patch_size,
                )
                latent_input = [latent.to(pdtype)]

                if use_action:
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
                else:
                    pred_null = inf_model(
                        latent_input,
                        t=t_tok,
                        context=[ctx_null[0].to(pdtype)],
                        seq_len=seq_len,
                        causal_frame_block_size=latent_block,
                    )[0]
                    pred_text = inf_model(
                        latent_input,
                        t=t_tok,
                        context=[ctx[0].to(pdtype)],
                        seq_len=seq_len,
                        causal_frame_block_size=latent_block,
                    )[0]
                    pred = pred_null + guidance * (pred_text - pred_null)

                x0 = scheduler.step(
                    pred.unsqueeze(0),
                    timestep,
                    latent.unsqueeze(0),
                    return_dict=False,
                    generator=generator,
                )[0]
                latent = x0.squeeze(0)
                latent = (1.0 - denoise_mask) * prefix_context + denoise_mask * latent

                if use_action:
                    assert action_latent is not None
                    assert action_scheduler is not None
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
            if use_action:
                action_known = action_latent.detach()
                if state_feedback == "predicted":
                    action_current = action_known[:, -num_action_per_block:].squeeze(0)
                    action_future = _decode_relative_action_to_raw_state(
                        action_current,
                        action_stats,
                        chunk_reference_state,
                    )
                    predicted_state_parts.append(action_future.detach())
                    current_state = action_future[-1].detach()

    video = bundle.vae.decode([known_latent])[0]
    action_out = action_known.squeeze(0) if action_known is not None else None
    return video[:, :target_frames].detach().cpu(), num_chunks, action_out


def _gen_mse(video: torch.Tensor, gt_video: torch.Tensor | None) -> float | None:
    if gt_video is None:
        return None
    if video.dim() != 4 or gt_video.dim() != 4:
        return None
    gen = video.detach().to(torch.float32).cpu().permute(1, 0, 2, 3).contiguous()
    gt = gt_video.detach().to(torch.float32).cpu()
    frames = min(gen.size(0), gt.size(0))
    if frames < 1:
        return None
    return float((gen[:frames] - gt[:frames]).pow(2).mean().item())


@torch.no_grad()
def generate_validation_videos(
    bundle: WanTI2VBundle,
    dit: torch.nn.Module,
    val_samples: list[dict],
    args: argparse.Namespace,
    device: torch.device,
    rank: int,
    world: int,
    *,
    epoch: int = 0,
    global_step: int = 0,
) -> list[dict]:
    """Generate validation videos with the active training model.

    Under FSDP, every rank must participate in the sampling forwards; only rank 0
    writes artifacts and returns metadata for logging. This avoids materializing a
    second full DiT on GPU0 during validation.
    """
    if not val_samples:
        return []

    was_training = dit.training
    dit.eval()

    out: list[dict] = []
    use_action = bool(args.use_action)
    validation_dir = Path(args.output_dir) / "validation"
    sample_dir = validation_dir / f"epoch_{int(epoch):04d}_step_{int(global_step):08d}"
    gt_dir = validation_dir / "gt"
    arch = str(getattr(args, "arch", "bidirectional"))
    validation_frame_count = int(args.num_val_frames)

    try:
        for sample_idx, sample in enumerate(val_samples):
            action_latent = None
            rollout_chunks = 1
            gt_video = sample.get("gt_video")
            if arch == "autoregressive":
                video, rollout_chunks, action_latent = i2v_rollout(
                    inf_model=dit,
                    bundle=bundle,
                    prompt=sample["prompt"],
                    image=sample["image"],
                    args=args,
                    device=device,
                    seed=int(args.seed) + sample_idx,
                    state=sample.get("state") if use_action else None,
                    target_frames=int(args.num_val_frames),
                )
            elif args.mode == "action_predict":
                video, action_latent = _i2v_action_register_sample(
                    dit,
                    bundle,
                    sample["prompt"],
                    sample["image"],
                    args,
                    device,
                    seed=int(args.seed) + sample_idx,
                    state=sample.get("state"),
                    frame_count=validation_frame_count,
                )
            else:
                video = i2v_sample(
                    dit,
                    bundle,
                    sample["prompt"],
                    sample["image"],
                    args,
                    device,
                    seed=int(args.seed) + sample_idx,
                    frame_count=validation_frame_count,
                    state=sample.get("state") if use_action else None,
                )

            if is_main(rank):
                gen_path = _save_video(
                    video,
                    args.validation_fps,
                    sample_dir / f"sample_{sample_idx:02d}_gen.mp4",
                )
                action_path = None
                pred_state = None
                state_path = None
                if action_latent is not None:
                    action_path_p = (
                        sample_dir / f"sample_{sample_idx:02d}_action_model.npy"
                    )
                    action_path_p.parent.mkdir(parents=True, exist_ok=True)
                    np.save(
                        action_path_p,
                        action_latent.detach().to(torch.float32).cpu().numpy(),
                    )
                    action_path = str(action_path_p)
                    # Bidirectional one-shot action_predict: actions are a single
                    # block anchored at the first frame, integrated as one chunk.
                    one_shot_block = (
                        int(action_latent.size(0))
                        if arch != "autoregressive"
                        else None
                    )
                    pred_state = _decode_rollout_action_states(
                        action_latent.detach().to(torch.float32),
                        sample.get("state"),
                        args,
                        bundle,
                        actions_per_block=one_shot_block,
                    )
                    if pred_state is not None:
                        state_path_p = (
                            sample_dir / f"sample_{sample_idx:02d}_state_pred.npy"
                        )
                        np.save(state_path_p, pred_state.cpu().numpy())
                        state_path = str(state_path_p)
                gt_path = None
                if gt_video is not None:
                    gt_path_p = gt_dir / f"sample_{sample_idx:02d}_gt.mp4"
                    if not gt_path_p.exists() or gt_path_p.stat().st_size == 0:
                        _save_video(
                            gt_video.permute(1, 0, 2, 3).contiguous(),
                            args.validation_fps,
                            gt_path_p,
                        )
                    gt_path = str(gt_path_p)
                gen_mse = (
                    _gen_mse(video, gt_video) if arch == "autoregressive" else None
                )
                gt_state = None
                sample_state = sample.get("state")
                if pred_state is not None and sample_state is not None:
                    gt_state = sample_state[: pred_state.size(0)].detach().cpu()
                out.append(
                    {
                        "gen": gen_path,
                        "gt": gt_path,
                        "action": action_path,
                        "state_pred": state_path,
                        "gt_state": gt_state,
                        "pred_state": (
                            pred_state.detach().cpu()
                            if pred_state is not None
                            else None
                        ),
                        "prompt": sample["prompt"],
                        "used_register": use_action,
                        "arch": arch,
                        "rollout_chunks": rollout_chunks,
                        "gen_mse": gen_mse,
                    }
                )
            maybe_barrier()
    finally:
        if was_training:
            dit.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    maybe_barrier()
    return out


__all__ = [
    "generate_validation_videos",
    "i2v_rollout",
    "i2v_sample",
    "pick_validation_prompts",
]
