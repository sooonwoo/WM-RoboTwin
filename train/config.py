"""CLI config for Wan fine-tuning."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

try:
    import torch.distributed as dist
except ModuleNotFoundError:
    dist = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT_PATH = PROJECT_ROOT / "hf" / "ckpts" / "Wan2.2-TI2V-5B"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "hf" / "data" / "train"
WAN_VAE_TEMPORAL_STRIDE = 4
DEFAULT_PROMPT_PREFIX = (
    "In a fixed robotic workspace, generate a rigid, physically consistent "
    "embodied robotic arm. The arm maintains high stability with no deformation "
    "and enters the frame to"
)


def _parse_csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def parse_args(rank: int = 0, world: int = 1) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Fine-tune the Wan2.2 TI2V Video World Model on RoboTwin clips."),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.set_defaults(
        cameras="head_camera",
        modalities="rgb",
    )

    model = parser.add_argument_group("Model / output")
    model.add_argument(
        "--ckpt_dir",
        default=str(DEFAULT_CKPT_PATH),
        help="Local Wan2.2 TI2V checkpoint directory.",
    )
    model.add_argument(
        "--config_name",
        default="ti2v-5B",
        help="Wan config key from wan.configs.WAN_CONFIGS.",
    )
    model.add_argument(
        "--output_dir",
        default=None,
        help="Directory for logs, checkpoints, and validation samples.",
    )
    model.add_argument(
        "--run_name",
        default=None,
        help="Optional suffix for auto-generated output directories.",
    )
    model.add_argument(
        "--resume_from",
        default=None,
        help="Checkpoint directory to resume from.",
    )
    model.add_argument(
        "--reset_lr_schedule",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load checkpoint weights but start optimizer/scheduler from step 0.",
    )
    model.add_argument(
        "--strict_load",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use strict model state_dict loading when resuming.",
    )

    data = parser.add_argument_group("Data")
    data.add_argument(
        "--data_root",
        default=str(DEFAULT_DATA_ROOT),
        help="RoboTwin training data root.",
    )
    data.add_argument(
        "--modalities",
        default="rgb",
        help="Comma-separated input modalities. Supported values are rgb and depth.",
    )
    data.add_argument(
        "--num_train_frames",
        type=int,
        default=121,
        help=(
            "Frames per training clip; must satisfy (num_train_frames - 1) %% 4 == 0."
        ),
    )
    data.add_argument(
        "--clip_sampling",
        default="uniform",
        choices=["uniform", "window"],
        help="Frame sampling mode: uniform covers the full episode; window uses a contiguous local horizon.",
    )
    data.add_argument(
        "--arch",
        default="bidirectional",
        choices=["bidirectional", "autoregressive"],
        help="Training/validation architecture: bidirectional uses full-clip I2V; autoregressive uses causal teacher forcing and rollout validation.",
    )
    data.add_argument(
        "--latent_frames_per_chunk",
        type=int,
        default=2,
        help=(
            "Latent video frames per causal teacher-forcing target block "
            "when --arch autoregressive."
        ),
    )
    data.add_argument(
        "--mode",
        default="video",
        choices=["video", "action_input", "action_predict"],
        help=(
            "Training mode. video: text + first-frame I2V, no action. "
            "action_input: IRASim-style frame-level absolute joint-state AdaLN "
            "conditioning (bidirectional, action is an input, no action loss). "
            "action_predict: DreamZero register path that also denoises action "
            "(bidirectional denoises the whole action sequence at once; "
            "autoregressive uses chunked causal rollout)."
        ),
    )
    data.add_argument(
        "--action_stats_path",
        default=None,
        help=(
            "q99 stats JSON for action targets. Default in --mode action_predict: "
            "<data_root parent>/action_q99_stats_joint_ar_chunked.json."
        ),
    )
    data.add_argument(
        "--state_stats_path",
        default=None,
        help=(
            "q99 stats JSON for state register inputs. Default in action modes: "
            "<data_root parent>/state_q99_stats_joint.json."
        ),
    )
    data.add_argument(
        "--pad_short_clip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pad clips shorter than --num_train_frames instead of dropping them.",
    )
    data.add_argument(
        "--height",
        type=int,
        default=480,
        help="Training frame height; must be divisible by 32.",
    )
    data.add_argument(
        "--width",
        type=int,
        default=640,
        help="Training frame width; must be divisible by 32.",
    )
    data.add_argument(
        "--instruction_pool",
        default="filtered_seen",
        choices=["filtered_seen", "seen", "unseen"],
        help="Instruction split used to build text prompts.",
    )
    data.add_argument(
        "--prompt_prefix",
        default=DEFAULT_PROMPT_PREFIX,
        help="Text prefix prepended to each RoboTwin instruction.",
    )
    data.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional task names to include; uses all tasks when omitted.",
    )
    data.add_argument(
        "--resize_method",
        default="flashvsr",
        choices=["flashvsr", "bilinear"],
        help="flashvsr uses the offline head-camera cache; bilinear reads HDF5 directly.",
    )
    data.add_argument(
        "--val_ratio",
        type=float,
        default=0.05,
        help="Fraction of trajectories reserved for validation.",
    )
    data.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Training dataloader worker count.",
    )
    data.add_argument(
        "--val_num_workers",
        type=int,
        default=0,
        help="Validation dataloader worker count.",
    )

    optim = parser.add_argument_group("Optimizer / schedule")
    optim.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Training batch size per process.",
    )
    optim.add_argument(
        "--val_batch_size",
        type=int,
        default=1,
        help="Validation batch size per process.",
    )
    optim.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="Micro-batches to accumulate before each optimizer step.",
    )
    optim.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="AdamW base learning rate.",
    )
    optim.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="AdamW weight decay.",
    )
    optim.add_argument(
        "--adam_beta1",
        type=float,
        default=0.9,
        help="AdamW beta1.",
    )
    optim.add_argument(
        "--adam_beta2",
        type=float,
        default=0.999,
        help="AdamW beta2.",
    )
    optim.add_argument(
        "--adam_eps",
        type=float,
        default=1e-8,
        help="AdamW epsilon.",
    )
    optim.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Gradient clipping norm; set <= 0 to disable clipping.",
    )
    optim.add_argument(
        "--num_train_epochs",
        type=int,
        default=50,
        help="Number of training epochs.",
    )
    optim.add_argument(
        "--lr_warmup_steps",
        type=int,
        default=50,
        help="Linear warmup steps before cosine decay.",
    )

    flow = parser.add_argument_group("Flow matching")
    flow.add_argument(
        "--sigma_sampling",
        default="beta",
        choices=["uniform", "logit_normal", "beta"],
        help="Noise timestep distribution used for flow-matching training.",
    )
    flow.add_argument(
        "--logit_mean",
        type=float,
        default=0.0,
        help="Mean for logit-normal sigma sampling.",
    )
    flow.add_argument(
        "--logit_std",
        type=float,
        default=1.0,
        help="Stddev for logit-normal sigma sampling.",
    )
    flow.add_argument(
        "--sigma_beta_alpha",
        type=float,
        default=3.0,
        help="Alpha for beta sigma sampling.",
    )
    flow.add_argument(
        "--sigma_beta_beta",
        type=float,
        default=1.0,
        help="Beta for beta sigma sampling.",
    )
    flow.add_argument(
        "--flow_shift",
        type=float,
        default=5.0,
        help="Shift applied to sampled flow-matching sigmas.",
    )
    flow.add_argument(
        "--text_dropout",
        type=float,
        default=0.1,
        help="Probability of dropping text conditioning during training.",
    )
    flow.add_argument(
        "--action_loss_coef",
        type=float,
        default=1.0,
        help="Weight for the auxiliary action-register denoising loss in --mode action_predict.",
    )

    runtime = parser.add_argument_group("Runtime / bookkeeping")
    runtime.add_argument(
        "--precision",
        default="bf16",
        choices=["bf16", "fp32"],
        help="DiT compute precision.",
    )
    runtime.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable activation checkpointing for Wan DiT blocks.",
    )
    runtime.add_argument(
        "--text_encoder_on_cpu",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep the frozen T5 text encoder on CPU.",
    )
    runtime.add_argument(
        "--smoke_test",
        action="store_true",
        help=(
            "Validate local imports, checkpoint path, and dataloaders "
            "without loading model weights."
        ),
    )
    runtime.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed; rank is added in distributed runs.",
    )
    runtime.add_argument(
        "--logging_steps",
        type=int,
        default=10,
        help="Optimizer steps between train logs.",
    )
    runtime.add_argument(
        "--validate_before_training",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run one validation pass before the first training epoch.",
    )
    runtime.add_argument(
        "--validate_every_n_epochs",
        type=int,
        default=1,
        help="Run validation every N epochs.",
    )
    runtime.add_argument(
        "--num_validation_videos",
        type=int,
        default=3,
        help="Number of validation videos to sample; autoregressive uses them for rollout metrics.",
    )
    runtime.add_argument(
        "--num_val_frames",
        type=int,
        default=121,
        help="Total frames to generate for autoregressive validation rollout.",
    )
    runtime.add_argument(
        "--validation_inference_steps",
        type=int,
        default=50,
        help="Denoising steps for validation video sampling.",
    )
    runtime.add_argument(
        "--validation_guidance_scale",
        type=float,
        default=5.0,
        help="Classifier-free guidance scale for validation sampling.",
    )
    runtime.add_argument(
        "--validation_state_feedback",
        choices=("gt", "predicted"),
        default="predicted",
        help=(
            "State source for autoregressive validation rollout in --mode action_predict. "
            "gt uses the validation trajectory; predicted feeds back states "
            "decoded from the model-predicted relative actions."
        ),
    )
    runtime.add_argument(
        "--validation_fps",
        type=int,
        default=24,
        help="FPS metadata for logged validation videos.",
    )
    runtime.add_argument(
        "--save_every_n_epochs",
        type=int,
        default=1,
        help="Save a checkpoint every N epochs.",
    )
    runtime.add_argument(
        "--keep_last_n",
        type=int,
        default=1,
        help="Number of recent epoch checkpoints to keep.",
    )
    runtime.add_argument(
        "--save_full_sd_at_final",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also gather model_full.pt at final save. Heavy for 5B models.",
    )
    runtime.add_argument(
        "--report_to",
        default="wandb",
        choices=["none", "wandb"],
        help="Experiment logging backend.",
    )
    runtime.add_argument(
        "--wandb_project",
        default="WAN2.2-FT-RoboTwin",
        help="wandb project name.",
    )
    runtime.add_argument(
        "--wandb_run_name",
        default=None,
        help="Optional wandb run name.",
    )

    args = parser.parse_args()
    args.use_depth = "depth" in _parse_csv(args.modalities)
    # Derived flag for code shared with inference (model.sampling reads it).
    args.use_action = args.mode != "video"
    validate_args(args)
    if args.output_dir is not None:
        args.output_dir = str(Path(args.output_dir))
    else:
        timestamp = [datetime.now().strftime("%Y%m%d_%H%M%S")] if rank == 0 else [None]
        if world > 1 and dist is not None and dist.is_initialized():
            dist.broadcast_object_list(timestamp, src=0)

        suffix = f"_{args.run_name}" if args.run_name else ""
        args.output_dir = str(
            PROJECT_ROOT / "outputs" / "train" / f"{timestamp[0]}{suffix}"
        )
    if args.wandb_run_name is None:
        args.wandb_run_name = Path(args.output_dir).name
    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.height % 32 != 0 or args.width % 32 != 0:
        raise ValueError("--height and --width must be multiples of 32.")
    if (args.num_train_frames - 1) % WAN_VAE_TEMPORAL_STRIDE != 0:
        raise ValueError(
            "--num_train_frames must satisfy (num_train_frames - 1) %% 4 == 0."
        )
    modalities = _parse_csv(args.modalities)
    unknown_modalities = [m for m in modalities if m not in ("rgb", "depth")]
    if unknown_modalities:
        raise ValueError(f"unknown --modalities values: {unknown_modalities}")
    if "rgb" not in modalities:
        raise ValueError("--modalities must include rgb.")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient_accumulation_steps must be >= 1.")
    if args.batch_size < 1 or args.val_batch_size < 1:
        raise ValueError("--batch_size and --val_batch_size must be >= 1.")
    if args.num_val_frames < 1:
        raise ValueError("--num_val_frames must be >= 1.")
    if (args.num_val_frames - 1) % WAN_VAE_TEMPORAL_STRIDE != 0:
        raise ValueError(
            "--num_val_frames must satisfy (num_val_frames - 1) %% 4 == 0."
        )
    if args.arch == "bidirectional" and args.clip_sampling != "uniform":
        raise ValueError(
            "--arch bidirectional requires --clip_sampling uniform. "
            "Only uniform-bidirectional and window-autoregressive are supported."
        )
    if args.mode == "action_input" and args.arch != "bidirectional":
        # Frame-level state AdaLN conditions every frame of a full clip.
        raise ValueError("--mode action_input requires --arch bidirectional.")
    if args.mode != "video" and args.use_depth:
        # action_input (frame_state) and action_predict (register) both touch
        # the DiT I/O the same way depth does; combining is out of scope.
        raise NotImplementedError(
            "--mode action_input/action_predict is incompatible with depth "
            "modality (both touch the DiT I/O)."
        )
    # --mode action_predict supports both arches:
    #   autoregressive -> chunked causal teacher forcing / rollout
    #   bidirectional  -> full-clip attention, whole action denoised at once

    if args.arch == "autoregressive":
        if args.latent_frames_per_chunk < 1:
            raise ValueError("--latent_frames_per_chunk must be >= 1.")
        latent_frames = (args.num_train_frames - 1) // WAN_VAE_TEMPORAL_STRIDE + 1
        if (latent_frames - 1) % args.latent_frames_per_chunk != 0:
            raise ValueError(
                "--arch autoregressive requires the latent target frame count "
                "to be divisible by --latent_frames_per_chunk. With Wan VAE stride "
                f"{WAN_VAE_TEMPORAL_STRIDE}, got num_train_frames={args.num_train_frames} "
                f"-> latent_frames={latent_frames}, "
                f"target_latent_frames={latent_frames - 1}, "
                f"latent_frames_per_chunk={args.latent_frames_per_chunk}."
            )
        if args.num_train_frames <= 1:
            raise ValueError(
                "--arch autoregressive requires --num_train_frames > 1 for rollout."
            )


__all__ = [
    "parse_args",
    "validate_args",
]
