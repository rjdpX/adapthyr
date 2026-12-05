"""E03.2: Shared BCTransformerPolicy baseline on a subset of libero_spatial.

Trains a single shared policy across selected source tasks and evaluates
closed-loop MuJoCo rollouts on both source and held-out tasks.
"""

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.tensor_utils as TensorUtils
import torch
from easydict import EasyDict
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero.lifelong.datasets import SequenceVLDataset, get_dataset
from libero.lifelong.models import get_policy_class
from libero.lifelong.utils import control_seed
from torch import Tensor, nn
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter

# --- Experiment configuration -------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
SUITE_NAME = "libero_spatial"
SOURCE_TASKS = (0, 2, 5, 8)
HELD_OUT_TASKS = (1, 3)
TASK_EMBS_PATH = ROOT / "datasets/libero_spatial/task_embs_bert.pt"
OUTPUT_ROOT = ROOT / "outputs/e03_2"

SEED = 42
EPOCHS = 2
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
ETA_MIN = 1e-5
GRAD_CLIP = 100.0
SEQ_LEN = 10
NUM_WORKERS = 4
USE_BF16 = False
CHECKPOINT_EVERY = 5
N_EVAL_EPISODES = 2
EVAL_MAX_STEPS = 600
MAX_BATCHES_PER_EPOCH = None
DEVICE = torch.device("cuda:0")


def validate_task_split(
    source_tasks: tuple[int, ...],
    held_out_tasks: tuple[int, ...],
    num_tasks: int,
) -> None:
    """Validate that source and held-out task splits are non-empty, valid, and disjoint."""
    assert source_tasks, "source_tasks must be non-empty"
    assert held_out_tasks, "held_out_tasks must be non-empty"
    assert len(set(source_tasks)) == len(source_tasks), "Duplicate task in source_tasks"
    assert len(set(held_out_tasks)) == len(
        held_out_tasks
    ), "Duplicate task in held_out_tasks"
    overlap = set(source_tasks) & set(held_out_tasks)
    assert not overlap, f"Source and held-out tasks overlap: {sorted(overlap)}"
    for tid in (*source_tasks, *held_out_tasks):
        assert 0 <= tid < num_tasks, f"Task ID {tid} out of range [0, {num_tasks})"


def build_policy_config(device: str, lang_dim: int = 768) -> EasyDict:
    """Build BCTransformerPolicy configuration matching LIBERO defaults."""
    return EasyDict(
        {
            "device": device,
            "data": {
                "seq_len": SEQ_LEN,
                "frame_stack": 1,
                "use_eye_in_hand": True,
                "use_gripper": True,
                "use_joint": True,
                "use_ee": False,
                "img_h": 128,
                "img_w": 128,
                "obs": {
                    "modality": {
                        "rgb": ["agentview_rgb", "eye_in_hand_rgb"],
                        "depth": [],
                        "low_dim": ["gripper_states", "joint_states"],
                    }
                },
                "obs_key_mapping": {
                    "agentview_rgb": "agentview_image",
                    "eye_in_hand_rgb": "robot0_eye_in_hand_image",
                    "gripper_states": "robot0_gripper_qpos",
                    "joint_states": "robot0_joint_pos",
                },
            },
            "train": {
                "use_augmentation": True,
                "grad_clip": GRAD_CLIP,
                "batch_size": BATCH_SIZE,
            },
            "policy": {
                "policy_type": "BCTransformerPolicy",
                "extra_num_layers": 0,
                "extra_hidden_size": 128,
                "embed_size": 64,
                "transformer_input_size": None,
                "transformer_num_layers": 4,
                "transformer_num_heads": 6,
                "transformer_head_output_size": 64,
                "transformer_mlp_hidden_size": 256,
                "transformer_dropout": 0.1,
                "transformer_max_seq_len": SEQ_LEN,
                "color_aug": {
                    "network": "BatchWiseImgColorJitterAug",
                    "network_kwargs": {
                        "input_shape": None,
                        "brightness": 0.3,
                        "contrast": 0.3,
                        "saturation": 0.3,
                        "hue": 0.3,
                        "epsilon": 0.1,
                    },
                },
                "translation_aug": {
                    "network": "TranslationAug",
                    "network_kwargs": {
                        "input_shape": None,
                        "translation": 8,
                    },
                },
                "image_encoder": {
                    "network": "ResnetEncoder",
                    "network_kwargs": {
                        "pretrained": False,
                        "freeze": False,
                        "remove_layer_num": 4,
                        "no_stride": False,
                        "language_fusion": "film",
                    },
                },
                "language_encoder": {
                    "network": "MLPEncoder",
                    "network_kwargs": {
                        "input_size": lang_dim,
                        "hidden_size": 128,
                        "output_size": 128,
                        "num_layers": 1,
                    },
                },
                "temporal_position_encoding": {
                    "network": "SinusoidalPositionEncoding",
                    "network_kwargs": {
                        "input_size": None,
                        "inv_freq_factor": 10,
                        "factor_ratio": None,
                    },
                },
                "policy_head": {
                    "network": "GMMHead",
                    "network_kwargs": {
                        "hidden_size": 1024,
                        "num_layers": 2,
                        "min_std": 0.0001,
                        "num_modes": 5,
                        "low_eval_noise": False,
                        "activation": "softplus",
                    },
                    "loss_kwargs": {
                        "loss_coef": 1.0,
                    },
                },
            },
        }
    )


def load_cached_task_embeddings(path: Path, suite) -> Tensor:
    """Load cached BERT task embeddings and verify alignment with benchmark suite."""
    assert path.exists(), f"Missing cached task embeddings: {path}"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    embs = payload["embeddings"]
    num_tasks = suite.get_num_tasks()
    assert (
        embs.ndim == 2 and embs.shape[0] == num_tasks
    ), f"Unexpected embedding shape {embs.shape} for {num_tasks} tasks"
    assert torch.isfinite(embs).all().item(), "Task embeddings contain nonfinite values"
    for tid in range(num_tasks):
        task = suite.get_task(tid)
        assert (
            payload["task_names"][tid] == task.name
        ), f"Task name mismatch at index {tid}: {payload['task_names'][tid]} != {task.name}"
        assert (
            payload["languages"][tid] == task.language
        ), f"Language mismatch at index {tid}: {payload['languages'][tid]} != {task.language}"
    return embs.float()


def load_source_datasets(
    suite,
    source_tasks: tuple[int, ...],
    task_embs: Tensor,
    cfg: EasyDict,
    datasets_dir: Path,
) -> tuple[ConcatDataset, dict]:
    """Load source task HDF5 demonstrations and verify consistent shape_meta."""
    obs_modality = dict(cfg.data.obs.modality)
    vl_datasets = []
    reference_meta = None
    for idx, tid in enumerate(source_tasks):
        demo_path = datasets_dir / suite.get_task_demonstration(tid)
        assert demo_path.exists(), f"Missing demonstration file: {demo_path}"
        seq_ds, shape_meta = get_dataset(
            dataset_path=str(demo_path),
            obs_modality=obs_modality,
            initialize_obs_utils=(idx == 0),
            seq_len=cfg.data.seq_len,
            hdf5_cache_mode="low_dim",
        )
        if reference_meta is None:
            reference_meta = shape_meta
        else:
            assert (
                shape_meta == reference_meta
            ), f"Task {tid} shape_meta {shape_meta} != reference {reference_meta}"
        vl_datasets.append(SequenceVLDataset(seq_ds, task_embs[tid]))
    return ConcatDataset(vl_datasets), reference_meta


def build_shared_policy(cfg: EasyDict, shape_meta: dict, seed: int) -> nn.Module:
    """Instantiate BCTransformerPolicy with deterministic seed on cfg.device."""
    control_seed(seed)
    policy_cls = get_policy_class(cfg.policy.policy_type)
    policy = policy_cls(cfg, shape_meta).to(cfg.device)
    return policy


def count_parameters(module: nn.Module) -> tuple[int, int]:
    """Return (total_parameters, trainable_parameters)."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def raw_obs_to_policy_input(obs: dict, task_emb: Tensor, cfg: EasyDict) -> dict:
    """Convert single-environment MuJoCo observation dict to batched policy input."""
    data = {"obs": {}, "task_emb": task_emb.unsqueeze(0).to(cfg.device)}
    for modality_list in cfg.data.obs.modality.values():
        for obs_name in modality_list:
            raw_val = torch.from_numpy(obs[cfg.data.obs_key_mapping[obs_name]])
            processed = ObsUtils.process_obs(raw_val, obs_key=obs_name).float()
            data["obs"][obs_name] = processed.unsqueeze(0).to(cfg.device)
    return data


def evaluate_tasks(
    policy: nn.Module,
    suite,
    task_ids: tuple[int, ...],
    task_embs: Tensor,
    cfg: EasyDict,
    n_eval: int,
    max_steps: int,
    seed: int,
) -> dict[str, dict]:
    """Evaluate closed-loop rollouts on fixed initial states for each task."""
    assert n_eval > 0 and max_steps > 0, "n_eval and max_steps must be positive"
    bddl_root = Path(get_libero_path("bddl_files"))
    policy.eval()
    results = {}

    for tid in task_ids:
        task = suite.get_task(tid)
        bddl_file = bddl_root / task.problem_folder / task.bddl_file
        init_states = suite.get_task_init_states(tid)
        num_init = int(init_states.shape[0])

        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_file),
            camera_heights=cfg.data.img_h,
            camera_widths=cfg.data.img_w,
        )
        t0 = time.time()
        num_success = 0
        episode_steps = []
        try:
            for ep in range(n_eval):
                env.seed(seed + ep)
                env.reset()
                obs = env.set_init_state(init_states[ep % num_init])
                for _ in range(5):
                    obs, _, _, _ = env.step([0.0] * 7)

                policy.reset()
                succeeded = False
                steps = 0
                while steps < max_steps:
                    steps += 1
                    data = raw_obs_to_policy_input(obs, task_embs[tid], cfg)
                    action = policy.get_action(data)
                    assert action.shape == (
                        1,
                        7,
                    ), f"Unexpected action shape {action.shape}"
                    obs, _, _, _ = env.step(action[0])
                    if env.check_success():
                        succeeded = True
                        break
                num_success += int(succeeded)
                episode_steps.append(steps)
        finally:
            env.close()

        elapsed = time.time() - t0
        results[str(tid)] = {
            "task_id": tid,
            "task_name": task.name,
            "n_eval": n_eval,
            "num_success": num_success,
            "success_rate": num_success / n_eval,
            "mean_steps": float(np.mean(episode_steps)),
            "eval_seconds": elapsed,
        }
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E03.2 shared BCTransformerPolicy baseline"
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--n-eval", type=int, default=N_EVAL_EPISODES)
    parser.add_argument("--eval-max-steps", type=int, default=EVAL_MAX_STEPS)
    parser.add_argument("--max-batches", type=int, default=MAX_BATCHES_PER_EPOCH)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--bf16", action="store_true", default=USE_BF16)
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY)
    return parser.parse_args()


def save_policy_checkpoint(
    path: Path,
    policy: nn.Module,
    shape_meta: dict,
    run_config: dict,
    metrics: dict | None = None,
    epoch: int | None = None,
) -> None:
    """Save safe weights_only=True compatible policy checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy_state_dict": {
            k: v.detach().cpu() for k, v in policy.state_dict().items()
        },
        "shape_meta": {
            "ac_dim": shape_meta["ac_dim"],
            "all_shapes": dict(shape_meta["all_shapes"]),
            "all_obs_keys": list(shape_meta["all_obs_keys"]),
            "use_images": shape_meta["use_images"],
        },
        "config": run_config,
    }
    if metrics is not None:
        payload["metrics"] = metrics
    if epoch is not None:
        payload["epoch"] = epoch
    torch.save(payload, path)


def main() -> None:
    args = parse_args()
    assert torch.cuda.is_available(), "E03.2 requires CUDA"
    assert args.epochs > 0, f"epochs must be positive, got {args.epochs}"

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / ".libero"))

    suite = benchmark.get_benchmark_dict()[SUITE_NAME](task_order_index=0)
    validate_task_split(SOURCE_TASKS, HELD_OUT_TASKS, suite.get_num_tasks())
    task_embs = load_cached_task_embeddings(TASK_EMBS_PATH, suite)

    cfg = build_policy_config(str(DEVICE), lang_dim=int(task_embs.shape[-1]))
    datasets_dir = Path(get_libero_path("datasets"))
    train_dataset, shape_meta = load_source_datasets(
        suite, SOURCE_TASKS, task_embs, cfg, datasets_dir
    )
    policy = build_shared_policy(cfg, shape_meta, SEED)
    total_params, trainable_params = count_parameters(policy)
    assert (
        total_params == trainable_params
    ), "All policy parameters must be trainable in E03.2"

    run_dir = OUTPUT_ROOT / datetime.now(timezone.utc).strftime(
        f"shared_bc_seed{SEED}_%Y%m%dT%H%M%S_%fZ"
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    run_config = {
        "suite": SUITE_NAME,
        "source_tasks": list(SOURCE_TASKS),
        "held_out_tasks": list(HELD_OUT_TASKS),
        "seed": SEED,
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "max_batches_per_epoch": args.max_batches,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "eta_min": ETA_MIN,
        "grad_clip": GRAD_CLIP,
        "seq_len": SEQ_LEN,
        "num_workers": args.num_workers,
        "bf16": bool(args.bf16),
        "checkpoint_every": args.checkpoint_every,
        "n_eval_episodes": args.n_eval,
        "eval_max_steps": args.eval_max_steps,
        "total_sequences": len(train_dataset),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "task_embs_path": str(TASK_EMBS_PATH.relative_to(ROOT)),
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(DEVICE),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
    }
    (run_dir / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    print(json.dumps(run_config, indent=2))

    dl_gen = torch.Generator(device="cpu").manual_seed(SEED)
    sampler = RandomSampler(train_dataset, generator=dl_gen)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=ETA_MIN
    )

    epoch_losses = []
    epoch_seconds = []
    with SummaryWriter(str(run_dir)) as writer:
        writer.add_text("run/config", json.dumps(run_config, indent=2), 0)
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            policy.train()
            running_loss = 0.0
            n_batches = 0
            for batch_idx, batch in enumerate(train_loader):
                if args.max_batches is not None and batch_idx >= args.max_batches:
                    break
                batch = TensorUtils.map_tensor(
                    batch, lambda x: x.to(DEVICE, non_blocking=True)
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=args.bf16
                ):
                    loss = policy.compute_loss(batch)
                assert torch.isfinite(loss).item(), f"Nonfinite loss at epoch {epoch}"
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), GRAD_CLIP)
                optimizer.step()
                running_loss += float(loss.item())
                n_batches += 1
                if n_batches % 200 == 0:
                    print(
                        f"  epoch {epoch} batch {n_batches} | avg_loss={running_loss / n_batches:.4f}",
                        flush=True,
                    )
            scheduler.step()

            mean_loss = running_loss / max(n_batches, 1)
            elapsed = time.time() - t0
            epoch_losses.append(mean_loss)
            epoch_seconds.append(elapsed)
            writer.add_scalar("train/bc_nll", mean_loss, epoch)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], epoch)
            writer.add_scalar("train/epoch_seconds", elapsed, epoch)
            writer.flush()
            print(
                f"Epoch {epoch:3d}/{args.epochs} | batches={n_batches} | "
                f"bc_nll={mean_loss:.4f} | time={elapsed:.1f}s",
                flush=True,
            )
            if args.checkpoint_every > 0 and epoch % args.checkpoint_every == 0:
                save_policy_checkpoint(
                    run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt",
                    policy,
                    shape_meta,
                    run_config,
                    epoch=epoch,
                )

        source_eval = evaluate_tasks(
            policy,
            suite,
            SOURCE_TASKS,
            task_embs,
            cfg,
            args.n_eval,
            args.eval_max_steps,
            SEED,
        )
        held_out_eval = evaluate_tasks(
            policy,
            suite,
            HELD_OUT_TASKS,
            task_embs,
            cfg,
            args.n_eval,
            args.eval_max_steps,
            SEED,
        )
        for tid_str, res in {**source_eval, **held_out_eval}.items():
            writer.add_scalar(
                f"eval_success/task_{tid_str}", res["success_rate"], args.epochs
            )
        writer.flush()

    source_mean = float(np.mean([r["success_rate"] for r in source_eval.values()]))
    held_out_mean = float(np.mean([r["success_rate"] for r in held_out_eval.values()]))
    metrics = {
        "epoch_losses": epoch_losses,
        "epoch_seconds": epoch_seconds,
        "mean_epoch_seconds": float(np.mean(epoch_seconds)),
        "max_cuda_memory_mb": float(
            torch.cuda.max_memory_allocated(DEVICE) / (1024**2)
        ),
        "source_mean_success_rate": source_mean,
        "held_out_mean_success_rate": held_out_mean,
        "source_eval": source_eval,
        "held_out_eval": held_out_eval,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    save_policy_checkpoint(
        run_dir / "policy.pt",
        policy,
        shape_meta,
        run_config,
        metrics=metrics,
        epoch=args.epochs,
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved E03.2 run to {run_dir}")


if __name__ == "__main__":
    main()
