"""Focused unit and short GPU/rollout checks for E03.2 shared BCTransformerPolicy."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import robomimic.utils.obs_utils as ObsUtils
import torch
from libero.libero import benchmark

from experiments.libero.e03_2_shared_policy import run

ROOT = Path(__file__).resolve().parents[1]


class TestSharedPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / ".libero"))
        cls.cfg = run.build_policy_config("cpu", lang_dim=768)
        ObsUtils.initialize_obs_utils_with_obs_specs(
            {"obs": dict(cls.cfg.data.obs.modality)}
        )
        cls.shape_meta = {
            "ac_dim": 7,
            "all_shapes": {
                "agentview_rgb": [3, 128, 128],
                "eye_in_hand_rgb": [3, 128, 128],
                "gripper_states": [2],
                "joint_states": [7],
            },
            "all_obs_keys": [
                "agentview_rgb",
                "eye_in_hand_rgb",
                "gripper_states",
                "joint_states",
            ],
            "use_images": True,
        }

    def test_task_split_validation_rejects_overlap_and_bad_ids(self) -> None:
        run.validate_task_split((0, 2, 5, 8), (1, 3), 10)
        with self.assertRaises(AssertionError):
            run.validate_task_split((0, 1), (1, 3), 10)
        with self.assertRaises(AssertionError):
            run.validate_task_split((0, 10), (1, 3), 10)
        with self.assertRaises(AssertionError):
            run.validate_task_split((), (1, 3), 10)

    def test_cached_embeddings_match_libero_spatial_suite(self) -> None:
        suite = benchmark.get_benchmark_dict()[run.SUITE_NAME](task_order_index=0)
        embs = run.load_cached_task_embeddings(run.TASK_EMBS_PATH, suite)
        self.assertEqual(embs.shape, (10, 768))
        self.assertTrue(torch.isfinite(embs).all().item())

    def test_policy_forward_nll_and_gradients(self) -> None:
        policy = run.build_shared_policy(self.cfg, self.shape_meta, seed=42)
        total, trainable = run.count_parameters(policy)
        self.assertGreater(total, 0)
        self.assertEqual(total, trainable)

        batch = {
            "obs": {
                "agentview_rgb": torch.rand((2, 10, 3, 128, 128)),
                "eye_in_hand_rgb": torch.rand((2, 10, 3, 128, 128)),
                "gripper_states": torch.randn((2, 10, 2)),
                "joint_states": torch.randn((2, 10, 7)),
            },
            "actions": torch.rand((2, 10, 7)) * 2 - 1,
            "task_emb": torch.randn((2, 768)),
        }
        policy.train()
        loss = policy.compute_loss(batch)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()

        grads = [p.grad for p in policy.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in grads))

    @unittest.skipUnless(
        torch.cuda.is_available(), "E03.2 integration test requires CUDA"
    )
    def test_short_gpu_run_and_safe_checkpoint_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            argv = [
                "run.py",
                "--epochs",
                "1",
                "--max-batches",
                "2",
                "--n-eval",
                "1",
                "--eval-max-steps",
                "10",
                "--num-workers",
                "0",
                "--bf16",
                "--checkpoint-every",
                "1",
            ]
            with (
                patch.object(run, "OUTPUT_ROOT", Path(tmpdir)),
                patch.object(run, "SOURCE_TASKS", (0, 2)),
                patch.object(run, "HELD_OUT_TASKS", (1,)),
                patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                run.main()

            out_dir = next(Path(tmpdir).iterdir())
            cfg = json.loads((out_dir / "config.json").read_text())
            metrics = json.loads((out_dir / "metrics.json").read_text())
            ckpt = torch.load(
                out_dir / "policy.pt", map_location="cpu", weights_only=True
            )
            periodic_ckpt = torch.load(
                out_dir / "checkpoints/epoch_001.pt",
                map_location="cpu",
                weights_only=True,
            )

            self.assertEqual(len(metrics["epoch_losses"]), 1)
            self.assertEqual(set(metrics["source_eval"].keys()), {"0", "2"})
            self.assertEqual(set(metrics["held_out_eval"].keys()), {"1"})
            self.assertTrue(cfg["bf16"])
            self.assertEqual(cfg["checkpoint_every"], 1)
            self.assertEqual(cfg["trainable_parameters"], cfg["total_parameters"])
            self.assertIn("policy_state_dict", ckpt)
            self.assertEqual(periodic_ckpt["epoch"], 1)


if __name__ == "__main__":
    unittest.main()
