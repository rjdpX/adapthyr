"""E01.1e short integration check: GPU training, evaluation and TensorBoard."""

import contextlib
import io
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/synthetic/e01_1_single_task_mlp/run.py"
COMPONENT = runpy.run_path(str(SCRIPT))


class TestTrainingIntegration(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "E01.1e is explicitly CUDA-only")
    def test_short_gpu_run_writes_metrics_checkpoint_and_plot(self) -> None:
        main = COMPONENT["main"]
        with tempfile.TemporaryDirectory() as output_dir:
            with patch.dict(
                main.__globals__,
                {
                    "TRAINING_STEPS": 5,
                    "LOG_INTERVAL": 2,
                    "RUNS_ROOT": Path(output_dir),
                },
            ), contextlib.redirect_stdout(io.StringIO()):
                main()

            run_directories = list(Path(output_dir).iterdir())
            self.assertEqual(len(run_directories), 1)
            run_directory = run_directories[0]
            config = json.loads((run_directory / "config.json").read_text())
            self.assertEqual(config["training_steps"], 5)
            self.assertEqual(config["device"], "cuda:0")
            self.assertTrue((run_directory / "model.pt").is_file())
            self.assertTrue((run_directory / "training_results.png").is_file())

            checkpoint = torch.load(
                run_directory / "model.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(checkpoint["config"]["training_steps"], 5)
            self.assertTrue(torch.isfinite(torch.tensor(checkpoint["final_test_mse"])))

            events = EventAccumulator(str(run_directory)).Reload()
            self.assertIn("loss/train_mse", events.Tags()["scalars"])
            self.assertIn("loss/test_mse_final", events.Tags()["scalars"])
            logged_steps = [
                event.step for event in events.Scalars("loss/train_mse")
            ]
            self.assertEqual(logged_steps, [0, 1, 2, 4, 5])
            test_event = events.Scalars("loss/test_mse_final")[-1]
            self.assertEqual(test_event.step, 5)

    def test_cuda_requirement_fails_clearly(self) -> None:
        main = COMPONENT["main"]
        with patch.dict(main.__globals__, DEVICE=torch.device("cpu")):
            with self.assertRaisesRegex(AssertionError, "requires CUDA"):
                main()


if __name__ == "__main__":
    unittest.main()
