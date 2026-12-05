"""E01.5 artifact checks for generated adapters on known A/B/C tasks."""

import unittest
from pathlib import Path

import torch

RUN_DIRECTORY = Path(__file__).resolve().parents[1] / "outputs/e01_5/known_abc_20261129T192632_273305Z"


class TestKnownTaskGenerator(unittest.TestCase):
    def test_task_outputs_dimensions_and_finite_metrics(self) -> None:
        checkpoint = torch.load(RUN_DIRECTORY / "generator.pt", map_location="cpu", weights_only=True)
        self.assertEqual(set(checkpoint["generated_adapters"]), {"A", "B", "C"})
        for task, parameters in checkpoint["generated_adapters"].items():
            with self.subTest(task=task):
                self.assertEqual(parameters.shape, (33,))
                self.assertTrue(torch.isfinite(parameters).all().item())
                self.assertTrue(torch.isfinite(torch.tensor(checkpoint["metrics"][task]["final_test_mse"])).item())
        self.assertTrue(checkpoint["config"]["descriptors_fixed_not_optimized"])
        self.assertEqual(checkpoint["train_x"].shape, (128, 1))
        self.assertEqual(checkpoint["test_x"].shape, (256, 1))

    def test_tensorboard_contains_each_task_train_and_final_test_loss(self) -> None:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        events = EventAccumulator(str(RUN_DIRECTORY)).Reload()
        tags = events.Tags()["scalars"]
        for task in ("A", "B", "C"):
            self.assertIn(f"{task}/train_mse", tags)
            self.assertIn(f"{task}/test_mse_final", tags)
            self.assertEqual(events.Scalars(f"{task}/test_mse_final")[-1].step, 1000)


if __name__ == "__main__":
    unittest.main()
