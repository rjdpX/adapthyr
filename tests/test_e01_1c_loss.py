"""E01.1c checks for the mean squared error calculation."""

import runpy
import unittest
from pathlib import Path

import torch

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "experiments/synthetic/e01_1_single_task_mlp/run.py"
)
MEAN_SQUARED_ERROR = runpy.run_path(str(SCRIPT))["mean_squared_error"]


class TestMeanSquaredError(unittest.TestCase):
    def test_hand_computable_example(self) -> None:
        predictions = torch.tensor([0.0, 1.0])
        targets = torch.tensor([1.0, 1.0])
        loss = MEAN_SQUARED_ERROR(predictions, targets)
        self.assertEqual(loss.ndim, 0)
        self.assertAlmostEqual(loss.item(), 0.5)

    def test_perfect_predictions_have_zero_loss(self) -> None:
        values = torch.tensor([[0.25], [-0.5], [1.0]])
        loss = MEAN_SQUARED_ERROR(values, values)
        self.assertEqual(loss.item(), 0.0)

    def test_known_batch_average(self) -> None:
        predictions = torch.tensor([[1.0], [3.0]])
        targets = torch.tensor([[0.0], [1.0]])
        # Squared errors are 1 and 4; their mean is 2.5.
        self.assertAlmostEqual(MEAN_SQUARED_ERROR(predictions, targets).item(), 2.5)

    def test_mismatched_shapes_are_rejected(self) -> None:
        predictions = torch.zeros(3, 1)
        targets = torch.zeros(3)
        with self.assertRaisesRegex(AssertionError, "!= target shape"):
            MEAN_SQUARED_ERROR(predictions, targets)


if __name__ == "__main__":
    unittest.main()
