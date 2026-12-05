"""E01.1d: gradients and exactly one optimizer update; no training loop."""

import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from adapthyr.models.mlp import build_mlp

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/synthetic/e01_1_single_task_mlp/run.py"
COMPONENT = runpy.run_path(str(SCRIPT))


class TestSingleUpdate(unittest.TestCase):
    def test_mse_gradient_against_hand_calculation(self) -> None:
        # d(mean((p-y)^2))/dp = 2*(p-y)/N, for N scalar outputs.
        predictions = torch.tensor([[1.0], [3.0]], requires_grad=True)
        targets = torch.tensor([[0.0], [1.0]])
        loss = COMPONENT["mean_squared_error"](predictions, targets)
        loss.backward()
        torch.testing.assert_close(predictions.grad, torch.tensor([[1.0], [2.0]]))
        self.assertEqual(predictions.detach().tolist(), [[1.0], [3.0]])

    def test_main_performs_exactly_one_update(self) -> None:
        model = build_mlp(32, 42).to(COMPONENT["DEVICE"])
        before = [p.detach().clone() for p in model.parameters()]
        main = COMPONENT["main"]
        original_step = torch.optim.Adam.step
        with tempfile.TemporaryDirectory() as output_dir:
            with patch.dict(
                main.__globals__,
                {"build_mlp": lambda *args: model, "TRAINING_STEPS": 1, "RUNS_ROOT": Path(output_dir)},
            ), patch("builtins.print"):
                with patch.object(torch.optim.Adam, "step", autospec=True, side_effect=original_step) as step:
                    main()
                    self.assertEqual(step.call_count, 1)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, model.parameters())))
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertEqual(parameter.grad.shape, parameter.shape)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
            self.assertTrue(torch.isfinite(parameter).all().item())
        # One update is not required to reduce loss for every initialization.

    def test_invalid_gradients_are_rejected(self) -> None:
        main = COMPONENT["main"]
        for missing in (True, False):
            model = build_mlp(32, 42).to(COMPONENT["DEVICE"])
            if missing:
                # Frozen parameter remains visible but receives no gradient.
                model[0].weight.requires_grad_(False)
                message = "0.weight: gradient missing"
            else:
                model[0].weight.register_hook(lambda grad: torch.full_like(grad, float("nan")))
                message = "0.weight: gradient contains"
            with tempfile.TemporaryDirectory() as output_dir:
                with self.subTest(missing=missing), patch.dict(
                    main.__globals__,
                    {"build_mlp": lambda *args: model, "TRAINING_STEPS": 1, "RUNS_ROOT": Path(output_dir)},
                ):
                    with patch("builtins.print"), self.assertRaisesRegex(AssertionError, message):
                        main()

    def test_no_update_is_rejected(self) -> None:
        main = COMPONENT["main"]
        with tempfile.TemporaryDirectory() as output_dir:
            with patch.dict(
                main.__globals__,
                {"TRAINING_STEPS": 1, "RUNS_ROOT": Path(output_dir)},
            ), patch.object(torch.optim.Adam, "step"), patch("builtins.print"):
                with self.assertRaisesRegex(AssertionError, "No parameter changed"):
                    main()


if __name__ == "__main__":
    unittest.main()
