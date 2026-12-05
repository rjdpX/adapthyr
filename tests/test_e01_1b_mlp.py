"""E01.1b checks: architecture, initialization and forward pass; no training."""

import math
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from adapthyr.models.mlp import build_mlp

HIDDEN_WIDTH = 32
SEED = 42


class TestMLP(unittest.TestCase):
    def test_parameter_shapes_and_count(self) -> None:
        model = build_mlp(HIDDEN_WIDTH, SEED)
        self.assertEqual(
            [tuple(p.shape) for p in model.parameters()],
            [(32, 1), (32,), (32, 32), (32,), (1, 32), (1,)],
        )
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1153)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_seed_and_global_rng_isolation(self) -> None:
        state_before = torch.get_rng_state().clone()
        first = build_mlp(HIDDEN_WIDTH, SEED)
        self.assertTrue(torch.equal(state_before, torch.get_rng_state()))
        repeated = build_mlp(HIDDEN_WIDTH, SEED)
        different = build_mlp(HIDDEN_WIDTH, SEED + 1)
        self.assertTrue(
            all(
                torch.equal(a, b)
                for a, b in zip(first.parameters(), repeated.parameters())
            )
        )
        self.assertTrue(
            any(
                not torch.equal(a, b)
                for a, b in zip(first.parameters(), different.parameters())
            )
        )

    def test_forward_on_cpu_and_cuda_without_updates(self) -> None:
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for device in devices:
            for batch_size in (1, 128, 256):
                with self.subTest(device=device, batch_size=batch_size):
                    model = build_mlp(HIDDEN_WIDTH, SEED).to(device)
                    before = [p.detach().clone() for p in model.parameters()]
                    inputs = torch.linspace(
                        -math.pi, math.pi, batch_size, device=device
                    ).reshape(-1, 1)
                    with torch.no_grad():
                        outputs = model(inputs)
                    self.assertEqual(outputs.shape, (batch_size, 1))
                    self.assertTrue(torch.isfinite(outputs).all().item())
                    self.assertFalse(outputs.requires_grad)
                    self.assertTrue(all(p.grad is None for p in model.parameters()))
                    self.assertTrue(
                        all(
                            torch.equal(a, b)
                            for a, b in zip(before, model.parameters())
                        )
                    )

    def test_forward_against_scalar_calculation(self) -> None:
        # Independently calculate a tiny network with scalar arithmetic.
        model = build_mlp(hidden_width=1, seed=SEED).double()
        with torch.no_grad():
            for layer in (model[0], model[2], model[4]):
                layer.weight.fill_(0.5)
                layer.bias.fill_(0.1)
            actual = model(torch.tensor([[0.4]], dtype=torch.float64)).item()
        expected = 0.5 * math.tanh(0.5 * math.tanh(0.5 * 0.4 + 0.1) + 0.1) + 0.1
        self.assertAlmostEqual(actual, expected, places=14)

    def test_invalid_width_is_rejected(self) -> None:
        for width in (0, -1):
            with self.subTest(width=width), self.assertRaisesRegex(
                AssertionError, str(width)
            ):
                build_mlp(width, SEED)

    def test_experiment_rejects_invalid_predictions(self) -> None:
        script = (
            Path(__file__).resolve().parents[1]
            / "experiments/synthetic/e01_1_single_task_mlp/run.py"
        )
        main = runpy.run_path(str(script))["main"]
        wrong_shape = nn.Linear(1, 2)
        nonfinite = nn.Linear(1, 1)
        with torch.no_grad():
            nonfinite.bias.fill_(float("nan"))
        for model, message in (
            (wrong_shape, "prediction shape"),
            (nonfinite, "predictions contain"),
        ):
            with self.subTest(message=message):
                with patch.dict(main.__globals__, build_mlp=lambda *args: model), patch(
                    "builtins.print"
                ):
                    with self.assertRaisesRegex(AssertionError, message):
                        main()


if __name__ == "__main__":
    unittest.main()
