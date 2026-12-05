"""Short three-method integration and independent gradient/reload checks."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from adapthyr.models.hypernetwork import build_hypernetwork
from adapthyr.models.mlp import build_mlp
from adapthyr.models.residual_head import build_residual_head
from experiments.synthetic.e01_6b_three_method_pilot import run


class TestPilot(unittest.TestCase):
    def test_latent_gradient_against_finite_difference(self) -> None:
        generator = build_hypernetwork(16, 33, 42).double().requires_grad_(False)
        features = torch.ones((2, 32), dtype=torch.float64)
        base = torch.zeros((2, 1), dtype=torch.float64)
        z = torch.tensor([[2.0]], dtype=torch.float64, requires_grad=True)
        prediction = run.predict(features, base, generator, z).sum()
        prediction.backward()
        epsilon = 1e-5
        with torch.no_grad():
            numerical = (
                run.predict(features, base, generator, z + epsilon).sum()
                - run.predict(features, base, generator, z - epsilon).sum()
            ) / (2 * epsilon)
        self.assertAlmostEqual(z.grad.item(), numerical.item(), places=8)
        self.assertTrue(all(p.grad is None for p in generator.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(), "Pilot explicitly requires CUDA")
    def test_short_paired_run_and_safe_reload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(run, "RUNS_ROOT", Path(directory)), patch.object(
                run, "UPDATES", 5
            ), contextlib.redirect_stdout(io.StringIO()):
                run.main()
            output = next(Path(directory).iterdir())
            saved = torch.load(
                output / "pilot.pt", map_location="cpu", weights_only=True
            )
            source = torch.load(run.DATA_PATH, map_location="cpu", weights_only=True)
            for key in ("adaptation_x", "adaptation_y", "test_x", "test_y"):
                self.assertTrue(torch.equal(saved[key], source[key]))
            checkpoint = torch.load(
                run.BACKBONE_PATH, map_location="cpu", weights_only=True
            )
            backbone = build_mlp(32, 42).requires_grad_(False)
            backbone.load_state_dict(checkpoint["model_state_dict"])
            features = backbone[:-1](saved["test_x"])
            base = backbone[-1](features)
            events = EventAccumulator(str(output)).Reload()
            for method in run.METHODS:
                state = saved["states"][method]
                model = (
                    build_residual_head(32)
                    if state["latent"] is None
                    else build_hypernetwork(16, 33, 42)
                )
                model.load_state_dict(state["model"])
                with torch.no_grad():
                    prediction = run.predict(features, base, model, state["latent"])
                torch.testing.assert_close(
                    prediction, saved["predictions"][method], atol=1e-6, rtol=1e-5
                )
                expected_count = 33 if state["latent"] is None else 1
                self.assertEqual(
                    saved["metrics"][method]["adaptation_parameters"], expected_count
                )
                self.assertEqual(events.Scalars(f"{method}/test_mse_final")[0].step, 5)
            self.assertTrue((output / "pilot.png").exists())

    @unittest.skipUnless(
        torch.cuda.is_available(), "Validation occurs after CUDA check"
    )
    def test_bad_data_is_rejected(self) -> None:
        original_load = torch.load
        for malformed in ("shape", "overlap"):

            def altered_load(path, *args, **kwargs):
                data = original_load(path, *args, **kwargs)
                if path == run.DATA_PATH:
                    if malformed == "shape":
                        data["adaptation_x"] = data["adaptation_x"].flatten()
                    else:
                        data["adaptation_x"][0] = data["test_x"][0]
                return data

            with self.subTest(case=malformed), patch.object(
                torch, "load", side_effect=altered_load
            ):
                with self.assertRaisesRegex(
                    AssertionError,
                    "Adaptation shapes" if malformed == "shape" else "overlap",
                ):
                    run.main()

    def test_cuda_and_budget_guards(self) -> None:
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(AssertionError, "requires CUDA"):
                run.main()
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            run, "UPDATES", 0
        ):
            with self.assertRaisesRegex(AssertionError, "Invalid update"):
                run.main()


if __name__ == "__main__":
    unittest.main()
