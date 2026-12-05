"""E01.3 checks for separate Task B/C adapters and a frozen backbone."""

import unittest
from pathlib import Path

import torch

from adapthyr.models.mlp import build_mlp
from adapthyr.models.residual_head import adapted_prediction, build_residual_head

RUN_DIRECTORY = Path(__file__).resolve().parents[1] / "outputs/e01_3/independent_20261129T182916_974392Z"


class TestIndependentAdapters(unittest.TestCase):
    def test_saved_adapters_and_metrics_reload(self) -> None:
        checkpoint = torch.load(RUN_DIRECTORY / "adapters.pt", map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        metrics = checkpoint["metrics"]
        self.assertEqual(set(checkpoint["adapters"]), {"B", "C"})
        self.assertEqual(config["adapter_parameters_per_task"], 33)
        self.assertNotEqual(
            checkpoint["adapters"]["B"]["weight"].tolist(),
            checkpoint["adapters"]["C"]["weight"].tolist(),
        )
        self.assertAlmostEqual(metrics["B"]["final_test_mse"], metrics["B_test_mse_after_C_training"], places=8)
        self.assertAlmostEqual(metrics["C"]["final_test_mse"], metrics["C_reload_test_mse"], places=8)
        self.assertLess(metrics["B"]["final_test_mse"], metrics["B"]["initial_test_mse"])
        self.assertLess(metrics["C"]["final_test_mse"], metrics["C"]["initial_test_mse"])

    def test_task_heads_independently_fit_their_amplitudes(self) -> None:
        checkpoint = torch.load(RUN_DIRECTORY / "adapters.pt", map_location="cpu", weights_only=True)
        source = torch.load(config_path := Path(__file__).resolve().parents[1] / checkpoint["config"]["backbone_path"], map_location="cpu", weights_only=True)
        model = build_mlp(source["config"]["hidden_width"], source["config"]["model_seed"])
        model.load_state_dict(source["model_state_dict"])
        model.eval().requires_grad_(False)
        test_x, task_a_y = checkpoint["test_x"], checkpoint["test_y_a"]
        for task_id, amplitude in (("B", 2.0), ("C", 3.0)):
            with self.subTest(task=task_id):
                adapter = build_residual_head(32)
                adapter.load_state_dict(checkpoint["adapters"][task_id])
                with torch.no_grad():
                    prediction = adapted_prediction(model, adapter, test_x)
                    mse = ((prediction - amplitude * task_a_y) ** 2).mean().item()
                self.assertAlmostEqual(mse, checkpoint["metrics"][task_id]["final_test_mse"], places=7)
                self.assertEqual(prediction.shape, task_a_y.shape)
                self.assertTrue(torch.isfinite(prediction).all().item())


if __name__ == "__main__":
    unittest.main()
