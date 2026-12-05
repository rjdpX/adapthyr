"""E01.2: residual-head equivalence, capacity and isolated gradient flow."""

import unittest

import torch

from adapthyr.models.mlp import build_mlp
from adapthyr.models.residual_head import adapted_prediction, build_residual_head


class TestResidualHead(unittest.TestCase):
    def test_zero_adapter_and_frozen_backbone(self) -> None:
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                backbone = build_mlp(32, 42).to(device).eval()
                backbone.requires_grad_(False)
                before = [p.detach().clone() for p in backbone.parameters()]
                adapter = build_residual_head(32).to(device)
                inputs = torch.tensor([[-1.0], [0.0], [1.0]], device=device)
                self.assertEqual(sum(p.numel() for p in adapter.parameters()), 33)
                torch.testing.assert_close(adapted_prediction(backbone, adapter, inputs), backbone(inputs), rtol=0, atol=0)
                optimizer = torch.optim.Adam(adapter.parameters(), lr=0.001)
                optimizer.zero_grad(set_to_none=True)
                prediction = adapted_prediction(backbone, adapter, inputs)
                self.assertEqual(prediction.shape, (3, 1))
                loss = ((prediction - 2 * backbone(inputs)) ** 2).mean()
                loss.backward()
                for parameter in adapter.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item())
                optimizer.step()
                self.assertTrue(any(torch.count_nonzero(p).item() for p in adapter.parameters()))
                self.assertTrue(all(p.grad is None for p in backbone.parameters()))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, backbone.parameters())))

    def test_adapter_gradients_against_linear_formula(self) -> None:
        backbone = build_mlp(2, 42).double().requires_grad_(False)
        adapter = build_residual_head(2).double()
        inputs = torch.tensor([[0.2], [0.7]], dtype=torch.float64)
        targets = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
        predictions = adapted_prediction(backbone, adapter, inputs)
        ((predictions - targets) ** 2).mean().backward()
        features = backbone[:-1](inputs)
        output_gradient = 2 * (backbone(inputs) - targets) / len(inputs)
        torch.testing.assert_close(adapter.weight.grad, output_gradient.T @ features)
        torch.testing.assert_close(adapter.bias.grad, output_gradient.sum(dim=0))

    def test_head_can_scale_the_backbone(self) -> None:
        backbone = build_mlp(32, 42).requires_grad_(False)
        adapter = build_residual_head(32)
        with torch.no_grad():
            adapter.weight.copy_(backbone[-1].weight)
            adapter.bias.copy_(backbone[-1].bias)
        inputs = torch.tensor([[-2.0], [0.0], [2.0]])
        torch.testing.assert_close(adapted_prediction(backbone, adapter, inputs), 2 * backbone(inputs))

    def test_invalid_width_is_rejected(self) -> None:
        with self.assertRaisesRegex(AssertionError, "got 0"):
            build_residual_head(0)


if __name__ == "__main__":
    unittest.main()
