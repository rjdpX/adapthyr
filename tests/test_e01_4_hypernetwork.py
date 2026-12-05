"""E01.4: generated vector dimensions and gradient-flow smoke tests."""

import unittest

import torch
from torch.nn import functional as F

from adapthyr.models.hypernetwork import build_hypernetwork


class TestHypernetworkSmoke(unittest.TestCase):
    def test_output_shape_and_seeded_initialization(self) -> None:
        first = build_hypernetwork(16, 33, 42)
        second = build_hypernetwork(16, 33, 42)
        different = build_hypernetwork(16, 33, 43)
        descriptor = torch.tensor([[2.0]])
        output = first(descriptor)
        self.assertEqual(output.shape, (1, 33))
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters())))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(first.parameters(), different.parameters())))

    def test_downstream_loss_reaches_generator_and_updates_it(self) -> None:
        generator = build_hypernetwork(16, 33, 42)
        descriptor = torch.tensor([[2.0]])
        features = torch.tensor([[1.0] * 32, [-0.5] * 32])
        target = torch.tensor([[0.5], [-0.2]])
        before = [p.detach().clone() for p in generator.parameters()]
        parameters = generator(descriptor)[0]
        prediction = F.linear(features, parameters[:32].reshape(1, 32), parameters[32:].reshape(1))
        F.mse_loss(prediction, target).backward()
        for parameter in generator.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
        torch.optim.SGD(generator.parameters(), lr=0.01).step()
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, generator.parameters())))

    def test_invalid_dimensions_are_rejected(self) -> None:
        for hidden_width, output_size in ((0, 33), (16, 0)):
            with self.subTest(hidden_width=hidden_width, output_size=output_size):
                with self.assertRaises(AssertionError):
                    build_hypernetwork(hidden_width, output_size, 42)


if __name__ == "__main__":
    unittest.main()
