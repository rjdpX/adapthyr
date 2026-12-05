"""Focused E01.1a data checks; run with Python's unittest discovery."""

import math
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "experiments/synthetic/e01_1_single_task_mlp/run.py"
)
COMPONENT = runpy.run_path(str(SCRIPT))


class TestTaskAData(unittest.TestCase):
    """Validate data, not a learned model."""

    def test_data_contract(self) -> None:
        data = COMPONENT["generate_data"]()
        COMPONENT["validate_data"](*data)
        for tensor in data:
            self.assertFalse(tensor.requires_grad)
        for targets in (data[1], data[3]):
            self.assertTrue((targets.abs() <= 1.0).all().item())

    def test_exact_repeatability(self) -> None:
        first = COMPONENT["generate_data"]()
        second = COMPONENT["generate_data"]()
        for original, repeated in zip(first, second):
            self.assertTrue(torch.equal(original, repeated))

    def test_grid_is_ordered_and_evenly_spaced(self) -> None:
        _, _, test_x, _ = COMPONENT["generate_data"]()
        spacings = torch.diff(test_x[:, 0])
        self.assertTrue((spacings > 0).all().item())
        torch.testing.assert_close(
            spacings, spacings.mean().expand_as(spacings), atol=1e-6, rtol=0
        )

    def test_cpu_and_cuda_return_same_dataset(self) -> None:
        generate = COMPONENT["generate_data"]
        with patch.dict(generate.__globals__, DEVICE=torch.device("cpu")):
            cpu_data = generate()
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable; cross-device equality not tested")
        with patch.dict(generate.__globals__, DEVICE=torch.device("cuda:0")):
            cuda_data = generate()
        for cpu_tensor, cuda_tensor in zip(cpu_data, cuda_data):
            self.assertTrue(torch.equal(cpu_tensor, cuda_tensor.cpu()))

    def test_targets_against_scalar_math(self) -> None:
        train_x, train_y, test_x, test_y = COMPONENT["generate_data"]()
        for inputs, targets in ((train_x, train_y), (test_x, test_y)):
            for x, y in zip(
                inputs.cpu().flatten().tolist(), targets.cpu().flatten().tolist()
            ):
                self.assertAlmostEqual(y, math.sin(x), delta=1e-6)

    def test_invalid_shapes_are_rejected(self) -> None:
        for index in range(4):
            with self.subTest(tensor=index):
                data = list(COMPONENT["generate_data"]())
                data[index] = data[index].flatten()
                with self.assertRaisesRegex(AssertionError, "shapes"):
                    COMPONENT["validate_data"](*data)

    def test_nonfinite_values_are_rejected(self) -> None:
        for index, name in enumerate(("train_x", "train_y", "test_x", "test_y")):
            for value in (float("nan"), float("inf")):
                with self.subTest(tensor=name, value=value):
                    data = COMPONENT["generate_data"]()
                    data[index][0] = value
                    with self.assertRaisesRegex(AssertionError, name + " contains"):
                        COMPONENT["validate_data"](*data)

    def test_invalid_input_ranges_are_rejected(self) -> None:
        for index, value, message in (
            (0, -math.pi - 1, "train_x range"),
            (0, math.pi + 1, "train_x range"),
            (2, -math.pi, "test_x range"),
            (2, math.pi, "test_x range"),
        ):
            with self.subTest(tensor=index, value=value):
                data = COMPONENT["generate_data"]()
                data[index][0] = value
                with self.assertRaisesRegex(AssertionError, message):
                    COMPONENT["validate_data"](*data)

    def test_overlap_is_rejected(self) -> None:
        train_x, train_y, test_x, test_y = COMPONENT["generate_data"]()
        train_x[0] = test_x[0]
        train_y[0] = test_y[0]
        with self.assertRaisesRegex(AssertionError, "overlap"):
            COMPONENT["validate_data"](train_x, train_y, test_x, test_y)


if __name__ == "__main__":
    unittest.main()
