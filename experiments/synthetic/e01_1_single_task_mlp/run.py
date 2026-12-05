"""E01.1: generate sine data, inspect, train and evaluate a small MLP.

Task: y = sin(x), x in [-pi, pi] radians.
Training inputs: (N_TRAIN, 1), sampled uniformly at random.
Test inputs: (N_TEST, 1), evenly spaced interior grid (endpoints excluded).
All MLP weights/biases are trainable. Full-batch Adam training is on CUDA.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

from adapthyr.models.mlp import build_mlp

# --- Experiment configuration -------------------------------------------------
N_TRAIN = 128  # Number of random training examples.
N_TEST = 256  # Number of dense test-grid points.
SEED = 42
MODEL_SEED = 42  # Independent model initialization seed.
HIDDEN_WIDTH = 32  # Neurons in each of the two hidden layers.
LEARNING_RATE = 0.001  # Adam step-size setting; roadmap default.
TRAINING_STEPS = 1000  # Full-batch optimizer updates.
LOG_INTERVAL = 10  # TensorBoard flush interval in optimizer updates.
TEST_MSE_TARGET = 0.01  # Provisional criterion; report, never tune against it.
X_MIN, X_MAX = -math.pi, math.pi  # Input bounds, in radians.
DTYPE = torch.float32
TOL = 1e-6  # Minimum allowed train/test input gap, in radians.
SHOW_PLOT = False  # Open an interactive window only when requested.
OUTPUT_PATH = (
    Path(__file__).resolve().parents[3] / "outputs" / "e01_1a_task_a_data_refined.png"
)
RUNS_ROOT = Path(__file__).resolve().parents[3] / "outputs" / "e01_1e"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def generate_data() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return (train_x, train_y, test_x, test_y), all DTYPE on DEVICE.

    Generate inputs AND targets on CPU before transfer so device selection does
    not change this dataset. Exact equality across software versions is not
    guaranteed. The original CUDA-generated dataset is intentionally changed.
    """
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    train_x = X_MIN + (X_MAX - X_MIN) * torch.rand(
        (N_TRAIN, 1), generator=generator, device="cpu", dtype=DTYPE
    )
    test_x = torch.linspace(X_MIN, X_MAX, N_TEST + 2, device="cpu", dtype=DTYPE)[
        1:-1
    ].reshape(N_TEST, 1)
    train_y, test_y = torch.sin(train_x), torch.sin(test_x)
    return tuple(t.to(DEVICE) for t in (train_x, train_y, test_x, test_y))


def validate_data(
    train_x: Tensor, train_y: Tensor, test_x: Tensor, test_y: Tensor
) -> None:
    """Reject invalid shapes, nonfinite values, out-of-range inputs and overlap."""
    assert (
        train_x.shape == train_y.shape == (N_TRAIN, 1)
    ), f"train shapes: {train_x.shape}, {train_y.shape}; expected {(N_TRAIN, 1)}"
    assert (
        test_x.shape == test_y.shape == (N_TEST, 1)
    ), f"test shapes: {test_x.shape}, {test_y.shape}; expected {(N_TEST, 1)}"
    for name, tensor in zip(
        ("train_x", "train_y", "test_x", "test_y"), (train_x, train_y, test_x, test_y)
    ):
        assert torch.isfinite(tensor).all().item(), f"{name} contains NaN or infinity"
    assert (train_x >= X_MIN).all() and (
        train_x <= X_MAX
    ).all(), f"train_x range [{train_x.min().item()}, {train_x.max().item()}] outside [{X_MIN}, {X_MAX}]"
    assert (test_x > X_MIN).all() and (
        test_x < X_MAX
    ).all(), f"test_x range [{test_x.min().item()}, {test_x.max().item()}] not strictly interior"
    # Interior grid points can still collide with random samples. Direct
    # subtraction avoids the cancellation risk of a squared-distance shortcut.
    min_gap = (train_x - test_x.T).abs().min().item()
    assert (
        min_gap > TOL
    ), f"train/test overlap: min gap {min_gap:.2e} <= {TOL:.2e} radians"


def mean_squared_error(predictions: Tensor, targets: Tensor) -> Tensor:
    """Return the mean of elementwise squared errors as a scalar tensor."""
    assert (
        predictions.shape == targets.shape
    ), f"prediction shape {predictions.shape} != target shape {targets.shape}"
    return torch.mean((predictions - targets) ** 2)


def main() -> None:
    assert TRAINING_STEPS > 0, f"TRAINING_STEPS must be positive, got {TRAINING_STEPS}"
    assert LOG_INTERVAL > 0, f"LOG_INTERVAL must be positive, got {LOG_INTERVAL}"
    assert DEVICE.type == "cuda", "E01.1e requires CUDA; refusing to fall back to CPU"
    train_x, train_y, test_x, test_y = generate_data()
    validate_data(train_x, train_y, test_x, test_y)

    print(f"Device: {DEVICE} | seed: {SEED} | dtype: {DTYPE}")
    print(f"Domain: [{X_MIN}, {X_MAX}] radians | minimum gap: {TOL}")
    print(f"Train: X={tuple(train_x.shape)}, Y={tuple(train_y.shape)}")
    print(f"Test: X={tuple(test_x.shape)}, Y={tuple(test_y.shape)}")
    print("First five training (x, y) pairs:")
    print(torch.cat((train_x[:5], train_y[:5]), dim=1).cpu())
    print("All E01.1a data checks passed.")

    model = build_mlp(HIDDEN_WIDTH, MODEL_SEED).to(DEVICE)
    print(f"\nUntrained model | seed: {MODEL_SEED} | hidden width: {HIDDEN_WIDTH}")
    print(model)
    for name, parameter in model.named_parameters():
        print(
            f"{name}: shape={tuple(parameter.shape)}, trainable={parameter.requires_grad}"
        )
    print(
        f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
    )
    # Inspection only: no gradient graph, loss, or parameter update is needed.
    with torch.no_grad():
        predictions = model(train_x)
    assert (
        predictions.shape == train_x.shape
    ), f"prediction shape {predictions.shape}; expected {train_x.shape}"
    assert (
        torch.isfinite(predictions).all().item()
    ), "predictions contain NaN or infinity"
    print(f"Forward pass: {tuple(train_x.shape)} -> {tuple(predictions.shape)}")
    print("First five untrained predictions:")
    print(predictions[:5].cpu())

    training_mse = mean_squared_error(predictions, train_y)
    print(f"Untrained training MSE: {training_mse.item():.6f}")

    # Check the formula on a hand-computable example: ((1-0)^2 + (1-1)^2)/2.
    example_predictions = torch.tensor([0.0, 1.0], device=DEVICE)
    example_targets = torch.tensor([1.0, 1.0], device=DEVICE)
    example_mse = mean_squared_error(example_predictions, example_targets)
    assert torch.isclose(
        example_mse, torch.tensor(0.5, device=DEVICE)
    ), f"hand-check MSE {example_mse.item()} != 0.5"
    print(f"Hand-check MSE ([0, 1] vs [1, 1]): {example_mse.item():.1f}")

    run_id = datetime.now(timezone.utc).strftime("task_a_seed42_%Y%m%dT%H%M%SZ")
    run_directory = RUNS_ROOT / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    config = {
        "task": "A: y=sin(x)",
        "data_seed": SEED,
        "model_seed": MODEL_SEED,
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "hidden_width": HIDDEN_WIDTH,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "training_steps": TRAINING_STEPS,
        "log_interval": LOG_INTERVAL,
        "test_mse_target": TEST_MSE_TARGET,
        "dtype": str(DTYPE),
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(DEVICE),
        "cuda_runtime": torch.version.cuda,
        "torch_version": str(torch.__version__),
    }
    (run_directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    writer = SummaryWriter(log_dir=str(run_directory))
    writer.add_text("run/config", json.dumps(config, indent=2), global_step=0)

    # --- E01.1d: inspect exactly one update ------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    writer.add_scalar("loss/train_mse", training_mse.item(), global_step=0)
    before_update = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer.zero_grad(set_to_none=True)  # backward accumulates; start clean.
    predictions = model(train_x)  # Unlike the inspection pass, record the graph.
    loss = mean_squared_error(predictions, train_y)
    loss.backward()  # Compute d(loss)/d(parameter); does not change parameters.

    print(f"\nOne Adam update | learning rate: {LEARNING_RATE}")
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        assert gradient is not None, f"{name}: gradient missing"
        assert (
            gradient.shape == parameter.shape
        ), f"{name}: gradient shape {gradient.shape} != parameter shape {parameter.shape}"
        assert (
            torch.isfinite(gradient).all().item()
        ), f"{name}: gradient contains NaN or infinity"
        print(
            f"{name}: gradient shape={tuple(gradient.shape)}, norm={gradient.norm().item():.6f}"
        )

    optimizer.step()  # Change weights/biases once using the computed gradients.
    changed = False
    for name, parameter in model.named_parameters():
        max_change = (parameter.detach() - before_update[name]).abs().max().item()
        changed = changed or max_change > 0
        print(f"{name}: max absolute parameter change={max_change:.6f}")
    assert changed, "No parameter changed after the optimizer update"
    with torch.no_grad():
        loss_after = mean_squared_error(model(train_x), train_y)
    print(f"Training MSE before/after: {loss.item():.6f} -> {loss_after.item():.6f}")
    writer.add_scalar("loss/train_mse", loss_after.item(), global_step=1)
    loss_steps = [0, 1]
    loss_values = [training_mse.item(), loss_after.item()]

    # --- E01.1e: continue to the approved total of 1,000 updates ---------------
    model.train()
    for update in range(2, TRAINING_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = mean_squared_error(model(train_x), train_y)
        step_loss.backward()
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, f"{name}: gradient missing"
            assert (
                torch.isfinite(parameter.grad).all().item()
            ), f"{name}: gradient contains NaN or infinity"
        optimizer.step()

        if update % LOG_INTERVAL == 0 or update == TRAINING_STEPS:
            with torch.no_grad():
                logged_train_mse = mean_squared_error(model(train_x), train_y).item()
            writer.add_scalar("loss/train_mse", logged_train_mse, global_step=update)
            writer.flush()  # Make recent values visible while the job is running.
            loss_steps.append(update)
            loss_values.append(logged_train_mse)
            print(
                f"Update {update:4d}/{TRAINING_STEPS}: train MSE={logged_train_mse:.6f}"
            )

    # Held-out inputs are used only once for final evaluation, not optimization.
    model.eval()
    with torch.no_grad():
        test_predictions = model(test_x)
        final_test_mse = mean_squared_error(test_predictions, test_y).item()
        final_train_mse = mean_squared_error(model(train_x), train_y).item()
    assert (
        test_predictions.shape == test_y.shape
    ), f"test prediction shape {test_predictions.shape} != target shape {test_y.shape}"
    assert (
        torch.isfinite(test_predictions).all().item()
    ), "test predictions contain NaN or infinity"
    assert math.isfinite(
        final_test_mse
    ), f"final test MSE is not finite: {final_test_mse}"
    writer.add_scalar("loss/test_mse_final", final_test_mse, global_step=TRAINING_STEPS)
    writer.flush()
    writer.close()
    criterion_met = final_test_mse < TEST_MSE_TARGET
    print(f"Final train MSE: {final_train_mse:.6f}")
    print(f"Final held-out test MSE: {final_test_mse:.6f}")
    print(
        f"Provisional target (< {TEST_MSE_TARGET}): "
        f"{'MET' if criterion_met else 'NOT MET'} (no test-based tuning performed)"
    )

    checkpoint = {
        "model_state_dict": {
            name: parameter.detach().cpu()
            for name, parameter in model.state_dict().items()
        },
        "config": config,
        "final_train_mse": final_train_mse,
        "final_test_mse": final_test_mse,
    }
    torch.save(checkpoint, run_directory / "model.pt")

    train_x, train_y, test_x, test_y, test_predictions = (
        t.cpu().flatten() for t in (train_x, train_y, test_x, test_y, test_predictions)
    )
    figure, (fit_axis, loss_axis) = plt.subplots(1, 2, figsize=(12, 4.5))
    fit_axis.plot(test_x, test_y, label="Ground truth")
    fit_axis.plot(test_x, test_predictions, label="MLP prediction")
    fit_axis.scatter(train_x, train_y, s=18, label="Training samples", zorder=2)
    fit_axis.set(xlabel="x (radians)", ylabel="y", title="Task A fit")
    fit_axis.grid(True, alpha=0.3)
    fit_axis.legend()
    loss_axis.plot(loss_steps, loss_values)
    loss_axis.set(
        xlabel="Optimizer updates", ylabel="Training MSE", title="Training loss"
    )
    loss_axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(run_directory / "training_results.png", dpi=150)
    if SHOW_PLOT:
        plt.show()
    plt.close(figure)
    print(f"Saved run artifacts: {run_directory}")


if __name__ == "__main__":
    main()
