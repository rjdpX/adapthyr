"""E01.2: freeze Task A's MLP and fit one residual linear head to Task B.

Prediction: f_0(x) + w^T h(x) + b. No Tasks C/D/E or generator training.
Run from workspace root: PYTHONPATH=src python -m experiments.synthetic.e01_2_residual_adapter.run
"""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.tensorboard import SummaryWriter

from adapthyr.models.mlp import build_mlp
from adapthyr.models.residual_head import adapted_prediction, build_residual_head
from experiments.synthetic.e01_1_single_task_mlp.run import (
    generate_data,
    mean_squared_error,
    validate_data,
)

# --- Experiment configuration -------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
BACKBONE_PATH = ROOT / "outputs/e01_1e/task_a_seed42_20261129T172623Z/model.pt"
RUNS_ROOT = ROOT / "outputs/e01_2"
TASK_AMPLITUDE = 2.0  # Task B; targets are twice the Task A labels.
TRAINING_STEPS = 1000
LEARNING_RATE = 0.001
LOG_INTERVAL = 10  # Training-only logging; never select weights using test error.
DEVICE = torch.device("cuda:0")


def main() -> None:
    assert torch.cuda.is_available(), "E01.2 requires CUDA"
    checkpoint = torch.load(BACKBONE_PATH, map_location="cpu", weights_only=True)
    source_config = checkpoint["config"]
    backbone = build_mlp(source_config["hidden_width"], source_config["model_seed"])
    backbone.load_state_dict(checkpoint["model_state_dict"])
    backbone = backbone.to(DEVICE).eval()
    backbone.requires_grad_(False)
    original_backbone = {
        name: p.detach().clone() for name, p in backbone.named_parameters()
    }

    adapter = build_residual_head(source_config["hidden_width"]).to(DEVICE)
    train_x, train_y_a, test_x, test_y_a = generate_data()
    validate_data(train_x, train_y_a, test_x, test_y_a)
    train_y_b, test_y_b = TASK_AMPLITUDE * train_y_a, TASK_AMPLITUDE * test_y_a
    with torch.no_grad():
        original_a_predictions = backbone(test_x).clone()
        initial_predictions = adapted_prediction(backbone, adapter, test_x)
        assert torch.equal(
            initial_predictions, original_a_predictions
        ), "Zero adapter changed base predictions"
        initial_b_train_mse = mean_squared_error(backbone(train_x), train_y_b).item()

    run_directory = RUNS_ROOT / datetime.now(timezone.utc).strftime(
        "task_b_%Y%m%dT%H%M%S_%fZ"
    )
    run_directory.mkdir(parents=True, exist_ok=False)
    config = {
        "task": "B",
        "amplitude": TASK_AMPLITUDE,
        "backbone_path": str(BACKBONE_PATH.relative_to(ROOT)),
        "source_config": source_config,
        "training_steps": TRAINING_STEPS,
        "learning_rate": LEARNING_RATE,
        "log_interval": LOG_INTERVAL,
        "optimizer": "Adam",
        "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
        "frozen_parameters": sum(p.numel() for p in backbone.parameters()),
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(DEVICE),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
    }
    (run_directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2))
    print(f"Initial Task B training MSE: {initial_b_train_mse:.6f}")
    optimizer = torch.optim.Adam(adapter.parameters(), lr=LEARNING_RATE)
    loss_steps, loss_values = [0], [initial_b_train_mse]
    with SummaryWriter(str(run_directory)) as writer:
        writer.add_text("run/config", json.dumps(config, indent=2), 0)
        writer.add_scalar("loss/train_b_mse", initial_b_train_mse, 0)
        for update in range(1, TRAINING_STEPS + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = mean_squared_error(
                adapted_prediction(backbone, adapter, train_x), train_y_b
            )
            loss.backward()
            for name, parameter in adapter.named_parameters():
                assert parameter.grad is not None, f"adapter {name}: missing gradient"
                assert torch.isfinite(
                    parameter.grad
                ).all(), f"adapter {name}: nonfinite gradient"
            assert all(
                p.grad is None for p in backbone.parameters()
            ), "Backbone received gradients"
            optimizer.step()
            if update % LOG_INTERVAL == 0 or update == TRAINING_STEPS:
                with torch.no_grad():
                    current_loss = mean_squared_error(
                        adapted_prediction(backbone, adapter, train_x), train_y_b
                    ).item()
                writer.add_scalar("loss/train_b_mse", current_loss, update)
                writer.flush()
                loss_steps.append(update)
                loss_values.append(current_loss)

        # Final test errors are reporting only, not training/model selection.
        with torch.no_grad():
            predictions_b = adapted_prediction(backbone, adapter, test_x)
            results = {
                "initial_b_train_mse": initial_b_train_mse,
                "final_b_train_mse": loss_values[-1],
                "initial_b_test_mse": mean_squared_error(
                    original_a_predictions, test_y_b
                ).item(),
                "final_b_test_mse": mean_squared_error(predictions_b, test_y_b).item(),
                "original_a_test_mse": mean_squared_error(
                    backbone(test_x), test_y_a
                ).item(),
            }
        for name, parameter in backbone.named_parameters():
            assert torch.equal(
                parameter, original_backbone[name]
            ), f"Backbone changed: {name}"
        assert torch.equal(
            backbone(test_x), original_a_predictions
        ), "Original Task A predictions changed"
        assert any(
            torch.count_nonzero(p).item() for p in adapter.parameters()
        ), "Adapter did not update"
        writer.add_scalar(
            "loss/test_b_mse_final", results["final_b_test_mse"], TRAINING_STEPS
        )

    (run_directory / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    # Preserve the actual data rather than depending only on seeds/software versions.
    torch.save(
        {
            "adapter_state_dict": {
                name: p.detach().cpu() for name, p in adapter.state_dict().items()
            },
            "config": config,
            "metrics": results,
            "train_x": train_x.cpu(),
            "train_y": train_y_b.cpu(),
            "test_x": test_x.cpu(),
            "test_y": test_y_b.cpu(),
        },
        run_directory / "adapter.pt",
    )
    figure, (fit_axis, loss_axis) = plt.subplots(1, 2, figsize=(12, 4.5))
    fit_axis.plot(
        test_x.cpu().flatten(), test_y_b.cpu().flatten(), label="Task B truth"
    )
    fit_axis.plot(
        test_x.cpu().flatten(), predictions_b.cpu().flatten(), label="Adapted model"
    )
    fit_axis.plot(
        test_x.cpu().flatten(),
        original_a_predictions.cpu().flatten(),
        label="Frozen Task A",
    )
    fit_axis.set(xlabel="x (radians)", ylabel="y", title="Task B adaptation")
    fit_axis.legend()
    loss_axis.plot(loss_steps, loss_values)
    loss_axis.set(
        xlabel="Adapter updates", ylabel="Training MSE", title="Adapter-only training"
    )
    figure.tight_layout()
    figure.savefig(run_directory / "adapter_results.png", dpi=150)
    plt.close(figure)
    print(json.dumps(results, indent=2))
    print(f"Saved run: {run_directory}")


if __name__ == "__main__":
    main()
