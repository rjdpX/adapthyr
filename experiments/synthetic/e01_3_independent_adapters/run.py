"""E01.3: independently fit Task B and C residual adapters to frozen Task A.

Prediction: f_0(x) + w^T h(x) + b. Each task gets a separate 33-parameter
head. Training and evaluation use CUDA; no adapter or generator is shared.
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
RUNS_ROOT = ROOT / "outputs/e01_3"
TASK_AMPLITUDES = {"B": 2.0, "C": 3.0}
TRAINING_STEPS = 1000
LEARNING_RATE = 0.001
LOG_INTERVAL = 10
DEVICE = torch.device("cuda:0")


def main() -> None:
    assert torch.cuda.is_available(), "E01.3 requires CUDA"
    checkpoint = torch.load(BACKBONE_PATH, map_location="cpu", weights_only=True)
    source_config = checkpoint["config"]
    backbone = build_mlp(source_config["hidden_width"], source_config["model_seed"])
    backbone.load_state_dict(checkpoint["model_state_dict"])
    backbone = backbone.to(DEVICE).eval()
    backbone.requires_grad_(False)
    frozen_parameters = {
        name: p.detach().clone() for name, p in backbone.named_parameters()
    }

    train_x, train_y_a, test_x, test_y_a = generate_data()
    validate_data(train_x, train_y_a, test_x, test_y_a)
    run_directory = RUNS_ROOT / datetime.now(timezone.utc).strftime(
        "independent_%Y%m%dT%H%M%S_%fZ"
    )
    run_directory.mkdir(parents=True, exist_ok=False)
    config = {
        "tasks": TASK_AMPLITUDES,
        "backbone_path": str(BACKBONE_PATH.relative_to(ROOT)),
        "source_config": source_config,
        "adapter_parameters_per_task": 33,
        "training_steps_per_task": TRAINING_STEPS,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "log_interval": LOG_INTERVAL,
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(DEVICE),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
    }
    (run_directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    adapters = {}
    results = {
        "A_original_backbone_test_mse": mean_squared_error(
            backbone(test_x), test_y_a
        ).item()
    }
    train_losses = {}
    with SummaryWriter(str(run_directory)) as writer:
        writer.add_text("run/config", json.dumps(config, indent=2), 0)
        for task_id, amplitude in TASK_AMPLITUDES.items():
            targets_train = amplitude * train_y_a
            targets_test = amplitude * test_y_a
            adapter = build_residual_head(source_config["hidden_width"]).to(DEVICE)
            optimizer = torch.optim.Adam(adapter.parameters(), lr=LEARNING_RATE)
            with torch.no_grad():
                initial_train_mse = mean_squared_error(
                    backbone(train_x), targets_train
                ).item()
                initial_test_mse = mean_squared_error(
                    backbone(test_x), targets_test
                ).item()
                base_test_prediction = backbone(test_x).clone()
            assert torch.equal(
                adapted_prediction(backbone, adapter, test_x), base_test_prediction
            ), f"Task {task_id}: zero adapter changed backbone predictions"

            writer.add_scalar(f"{task_id}/train_mse", initial_train_mse, 0)
            steps, losses = [0], [initial_train_mse]
            for update in range(1, TRAINING_STEPS + 1):
                optimizer.zero_grad(set_to_none=True)
                loss = mean_squared_error(
                    adapted_prediction(backbone, adapter, train_x), targets_train
                )
                loss.backward()
                for name, parameter in adapter.named_parameters():
                    assert (
                        parameter.grad is not None
                    ), f"{task_id}/{name}: gradient missing"
                    assert torch.isfinite(
                        parameter.grad
                    ).all(), f"{task_id}/{name}: nonfinite gradient"
                assert all(
                    p.grad is None for p in backbone.parameters()
                ), f"Task {task_id}: backbone received gradients"
                optimizer.step()
                if update % LOG_INTERVAL == 0 or update == TRAINING_STEPS:
                    with torch.no_grad():
                        current_loss = mean_squared_error(
                            adapted_prediction(backbone, adapter, train_x),
                            targets_train,
                        ).item()
                    writer.add_scalar(f"{task_id}/train_mse", current_loss, update)
                    writer.flush()
                    steps.append(update)
                    losses.append(current_loss)

            with torch.no_grad():
                adapted_test_prediction = adapted_prediction(backbone, adapter, test_x)
                final_test_mse = mean_squared_error(
                    adapted_test_prediction, targets_test
                ).item()
                final_train_mse = mean_squared_error(
                    adapted_prediction(backbone, adapter, train_x), targets_train
                ).item()
                assert torch.equal(
                    backbone(test_x), base_test_prediction
                ), f"Task {task_id}: frozen backbone output changed"
            writer.add_scalar(
                f"{task_id}/test_mse_final", final_test_mse, TRAINING_STEPS
            )
            adapters[task_id] = {
                name: value.detach().cpu().clone()
                for name, value in adapter.state_dict().items()
            }
            train_losses[task_id] = (steps, losses)
            results[task_id] = {
                "amplitude": amplitude,
                "initial_train_mse": initial_train_mse,
                "final_train_mse": final_train_mse,
                "initial_test_mse": initial_test_mse,
                "final_test_mse": final_test_mse,
            }

        # The independently saved B adapter must not change while C is trained.
        adapter_b_check = build_residual_head(source_config["hidden_width"])
        adapter_b_check.load_state_dict(adapters["B"])
        adapter_c = build_residual_head(source_config["hidden_width"])
        adapter_c.load_state_dict(adapters["C"])
        with torch.no_grad():
            b_after_c_test_mse = mean_squared_error(
                adapted_prediction(backbone, adapter_b_check.to(DEVICE), test_x),
                TASK_AMPLITUDES["B"] * test_y_a,
            ).item()
            c_test_mse = mean_squared_error(
                adapted_prediction(backbone, adapter_c.to(DEVICE), test_x),
                TASK_AMPLITUDES["C"] * test_y_a,
            ).item()
        results["B_test_mse_after_C_training"] = b_after_c_test_mse
        results["C_reload_test_mse"] = c_test_mse
        writer.add_scalar(
            "B/test_mse_after_C_training", b_after_c_test_mse, TRAINING_STEPS
        )

    (run_directory / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    torch.save(
        {
            "adapters": adapters,
            "config": config,
            "metrics": results,
            "train_x": train_x.cpu(),
            "train_y_a": train_y_a.cpu(),
            "test_x": test_x.cpu(),
            "test_y_a": test_y_a.cpu(),
        },
        run_directory / "adapters.pt",
    )

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"B": "tab:orange", "C": "tab:green"}
    with torch.no_grad():
        for task_id, amplitude in TASK_AMPLITUDES.items():
            adapter = build_residual_head(source_config["hidden_width"])
            adapter.load_state_dict(adapters[task_id])
            prediction = adapted_prediction(backbone, adapter.to(DEVICE), test_x)
            axes[0].plot(
                test_x.cpu().flatten(),
                prediction.cpu().flatten(),
                color=colors[task_id],
                label=f"Task {task_id} adapted",
            )
            axes[1].plot(
                *train_losses[task_id], color=colors[task_id], label=f"Task {task_id}"
            )
            axes[0].plot(
                test_x.cpu().flatten(),
                (amplitude * test_y_a).cpu().flatten(),
                color=colors[task_id],
                linestyle="--",
                alpha=0.7,
            )
        axes[0].plot(
            test_x.cpu().flatten(),
            backbone(test_x).cpu().flatten(),
            color="black",
            label="Frozen Task A",
        )
    axes[0].set(
        xlabel="x (radians)", ylabel="y", title="Independent adapter predictions"
    )
    axes[0].legend()
    axes[1].set(
        xlabel="Adapter updates", ylabel="Training MSE", title="Independent training"
    )
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(run_directory / "independent_adapters.png", dpi=150)
    plt.close(figure)
    print(json.dumps(results, indent=2))
    print(f"Saved independent adapters and run records: {run_directory}")


if __name__ == "__main__":
    main()
