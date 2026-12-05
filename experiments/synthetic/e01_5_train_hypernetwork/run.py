"""E01.5: jointly train one hypernetwork on the known A/B/C sine tasks.

The generator maps fixed scalar descriptors to the 33 residual-head parameters.
Only generator parameters train. D/E are excluded; held-out inputs are evaluated
once after training. This is a mechanism check, not unseen-task transfer evidence.
"""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from adapthyr.models.hypernetwork import build_hypernetwork
from adapthyr.models.mlp import build_mlp
from experiments.synthetic.e01_1_single_task_mlp.run import (
    generate_data,
    mean_squared_error,
    validate_data,
)
from experiments.synthetic.e01_4_hypernetwork_smoke.run import (
    HIDDEN_WIDTH as GENERATOR_WIDTH,
)

# --- Experiment configuration -------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
BACKBONE_PATH = ROOT / "outputs/e01_1e/task_a_seed42_20261129T172623Z/model.pt"
RUNS_ROOT = ROOT / "outputs/e01_5"
TASKS = {
    "A": (1.0, 1.0),
    "B": (2.0, 2.0),
    "C": (3.0, 3.0),
}  # amplitude, fixed descriptor
GENERATOR_SEED = 42
TRAINING_STEPS = 1000
LEARNING_RATE = 0.001
LOG_INTERVAL = 10
DEVICE = torch.device("cuda:0")


def main() -> None:
    assert torch.cuda.is_available(), "E01.5 requires CUDA"
    checkpoint = torch.load(BACKBONE_PATH, map_location="cpu", weights_only=True)
    backbone_config = checkpoint["config"]
    backbone = build_mlp(backbone_config["hidden_width"], backbone_config["model_seed"])
    backbone.load_state_dict(checkpoint["model_state_dict"])
    backbone = backbone.to(DEVICE).eval().requires_grad_(False)
    frozen_backbone = {
        name: p.detach().clone() for name, p in backbone.named_parameters()
    }

    train_x, train_y_a, test_x, test_y_a = generate_data()
    validate_data(train_x, train_y_a, test_x, test_y_a)
    generator = build_hypernetwork(GENERATOR_WIDTH, 33, GENERATOR_SEED).to(DEVICE)
    descriptors = {
        task: torch.tensor([[descriptor]], dtype=torch.float32, device=DEVICE)
        for task, (_, descriptor) in TASKS.items()
    }
    targets_train = {
        task: amplitude * train_y_a for task, (amplitude, _) in TASKS.items()
    }
    targets_test = {
        task: amplitude * test_y_a for task, (amplitude, _) in TASKS.items()
    }

    run_directory = RUNS_ROOT / datetime.now(timezone.utc).strftime(
        "known_abc_%Y%m%dT%H%M%S_%fZ"
    )
    run_directory.mkdir(parents=True, exist_ok=False)
    config = {
        "tasks": TASKS,
        "descriptors_fixed_not_optimized": True,
        "backbone_path": str(BACKBONE_PATH.relative_to(ROOT)),
        "generator": "MLP 1-16-33 with tanh hidden activation",
        "generator_seed": GENERATOR_SEED,
        "generator_parameters": sum(p.numel() for p in generator.parameters()),
        "frozen_backbone_parameters": sum(p.numel() for p in backbone.parameters()),
        "training_steps": TRAINING_STEPS,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "objective": "mean prediction MSE across A/B/C",
        "log_interval": LOG_INTERVAL,
        "train_samples_per_task": train_x.shape[0],
        "test_points_per_task": test_x.shape[0],
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(DEVICE),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
    }
    (run_directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2))

    def task_predictions(task: str, inputs: torch.Tensor) -> torch.Tensor:
        """Apply generated vector functionally; preserve autograd to generator."""
        generated = generator(descriptors[task])
        assert generated.shape == (
            1,
            33,
        ), f"{task}: generator output {generated.shape} != (1, 33)"
        assert (
            torch.isfinite(generated).all().item()
        ), f"{task}: generated parameters nonfinite"
        weight = generated[0, :32].reshape(1, 32)
        bias = generated[0, 32:].reshape(1)
        with torch.no_grad():
            features = backbone[:-1](inputs)
            base = backbone[-1](features)
        return base + F.linear(features, weight, bias)

    optimizer = torch.optim.Adam(generator.parameters(), lr=LEARNING_RATE)
    loss_steps, loss_values = [], []
    with SummaryWriter(str(run_directory)) as writer:
        writer.add_text("run/config", json.dumps(config, indent=2), 0)
        for update in range(1, TRAINING_STEPS + 1):
            optimizer.zero_grad(set_to_none=True)
            task_losses = {
                task: mean_squared_error(
                    task_predictions(task, train_x), targets_train[task]
                )
                for task in TASKS
            }
            joint_loss = torch.stack(tuple(task_losses.values())).mean()
            joint_loss.backward()
            for name, parameter in generator.named_parameters():
                assert parameter.grad is not None, f"generator {name}: gradient missing"
                assert (
                    torch.isfinite(parameter.grad).all().item()
                ), f"generator {name}: nonfinite gradient"
            assert all(
                parameter.grad is None for parameter in backbone.parameters()
            ), "frozen backbone received gradients"
            optimizer.step()

            if update % LOG_INTERVAL == 0 or update == TRAINING_STEPS:
                with torch.no_grad():
                    logged_losses = {
                        task: mean_squared_error(
                            task_predictions(task, train_x), targets_train[task]
                        ).item()
                        for task in TASKS
                    }
                    mean_loss = sum(logged_losses.values()) / len(logged_losses)
                for task, value in logged_losses.items():
                    writer.add_scalar(f"{task}/train_mse", value, update)
                writer.add_scalar("joint/train_mse", mean_loss, update)
                writer.flush()
                loss_steps.append(update)
                loss_values.append(mean_loss)
                print(
                    f"Update {update:4d}/{TRAINING_STEPS}: joint train MSE={mean_loss:.6f}"
                )

        results = {}
        generated_adapters = {}
        with torch.no_grad():
            for task in TASKS:
                prediction = task_predictions(task, test_x)
                generated_adapters[task] = (
                    generator(descriptors[task]).detach().cpu().reshape(-1)
                )
                results[task] = {
                    "final_train_mse": mean_squared_error(
                        task_predictions(task, train_x), targets_train[task]
                    ).item(),
                    "final_test_mse": mean_squared_error(
                        prediction, targets_test[task]
                    ).item(),
                }
                writer.add_scalar(
                    f"{task}/test_mse_final",
                    results[task]["final_test_mse"],
                    TRAINING_STEPS,
                )
        writer.flush()

    for name, parameter in backbone.named_parameters():
        assert torch.equal(
            parameter, frozen_backbone[name]
        ), f"backbone changed: {name}"
    (run_directory / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    torch.save(
        {
            "generator_state_dict": {
                name: p.detach().cpu() for name, p in generator.state_dict().items()
            },
            "generated_adapters": generated_adapters,
            "config": config,
            "metrics": results,
            "train_x": train_x.cpu(),
            "train_y_a": train_y_a.cpu(),
            "test_x": test_x.cpu(),
            "test_y_a": test_y_a.cpu(),
        },
        run_directory / "generator.pt",
    )

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    with torch.no_grad():
        for task, (amplitude, _) in TASKS.items():
            axes[0].plot(
                test_x.cpu().flatten(),
                task_predictions(task, test_x).cpu().flatten(),
                label=f"{task}: generated",
            )
            axes[0].plot(
                test_x.cpu().flatten(),
                (amplitude * test_y_a).cpu().flatten(),
                linestyle="--",
                alpha=0.6,
                label=f"{task}: target",
            )
    axes[0].set(
        xlabel="x (radians)", ylabel="y", title="Known-task generated predictions"
    )
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].plot(loss_steps, loss_values)
    axes[1].set(
        xlabel="Generator updates", ylabel="Mean task MSE", title="Joint training loss"
    )
    figure.tight_layout()
    figure.savefig(run_directory / "known_task_results.png", dpi=150)
    plt.close(figure)
    print(json.dumps(results, indent=2))
    print(f"Saved run: {run_directory}")


if __name__ == "__main__":
    main()
