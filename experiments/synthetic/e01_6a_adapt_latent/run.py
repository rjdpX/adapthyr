"""E01.6a: optimize one new latent for unseen interpolation Task D.

Only z_D changes. The trained A/B/C generator and Task A backbone stay frozen.
Five labeled D observations adapt z_D; the dense test grid is evaluation-only.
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

# --- Adaptation configuration -------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
SOURCE_RUN = ROOT / "outputs/e01_5/known_abc_20261129T192632_273305Z"
BACKBONE_PATH = ROOT / "outputs/e01_1e/task_a_seed42_20261129T172623Z/model.pt"
RUNS_ROOT = ROOT / "outputs/e01_6a"
TARGET_AMPLITUDE = 1.5  # D is for observation-label construction only.
ADAPTATION_INPUTS = (
    -2.4,
    -1.2,
    0.7,
    1.9,
    2.7,
)  # Five fixed, nonzero-sine locations, radians.
INITIAL_LATENT = 2.0  # Midpoint of training descriptors 1, 2, 3; not D's amplitude.
LATENT_STEPS = 500
LATENT_LEARNING_RATE = 0.02
LOG_INTERVAL = 10
DEVICE = torch.device("cuda:0")


def main() -> None:
    assert torch.cuda.is_available(), "E01.6a requires CUDA"
    generator_checkpoint = torch.load(
        SOURCE_RUN / "generator.pt", map_location="cpu", weights_only=True
    )
    source_config = generator_checkpoint["config"]
    backbone_checkpoint = torch.load(
        BACKBONE_PATH, map_location="cpu", weights_only=True
    )
    backbone_config = backbone_checkpoint["config"]

    backbone = build_mlp(backbone_config["hidden_width"], backbone_config["model_seed"])
    backbone.load_state_dict(backbone_checkpoint["model_state_dict"])
    backbone = backbone.to(DEVICE).eval().requires_grad_(False)
    generator = build_hypernetwork(16, 33, source_config["generator_seed"])
    generator.load_state_dict(generator_checkpoint["generator_state_dict"])
    generator = generator.to(DEVICE).eval().requires_grad_(False)
    frozen_backbone = {
        name: p.detach().clone() for name, p in backbone.named_parameters()
    }
    frozen_generator = {
        name: p.detach().clone() for name, p in generator.named_parameters()
    }

    # Reuse the held-out x grid from the source run; D observations are disjoint.
    test_x = generator_checkpoint["test_x"].to(DEVICE)
    test_y = TARGET_AMPLITUDE * generator_checkpoint["test_y_a"].to(DEVICE)
    adaptation_x = torch.tensor(
        ADAPTATION_INPUTS, dtype=torch.float32, device=DEVICE
    ).reshape(-1, 1)
    adaptation_y = TARGET_AMPLITUDE * torch.sin(adaptation_x)
    assert adaptation_x.shape == adaptation_y.shape == (5, 1)
    assert all(
        abs(torch.sin(adaptation_x).flatten()) > 0.25
    ), "Adaptation point too close to a sine zero"
    assert (
        not (torch.abs(adaptation_x[:, None, :] - test_x[None, :, :]) < 1e-6)
        .any()
        .item()
    ), "adaptation and evaluation inputs overlap"

    latent = torch.nn.Parameter(torch.tensor([[INITIAL_LATENT]], device=DEVICE))

    def predict(inputs: torch.Tensor) -> torch.Tensor:
        """Apply frozen backbone plus generated adapter, retaining gradients to z."""
        generated = generator(latent)
        assert generated.shape == (
            1,
            33,
        ), f"generator output shape {generated.shape} != (1, 33)"
        weight, bias = generated[:, :32].reshape(1, 32), generated[:, 32:].reshape(1)
        with torch.no_grad():
            features = backbone[:-1](inputs)
            base = backbone[-1](features)
        return base + F.linear(features, weight, bias)

    with torch.no_grad():
        initial_adaptation_mse = mean_squared_error(
            predict(adaptation_x), adaptation_y
        ).item()
        initial_test_mse = mean_squared_error(predict(test_x), test_y).item()
    optimizer = torch.optim.Adam([latent], lr=LATENT_LEARNING_RATE)
    run_directory = RUNS_ROOT / datetime.now(timezone.utc).strftime(
        "task_d_%Y%m%dT%H%M%S_%fZ"
    )
    run_directory.mkdir(parents=True, exist_ok=False)
    config = {
        "task": "D interpolation; amplitude used only for observation labels and evaluation",
        "source_run": str(SOURCE_RUN.relative_to(ROOT)),
        "target_amplitude_hidden_from_optimization": TARGET_AMPLITUDE,
        "adaptation_inputs_radians": list(ADAPTATION_INPUTS),
        "adaptation_samples": len(ADAPTATION_INPUTS),
        "evaluation_points": int(test_x.shape[0]),
        "initial_latent": INITIAL_LATENT,
        "latent_steps": LATENT_STEPS,
        "latent_learning_rate": LATENT_LEARNING_RATE,
        "trainable_parameters": 1,
        "generator_frozen": True,
        "backbone_frozen": True,
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(DEVICE),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
    }
    (run_directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2))
    print(
        f"Initial adaptation/test MSE: {initial_adaptation_mse:.6f} / {initial_test_mse:.6f}"
    )

    steps, losses = [0], [initial_adaptation_mse]
    with SummaryWriter(str(run_directory)) as writer:
        writer.add_text("run/config", json.dumps(config, indent=2), 0)
        writer.add_scalar("D/adaptation_mse", initial_adaptation_mse, 0)
        for step in range(1, LATENT_STEPS + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = mean_squared_error(predict(adaptation_x), adaptation_y)
            loss.backward()
            assert (
                latent.grad is not None and torch.isfinite(latent.grad).all().item()
            ), "latent gradient missing or nonfinite"
            assert all(
                p.grad is None for p in generator.parameters()
            ), "generator received gradients"
            assert all(
                p.grad is None for p in backbone.parameters()
            ), "backbone received gradients"
            optimizer.step()
            if step % LOG_INTERVAL == 0 or step == LATENT_STEPS:
                with torch.no_grad():
                    current = mean_squared_error(
                        predict(adaptation_x), adaptation_y
                    ).item()
                writer.add_scalar("D/adaptation_mse", current, step)
                writer.flush()
                steps.append(step)
                losses.append(current)

        with torch.no_grad():
            final_adaptation_mse = mean_squared_error(
                predict(adaptation_x), adaptation_y
            ).item()
            final_prediction = predict(test_x)
            final_test_mse = mean_squared_error(final_prediction, test_y).item()
        writer.add_scalar("D/test_mse_final", final_test_mse, LATENT_STEPS)

    assert all(
        torch.equal(p, frozen_generator[name])
        for name, p in generator.named_parameters()
    )
    assert all(
        torch.equal(p, frozen_backbone[name]) for name, p in backbone.named_parameters()
    )
    assert not torch.equal(
        latent.detach(), torch.tensor([[INITIAL_LATENT]], device=DEVICE)
    ), "latent was not optimized"
    metrics = {
        "initial_latent": INITIAL_LATENT,
        "optimized_latent": latent.item(),
        "initial_adaptation_mse": initial_adaptation_mse,
        "final_adaptation_mse": final_adaptation_mse,
        "initial_test_mse": initial_test_mse,
        "final_test_mse": final_test_mse,
    }
    (run_directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    torch.save(
        {
            "optimized_latent": latent.detach().cpu(),
            "adaptation_x": adaptation_x.cpu(),
            "adaptation_y": adaptation_y.cpu(),
            "test_x": test_x.cpu(),
            "test_y": test_y.cpu(),
            "config": config,
            "metrics": metrics,
        },
        run_directory / "adaptation.pt",
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(test_x.cpu().flatten(), test_y.cpu().flatten(), label="D ground truth")
    axes[0].plot(
        test_x.cpu().flatten(),
        final_prediction.cpu().flatten(),
        label="Adapted prediction",
    )
    axes[0].scatter(
        adaptation_x.cpu().flatten(),
        adaptation_y.cpu().flatten(),
        label="5 adaptation observations",
    )
    axes[0].set(xlabel="x (radians)", ylabel="y", title="D interpolation")
    axes[0].legend()
    axes[1].plot(steps, losses)
    axes[1].set(
        xlabel="Latent updates", ylabel="Adaptation MSE", title="Latent optimization"
    )
    figure.tight_layout()
    figure.savefig(run_directory / "adaptation_results.png", dpi=150)
    plt.close(figure)
    print(json.dumps(metrics, indent=2))
    print(f"Saved run: {run_directory}")


if __name__ == "__main__":
    main()
