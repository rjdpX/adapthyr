"""E01.6b: paired Task D pilot; trained/random generators vs independent head.

Same five observations, 500 Adam updates and learning rate for every method.
Only adaptation labels enter optimization; test labels are used after fitting.
No direct conditioning, Task E, seed sweep or hyperparameter search.
"""

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from adapthyr.models.hypernetwork import build_hypernetwork
from adapthyr.models.mlp import build_mlp
from adapthyr.models.residual_head import build_residual_head

# --- Pilot configuration ------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "outputs/e01_6a/task_d_20261129T214628_086889Z/adaptation.pt"
BACKBONE_PATH = ROOT / "outputs/e01_1e/task_a_seed42_20261129T172623Z/model.pt"
GENERATOR_PATH = ROOT / "outputs/e01_5/known_abc_20261129T192632_273305Z/generator.pt"
RUNS_ROOT = ROOT / "outputs/e01_6b"
METHODS = ("trained_generator", "random_generator", "independent_adapter")
GENERATOR_WIDTH = 16
RANDOM_SEED = 42  # One fixed random-generator realization; no seed selection.
INITIAL_LATENT = 2.0
UPDATES = 500
LEARNING_RATE = 0.02
LOG_INTERVAL = 10
DEVICE = torch.device("cuda:0")


def predict(
    features: torch.Tensor,
    base: torch.Tensor,
    model: torch.nn.Module,
    latent: torch.Tensor | None,
) -> torch.Tensor:
    """Return (N,1) predictions; latent=None selects the independent head.

    Frozen features/base: (N,32)/(N,1). Generated vector: (1,33), ordered
    [32 weights, bias]. Functional use preserves gradients back to latent.
    """
    if latent is None:
        return base + model(features)
    vector = model(latent)
    return base + F.linear(features, vector[:, :32], vector[:, 32:].reshape(1))


def main() -> None:
    assert torch.cuda.is_available(), "E01.6b requires CUDA"
    assert (
        UPDATES > 0 and LOG_INTERVAL > 0
    ), f"Invalid update/log interval: {UPDATES}/{LOG_INTERVAL}"
    data = torch.load(DATA_PATH, map_location="cpu", weights_only=True)
    backbone_checkpoint = torch.load(
        BACKBONE_PATH, map_location="cpu", weights_only=True
    )
    generator_checkpoint = torch.load(
        GENERATOR_PATH, map_location="cpu", weights_only=True
    )
    config_a = backbone_checkpoint["config"]
    backbone = build_mlp(config_a["hidden_width"], config_a["model_seed"])
    backbone.load_state_dict(backbone_checkpoint["model_state_dict"])
    backbone = backbone.to(DEVICE).eval().requires_grad_(False)
    backbone_before = {
        name: p.detach().clone() for name, p in backbone.named_parameters()
    }
    x, y = data["adaptation_x"].to(DEVICE), data["adaptation_y"].to(DEVICE)
    test_x, test_y = data["test_x"].to(DEVICE), data["test_y"].to(DEVICE)
    assert x.shape == y.shape == (5, 1), f"Adaptation shapes: {x.shape}/{y.shape}"
    assert (
        test_x.shape == test_y.shape == (256, 1)
    ), f"Test shapes: {test_x.shape}/{test_y.shape}"
    assert (x - test_x.T).abs().min().item() > 1e-6, "Adaptation/test overlap"
    with torch.no_grad():
        features, test_features = backbone[:-1](x), backbone[:-1](test_x)
        base, test_base = backbone[-1](features), backbone[-1](test_features)

    run = RUNS_ROOT / datetime.now(timezone.utc).strftime("pilot_%Y%m%dT%H%M%S_%fZ")
    run.mkdir(parents=True, exist_ok=False)
    config = {
        "methods": METHODS,
        "updates_per_method": UPDATES,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "initial_latent": INITIAL_LATENT,
        "random_generator_seed": RANDOM_SEED,
        "generator_width": GENERATOR_WIDTH,
        "log_interval": LOG_INTERVAL,
        "adaptation_samples": 5,
        "test_samples": 256,
        "source_data": str(DATA_PATH.relative_to(ROOT)),
        "source_backbone": str(BACKBONE_PATH.relative_to(ROOT)),
        "source_generator": str(GENERATOR_PATH.relative_to(ROOT)),
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(DEVICE),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "limits": "One seed and fixed observation set; equal updates/LR are not equal compute or capacity.",
    }
    (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    metrics, states, curves, predictions = {}, {}, {}, {}
    with SummaryWriter(str(run)) as writer:
        writer.add_text("pilot/config", json.dumps(config, indent=2), 0)
        for method in METHODS:
            latent = None
            if method == "independent_adapter":
                model = build_residual_head(32).to(DEVICE)
                trainable = list(model.parameters())
            else:
                model = build_hypernetwork(GENERATOR_WIDTH, 33, RANDOM_SEED)
                if method == "trained_generator":
                    model.load_state_dict(generator_checkpoint["generator_state_dict"])
                model = model.to(DEVICE).eval().requires_grad_(False)
                latent = torch.nn.Parameter(
                    torch.tensor([[INITIAL_LATENT]], device=DEVICE)
                )
                trainable = [latent]
            frozen_before = {
                name: p.detach().clone()
                for name, p in model.named_parameters()
                if not p.requires_grad
            }
            initial_parameters = [p.detach().clone() for p in trainable]
            optimizer = torch.optim.Adam(trainable, lr=LEARNING_RATE)
            with torch.no_grad():
                initial_mse = (
                    ((predict(features, base, model, latent) - y) ** 2).mean().item()
                )
            steps, losses = [0], [initial_mse]
            writer.add_scalar(f"{method}/adaptation_mse", initial_mse, 0)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for update in range(1, UPDATES + 1):
                optimizer.zero_grad(set_to_none=True)
                loss = ((predict(features, base, model, latent) - y) ** 2).mean()
                loss.backward()
                for parameter in trainable:
                    assert (
                        parameter.grad is not None
                    ), f"{method}: missing adaptation gradient"
                    assert (
                        torch.isfinite(parameter.grad).all().item()
                    ), f"{method}: nonfinite gradient"
                optimizer.step()
                if update % LOG_INTERVAL == 0 or update == UPDATES:
                    with torch.no_grad():
                        value = (
                            ((predict(features, base, model, latent) - y) ** 2)
                            .mean()
                            .item()
                        )
                    steps.append(update)
                    losses.append(value)
                    writer.add_scalar(f"{method}/adaptation_mse", value, update)
                    writer.flush()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            assert any(
                not torch.equal(a, b) for a, b in zip(initial_parameters, trainable)
            ), f"{method}: no update"
            for name, parameter in model.named_parameters():
                if name in frozen_before:
                    assert torch.equal(
                        parameter, frozen_before[name]
                    ), f"{method}: frozen parameter changed: {name}"
                    assert (
                        parameter.grad is None
                    ), f"{method}: frozen parameter received gradient: {name}"
            with torch.no_grad():
                prediction = predict(test_features, test_base, model, latent)
                assert (
                    prediction.shape == test_y.shape
                ), f"{method}: prediction shape {prediction.shape}"
                assert (
                    torch.isfinite(prediction).all().item()
                ), f"{method}: nonfinite predictions"
                test_mse = ((prediction - test_y) ** 2).mean().item()
            metrics[method] = {
                "initial_adaptation_mse": initial_mse,
                "final_adaptation_mse": losses[-1],
                "final_test_mse": test_mse,
                "adaptation_parameters": sum(p.numel() for p in trainable),
                "shared_model_parameters": sum(p.numel() for p in backbone.parameters())
                + (0 if latent is None else sum(p.numel() for p in model.parameters())),
                "adaptation_loop_seconds_with_checks_logging": seconds,
                "final_latent": None if latent is None else latent.item(),
            }
            states[method] = {
                "model": {
                    name: p.detach().cpu() for name, p in model.state_dict().items()
                },
                "latent": None if latent is None else latent.detach().cpu(),
            }
            curves[method], predictions[method] = (steps, losses), prediction.cpu()
            writer.add_scalar(f"{method}/test_mse_final", test_mse, UPDATES)
    for name, parameter in backbone.named_parameters():
        assert torch.equal(
            parameter, backbone_before[name]
        ), f"Backbone changed: {name}"
        assert parameter.grad is None, f"Backbone received gradients: {name}"
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    torch.save(
        {
            "states": states,
            "metrics": metrics,
            "config": config,
            "adaptation_x": x.cpu(),
            "adaptation_y": y.cpu(),
            "test_x": test_x.cpu(),
            "test_y": test_y.cpu(),
            "predictions": predictions,
            "curves": curves,
        },
        run / "pilot.pt",
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(test_x.cpu().flatten(), test_y.cpu().flatten(), "k--", label="D truth")
    axes[0].scatter(
        x.cpu().flatten(), y.cpu().flatten(), color="black", label="5 observations"
    )
    for method in METHODS:
        axes[0].plot(
            test_x.cpu().flatten(), predictions[method].flatten(), label=method
        )
        axes[1].semilogy(*curves[method], label=method)
    axes[0].set(xlabel="x (radians)", ylabel="y", title="Final held-out predictions")
    axes[1].set(xlabel="Adaptation updates", ylabel="Adaptation MSE (log scale)")
    for axis in axes:
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(run / "pilot.png", dpi=150)
    plt.close(figure)
    print(json.dumps(metrics, indent=2))
    print(f"Saved pilot: {run}")


if __name__ == "__main__":
    main()
