"""Read-only scan of the random frozen generator's D adaptation loss vs z."""

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F

from adapthyr.models.hypernetwork import build_hypernetwork
from adapthyr.models.mlp import build_mlp

# --- Scan configuration --------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
PILOT_PATH = ROOT / "outputs/e01_6b/pilot_20261129T220053_015886Z/pilot.pt"
BACKBONE_PATH = ROOT / "outputs/e01_1e/task_a_seed42_20261129T172623Z/model.pt"
Z_MIN, Z_MAX = -5.0, 5.0
GRID_SIZE = 2001
INITIAL_Z = 2.0
PILOT_FINAL_Z = -0.048563070595264435
DEVICE = torch.device("cuda:0")
OUTPUT_ROOT = ROOT / "outputs/e01_6b_loss_scan"


def main() -> None:
    assert torch.cuda.is_available(), "Loss scan requires CUDA"
    assert GRID_SIZE > 1 and Z_MIN < Z_MAX, "Invalid scan grid"
    pilot = torch.load(PILOT_PATH, map_location="cpu", weights_only=True)
    backbone_state = torch.load(BACKBONE_PATH, map_location="cpu", weights_only=True)
    config = backbone_state["config"]
    backbone = build_mlp(config["hidden_width"], config["model_seed"])
    backbone.load_state_dict(backbone_state["model_state_dict"])
    backbone = backbone.to(DEVICE).eval().requires_grad_(False)
    frozen_backbone = {name: p.detach().clone() for name, p in backbone.named_parameters()}

    random_model = build_hypernetwork(16, 33, 42)
    random_model.load_state_dict(pilot["states"]["random_generator"]["model"])
    random_model = random_model.to(DEVICE).eval().requires_grad_(False)
    frozen_generator = {name: p.detach().clone() for name, p in random_model.named_parameters()}
    x, y = pilot["adaptation_x"].to(DEVICE), pilot["adaptation_y"].to(DEVICE)
    with torch.no_grad():
        features = backbone[:-1](x)
        base = backbone[-1](features)
        z_values = torch.linspace(Z_MIN, Z_MAX, GRID_SIZE, device=DEVICE).reshape(-1, 1)
        generated = random_model(z_values)
        weights = generated[:, :32].reshape(GRID_SIZE, 1, 32)
        biases = generated[:, 32:].reshape(GRID_SIZE, 1, 1)
        predictions = torch.bmm(weights, features.T.expand(GRID_SIZE, -1, -1)).transpose(1, 2)
        predictions = predictions + base.unsqueeze(0) + biases
        losses = ((predictions - y.unsqueeze(0)) ** 2).mean(dim=(1, 2))

        def scalar_loss(z: float) -> float:
            vector = random_model(torch.tensor([[z]], device=DEVICE))
            prediction = base + F.linear(features, vector[:, :32], vector[:, 32:].reshape(1))
            return ((prediction - y) ** 2).mean().item()

        scalar_grid_indices = (0, GRID_SIZE // 2, GRID_SIZE - 1)
        for index in scalar_grid_indices:
            reference = scalar_loss(z_values[index].item())
            assert abs(reference - losses[index].item()) < 1e-6, "Batched and scalar loss disagree"
        losses_at_initial = scalar_loss(INITIAL_Z)
        losses_at_pilot_final = scalar_loss(PILOT_FINAL_Z)
        assert abs(losses_at_initial - pilot["metrics"]["random_generator"]["initial_adaptation_mse"]) < 1e-5
        assert abs(losses_at_pilot_final - pilot["metrics"]["random_generator"]["final_adaptation_mse"]) < 1e-5
        assert torch.isfinite(losses).all().item(), "Scan contains nonfinite loss"

    minimum_index = int(torch.argmin(losses).item())
    minimum_z, minimum_loss = z_values[minimum_index].item(), losses[minimum_index].item()
    run_directory = OUTPUT_ROOT / datetime.now(timezone.utc).strftime("random_z_scan_%Y%m%dT%H%M%S_%fZ")
    run_directory.mkdir(parents=True, exist_ok=False)
    scan_config = {
        "method": "random_generator",
        "source_pilot": str(PILOT_PATH.relative_to(ROOT)),
        "interval": [Z_MIN, Z_MAX], "grid_size": GRID_SIZE,
        "grid_spacing": (Z_MAX - Z_MIN) / (GRID_SIZE - 1),
        "initial_z": INITIAL_Z, "pilot_final_z": PILOT_FINAL_Z,
        "trainable_parameters": 0, "updates": 0,
        "generator_frozen": True, "backbone_frozen": True,
        "adaptation_samples": int(x.shape[0]), "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(DEVICE),
    }
    metrics = {
        "loss_at_initial_z": losses_at_initial,
        "loss_at_pilot_final_z": losses_at_pilot_final,
        "minimum_grid_z": minimum_z,
        "minimum_grid_adaptation_mse": minimum_loss,
        "improvement_over_pilot_loss_ratio": losses_at_pilot_final / minimum_loss,
        "minimum_is_at_scan_boundary": minimum_index in (0, GRID_SIZE - 1),
    }
    (run_directory / "config.json").write_text(json.dumps(scan_config, indent=2) + "\n")
    (run_directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    torch.save({"z": z_values.cpu(), "adaptation_mse": losses.cpu(),
                "config": scan_config, "metrics": metrics}, run_directory / "scan.pt")

    plt.figure(figsize=(7.2, 4.4))
    plt.plot(z_values.cpu().flatten(), losses.cpu(), color="#536f86", linewidth=1.6)
    plt.scatter([INITIAL_Z], [losses_at_initial], marker="o", label="initial z")
    plt.scatter([PILOT_FINAL_Z], [losses_at_pilot_final], marker="s", label="pilot final z")
    plt.scatter([minimum_z], [minimum_loss], marker="*", s=100, label="grid minimum")
    plt.xlabel("Latent z")
    plt.ylabel("Five-observation D MSE")
    plt.title("Random frozen generator: adaptation loss scan")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(run_directory / "loss_vs_z.png", dpi=180)
    plt.close()

    assert all(torch.equal(p, frozen_backbone[name]) for name, p in backbone.named_parameters())
    assert all(torch.equal(p, frozen_generator[name]) for name, p in random_model.named_parameters())
    print(json.dumps({"config": scan_config, "metrics": metrics}, indent=2))
    print(f"Saved read-only scan: {run_directory}")


if __name__ == "__main__":
    main()
