"""E01.4: smoke-test generated adapter dimensions and gradient propagation.

This only verifies the computational path; it does not train a task generator.
"""

import torch
from torch.nn import functional as F

from adapthyr.models.hypernetwork import build_hypernetwork
from adapthyr.models.mlp import build_mlp

# --- Smoke-test configuration -------------------------------------------------
SEED = 42
HIDDEN_WIDTH = 16
ADAPTER_FEATURES = 32
OUTPUT_SIZE = ADAPTER_FEATURES + 1  # 32 weights and one bias.
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def main() -> None:
    generator = build_hypernetwork(HIDDEN_WIDTH, OUTPUT_SIZE, SEED).to(DEVICE)
    descriptor = torch.tensor([[2.0]], dtype=torch.float32, device=DEVICE)  # (1, 1)
    generated = generator(descriptor)
    assert generated.shape == (
        1,
        OUTPUT_SIZE,
    ), f"generated shape {generated.shape}; expected {(1, OUTPUT_SIZE)}"
    assert torch.isfinite(generated).all().item(), "generated parameters are nonfinite"

    weight = generated[0, :ADAPTER_FEATURES].reshape(1, ADAPTER_FEATURES)
    bias = generated[0, ADAPTER_FEATURES:].reshape(1)
    backbone = build_mlp(ADAPTER_FEATURES, seed=100).to(DEVICE).eval()
    with torch.no_grad():
        features = backbone[:-1](torch.tensor([[-1.0], [0.5], [2.0]], device=DEVICE))
        base_prediction = backbone[-1](features)
    target = torch.tensor([[0.2], [-0.1], [0.4]], device=DEVICE)

    before = [parameter.detach().clone() for parameter in generator.parameters()]
    optimizer = torch.optim.SGD(generator.parameters(), lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    # Recompute to ensure loss connects to the generator's computation graph.
    generated = generator(descriptor)
    weight = generated[0, :ADAPTER_FEATURES].reshape(1, ADAPTER_FEATURES)
    bias = generated[0, ADAPTER_FEATURES:].reshape(1)
    prediction = base_prediction + F.linear(features, weight, bias)
    loss = F.mse_loss(prediction, target)
    loss.backward()

    print(f"Device: {DEVICE} | descriptor shape: {tuple(descriptor.shape)}")
    print(
        f"Generated vector: {tuple(generated.shape)}; weight: {tuple(weight.shape)}; bias: {tuple(bias.shape)}"
    )
    print(f"Features: {tuple(features.shape)} -> prediction: {tuple(prediction.shape)}")
    print(f"Downstream MSE: {loss.item():.6f}")
    for name, parameter in generator.named_parameters():
        assert parameter.grad is not None, f"{name}: gradient missing"
        assert (
            torch.isfinite(parameter.grad).all().item()
        ), f"{name}: nonfinite gradient"
        print(
            f"{name}: grad shape={tuple(parameter.grad.shape)}, norm={parameter.grad.norm().item():.6f}"
        )

    optimizer.step()
    assert any(
        not torch.equal(old, new) for old, new in zip(before, generator.parameters())
    ), "generator parameters did not change after optimizer step"
    print(
        "Generator parameters changed after one optimizer step; gradient path is connected."
    )


if __name__ == "__main__":
    main()
