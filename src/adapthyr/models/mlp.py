"""Small scalar-to-scalar MLP for E01.1b. No training logic."""

import torch
from torch import nn


def build_mlp(hidden_width: int, seed: int) -> nn.Sequential:
    """Build 1 -> hidden_width -> hidden_width -> 1 with tanh hidden layers.

    Input/output: float32 tensors of shape (N, 1).
    All weights and biases are trainable; tanh has no parameters.
    Initialize on CPU before moving to a device. Repeatability is scoped to
    the same PyTorch environment, not guaranteed across software versions.
    """
    assert hidden_width > 0, f"hidden_width must be positive, got {hidden_width}"
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Linear initializes through PyTorch's default CPU RNG. Temporarily install
    # our dedicated generator's state, restoring the caller's RNG afterward.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(generator.get_state())
        model = nn.Sequential(
            nn.Linear(1, hidden_width, device="cpu", dtype=torch.float32),
            nn.Tanh(),
            nn.Linear(hidden_width, hidden_width, device="cpu", dtype=torch.float32),
            nn.Tanh(),
            nn.Linear(hidden_width, 1, device="cpu", dtype=torch.float32),
        )
    return model
