"""Minimal hypernetwork mapping a scalar descriptor to adapter parameters."""

from torch import nn


def build_hypernetwork(hidden_width: int, output_size: int, seed: int) -> nn.Sequential:
    """Build a seeded MLP: z (N,1) -> generated vector (N, output_size)."""
    assert hidden_width > 0, f"hidden_width must be positive, got {hidden_width}"
    assert output_size > 0, f"output_size must be positive, got {output_size}"
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(generator.get_state())
        return nn.Sequential(
            nn.Linear(1, hidden_width, dtype=torch.float32),
            nn.Tanh(),
            nn.Linear(hidden_width, output_size, dtype=torch.float32),
        )
