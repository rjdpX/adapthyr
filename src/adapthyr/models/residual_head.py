"""E01.2: a linear residual correction on frozen MLP features."""

import torch
from torch import Tensor, nn


def build_residual_head(hidden_width: int) -> nn.Linear:
    """Return a zero-initialized scalar correction w^T h + b.

    Features: (N, hidden_width); correction: (N, 1).
    Only weight (1, hidden_width) and bias (1,) are trainable.
    """
    assert hidden_width > 0, f"hidden_width must be positive, got {hidden_width}"
    # Linear's temporary random initialization must not advance the caller's RNG.
    with torch.random.fork_rng(devices=[]):
        adapter = nn.Linear(hidden_width, 1, device="cpu", dtype=torch.float32)
    nn.init.zeros_(adapter.weight)
    nn.init.zeros_(adapter.bias)
    return adapter


def adapted_prediction(
    backbone: nn.Sequential, adapter: nn.Linear, inputs: Tensor
) -> Tensor:
    """Compute f_0(x) + adapter(h(x)), mapping (N, 1) to (N, 1).

    The backbone must be the E01 MLP. Its last hidden activation is h(x).
    No backbone graph is recorded; gradients flow only into the adapter.
    """
    with torch.no_grad():
        features = backbone[:-1](inputs)
        base_prediction = backbone[-1](features)
    return base_prediction + adapter(features)
