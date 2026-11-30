from __future__ import annotations

"""Main fully-connected stack with residual connections (Sub-Project 3a).

Implements paper §3.2 + Table 2 main FC stack:
    h1 = ELU(FC(145 → 512)) + h0         (residual)
    h2 = ELU(FC(512 → 512)) + h1         (residual)
    h3 = ELU(FC(512 → 256)) + Proj(h2)   (residual via linear projection)
    h4 = ELU(FC(256 → 128))              (no residual, terminal)
    e_t = h4

Reference (paper §3.2 / lines 1304-1500):
    "residual connections (He et al., 2016) in the fully connected
    layers of the decision network" (line 1448)
    "Dimension of hidden layers = [512, 512, 256, 128]" (Table 2)
    "Activation function = ELU" (Table 2)

Differentiable (Engineering Rule #3). Output is a 128-dim encoding e_t
which is then passed to the output heads (Step 5).
"""

import torch
import torch.nn as nn


# Default hidden widths per Table 2
DEFAULT_HIDDEN_DIMS = [512, 512, 256, 128]


class ResidualBlock(nn.Module):
    """FC + ELU + residual. If in_dim != out_dim, projects the skip."""

    def __init__(self, in_dim: int, out_dim: int, activation: type = nn.ELU):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.act = activation()
        if in_dim == out_dim:
            self.skip_proj = nn.Identity()
        else:
            # Linear projection of skip connection when dims differ
            self.skip_proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.fc(x)) + self.skip_proj(x)


class MainFCStack(nn.Module):
    """Main FC stack with residual connections.

    Maps 145-dim input to 128-dim final encoding e_t.

    Architecture (per Table 2 + spec §3.2):
        h1 = ELU(FC(145 → 512)) + h0
        h2 = ELU(FC(512 → 512)) + h1
        h3 = ELU(FC(512 → 256)) + Proj(h2)
        h4 = ELU(FC(256 → 128))     # terminal (no residual)
        e_t = h4

    Args:
        in_dim: input feature dim (default 145 = state_dim).
        hidden_dims: list of hidden widths (default [512, 512, 256, 128]).
        activation: hidden activation (default ELU per Table 2).
    """

    def __init__(
        self,
        in_dim: int = 145,
        hidden_dims: list[int] | None = None,
        activation: type = nn.ELU,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = list(DEFAULT_HIDDEN_DIMS)
        if not hidden_dims:
            raise ValueError("hidden_dims must be non-empty")

        self.in_dim = in_dim
        self.hidden_dims = list(hidden_dims)
        self.out_dim = hidden_dims[-1]

        # Build residual blocks
        dims = [in_dim] + self.hidden_dims
        blocks = []
        for i in range(len(dims) - 1):
            is_last = i == len(dims) - 2
            if is_last:
                # Terminal block: no residual (per spec §3.2)
                blocks.append(nn.Linear(dims[i], dims[i + 1]))
                blocks.append(activation())
            else:
                blocks.append(ResidualBlock(dims[i], dims[i + 1], activation))
        self.blocks = nn.Sequential(*blocks)

        self._init_weights()

    def _init_weights(self):
        """Xavier-uniform with smaller gain for stability (DeepALM convention)."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, in_dim) input features.

        Returns:
            (batch, out_dim) final encoding e_t.
        """
        if x.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected last dim {self.in_dim}, got shape {tuple(x.shape)}"
            )
        return self.blocks(x)


def count_residual_blocks(stack: MainFCStack) -> int:
    """Count the number of ResidualBlock modules (terminal Linear not counted)."""
    return sum(1 for m in stack.modules() if isinstance(m, ResidualBlock))
