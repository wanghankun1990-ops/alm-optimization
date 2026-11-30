from __future__ import annotations

"""Portfolio encoders for the 2023 paper AFA policy (Sub-Project 3a).

Implements the 4 portfolio encoders from paper §3.2 (lines 1260–1280):
    - B_pre: bond portfolio (pre-decision) → 32-dim encoding
    - K_pre: borrowing portfolio (pre-decision) → 32-dim encoding
    - R_t  : loan portfolio (Eq 8 + Eq 9 vector, 180-dim) → 32-dim
    - S_t  : deposit portfolio (S^D, S^F) → 32-dim

Each encoder is a 2-layer FC network per Table 2 + Gemini R9:
    FC(in_dim → 64, ELU) → FC(64 → 32)

ELU activation per paper §4 "Activation function = ELU" (Table 2).
The 64-dim "hidden encoding layer" and 32-dim "Dimension of encoding"
are explicitly stated in Table 2; per Gemini R9 (2026-08-13) the "64
hidden" applies ONLY to portfolio encoders, not the yield PCA.

Differentiable (Engineering Rule #3). State inputs are detached via
sg[X_t] before the encoder forward pass (paper Eq 48), which is the
caller's responsibility.
"""

import torch
import torch.nn as nn


# Default input dims per paper §2.1.4 + R-DA-024.P17.1.B (2026-08-31)
# OLD: B/K 是 13/16 maturity bucket dim
# NEW: B/K 是 180-dim cash flow grid (Eq 17a paper-faithful, V(B) = ⟨D, B⟩)
DEFAULT_B_DIM: int = 180   # B 物理 180-dim cash flow grid (P17.1.B 实施)
DEFAULT_K_DIM: int = 180   # K 物理 180-dim cash flow grid (P17.1.C 实施)
DEFAULT_R_DIM: int = 180   # R_E + R_P 物理 180-dim
DEFAULT_S_DIM: int = 2     # (S^D, S^F) 仍是 1D scalar 简化

# Per Table 2 / Gemini R9
DEFAULT_HIDDEN: int = 64
DEFAULT_ENCODING: int = 32


class PortfolioEncoder(nn.Module):
    """Single portfolio encoder: FC(in → 64, ELU) → FC(64 → 32).

    Used in parallel for B_pre, K_pre, R_t, S_t (4 encoders in total).

    Args:
        in_dim: input portfolio dimension (e.g. 6 for B_pre, 180 for R_t).
        hidden: hidden layer width (Table 2: 64).
        out: output encoding dimension (Table 2: 32).

    Forward:
        Input: (batch, in_dim) portfolio vector
        Output: (batch, out) encoding
    """

    def __init__(
        self,
        in_dim: int,
        hidden: int = DEFAULT_HIDDEN,
        out: int = DEFAULT_ENCODING,
    ):
        super().__init__()
        if in_dim < 1:
            raise ValueError(f"in_dim must be ≥ 1, got {in_dim}")
        if hidden < 1 or out < 1:
            raise ValueError(
                f"hidden and out must be ≥ 1, got hidden={hidden}, out={out}"
            )
        self.in_dim = in_dim
        self.hidden = hidden
        self.out = out

        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.ELU()  # paper Table 2: ELU
        self.fc2 = nn.Linear(hidden, out)

        self._init_weights()

    def _init_weights(self):
        """Xavier-uniform init with smaller gain for stability (DeepALM convention)."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode portfolio.

        Args:
            x: (batch, in_dim) portfolio tensor.

        Returns:
            (batch, out) encoded representation.
        """
        if x.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected last dim {self.in_dim}, got shape {tuple(x.shape)}"
            )
        return self.fc2(self.act(self.fc1(x)))


class PortfolioEncoderStack(nn.Module):
    """4 parallel portfolio encoders (B_pre, K_pre, R_t, S_t).

    Each branch is an independent PortfolioEncoder with its own parameters.
    Per Gemini R9: providing full N-dim portfolios to encoders (rather than
    lower-dim summaries like duration) and using dedicated FC layers per
    portfolio "have worked best in our experiments" (paper §3.2).

    Args:
        b_dim: B_pre input dim (default 6).
        k_dim: K_pre input dim (default 6).
        r_dim: R_t input dim (default 180).
        s_dim: S_t input dim (default 2).
        hidden: hidden width for all encoders.
        out: output encoding dim for all encoders.

    Forward:
        Inputs: 4 tensors (B_pre, K_pre, R_t, S_t), each (batch, in_dim).
        Outputs: 4 tensors, each (batch, out). Returns as a tuple
                 (enc_B, enc_K, enc_R, enc_S).
    """

    def __init__(
        self,
        b_dim: int = DEFAULT_B_DIM,
        k_dim: int = DEFAULT_K_DIM,
        r_dim: int = DEFAULT_R_DIM,
        s_dim: int = DEFAULT_S_DIM,
        hidden: int = DEFAULT_HIDDEN,
        out: int = DEFAULT_ENCODING,
    ):
        super().__init__()
        self.b_enc = PortfolioEncoder(b_dim, hidden, out)
        self.k_enc = PortfolioEncoder(k_dim, hidden, out)
        self.r_enc = PortfolioEncoder(r_dim, hidden, out)
        self.s_enc = PortfolioEncoder(s_dim, hidden, out)
        self.out = out

    def forward(
        self,
        b_pre: torch.Tensor,
        k_pre: torch.Tensor,
        r_t: torch.Tensor,
        s_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode all 4 portfolios in parallel.

        Per Gemini R36v2 P1 (2026-08-18): paper §3.2 line 1278 明确说
        "Simply dividing the portfolio positions by a factor of 100
        works best in our experiments". 我们之前没做这个 /100 scaling,
        raw mCHF 输入导致 fc1 输出值域 ~[-10, +10], 配合 R36 移除的
        tanh bound 会让 ep1 数值爆炸. 这里统一除以 100 让 portfolio
        encoder 输入归一化到 ~[0, 1] 量级。

        Returns:
            (enc_B, enc_K, enc_R, enc_S) — each (batch, out).
        """
        # R36v2 P1: portfolio /100 scaling (paper §3.2 line 1278)
        b_scaled = b_pre / 100.0
        k_scaled = k_pre / 100.0
        r_scaled = r_t / 100.0
        s_scaled = s_t / 100.0
        return (
            self.b_enc(b_scaled),
            self.k_enc(k_scaled),
            self.r_enc(r_scaled),
            self.s_enc(s_scaled),
        )

    def output_dim(self) -> int:
        """Sum of output dims across 4 encoders (for state_builder)."""
        return 4 * self.out
