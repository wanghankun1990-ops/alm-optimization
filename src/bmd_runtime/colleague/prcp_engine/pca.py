"""Yield curve PCA wrapper (Sub-Project 3a, paper §3.2.1.1).

Implements the 3-dim PCA projection of the high-dimensional yield curve
as an input feature for the AFA policy network.

Paper §3.2.1.1 (line 1228):
    "By being the only source of randomness in the model, the currently
    prevailing yield curve Yt is an important input feature. To reduce
    input dimensionality, we use PCA to project the high-dimensional
    yield curve into R3. The low-dimensional representation of the yield
    curve is then used as an input feature. The PCA is performed before
    training on a subset of yield curves from the training data set."

The PCA is **pre-fitted and frozen** — no gradient updates during training
(per Gemini R9: "Yield PCA 由于是离签预拟合，无需隐藏层").

Differentiable: PCA is a linear transform (mean-center + matmul with
components), so the projection is differentiable w.r.t. the input yield
curve. The PCA parameters themselves (mean, components) are NOT trainable.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

try:
    from sklearn.decomposition import PCA
except ImportError:  # The Python 3.8 deployment runtime uses NumPy/Torch only.
    PCA = None


class YieldPCA(nn.Module):
    """Pre-fitted, frozen PCA wrapper for yield curve encoding.

    Reduces a (n_scen, n_maturities) yield curve to (n_scen, 3) PCA
    components. The PCA is fit on a holdout set of yield curves before
    training (per paper §3.2.1.1: "before training on a subset of yield
    curves from the training data set").

    Args:
        n_components: number of PCA components (default 3, per paper).
        mean_: optional pre-fitted mean (n_maturities,). If None, fit() must
               be called before forward.
        components_: optional pre-fitted components (n_components, n_maturities).

    Usage:
        >>> pca = YieldPCA(n_components=3)
        >>> pca.fit(training_yields)  # (n_samples, 6) historical yields
        >>> encoded = pca(test_yields)  # (batch, 3) PCA projection
    """

    def __init__(
        self,
        n_components: int = 3,
        mean_: torch.Tensor | None = None,
        components_: torch.Tensor | None = None,
    ):
        super().__init__()
        if n_components < 1:
            raise ValueError(f"n_components must be ≥ 1, got {n_components}")
        self.n_components = n_components
        # Buffers are NOT parameters (not updated by gradient descent)
        # but ARE part of state_dict (saved/loaded with model).
        self.register_buffer(
            "mean_",
            mean_ if mean_ is not None else torch.zeros(0),
        )
        self.register_buffer(
            "components_",
            components_ if components_ is not None else torch.zeros(0),
        )
        self._fitted = mean_ is not None and components_ is not None

    @torch.no_grad()
    def fit(self, yields: torch.Tensor | np.ndarray) -> "YieldPCA":
        """Fit PCA on a (n_samples, n_maturities) yield curve dataset.

        Args:
            yields: (n_samples, n_maturities) historical yield curves.

        Returns:
            self (for chaining).
        """
        if isinstance(yields, torch.Tensor):
            yields_np = yields.detach().cpu().numpy()
        else:
            yields_np = np.asarray(yields)
        if yields_np.ndim != 2:
            raise ValueError(
                f"yields must be 2D (n_samples, n_maturities), "
                f"got shape {yields_np.shape}"
            )
        n_samples, n_maturities = yields_np.shape
        if n_samples < self.n_components + 1:
            raise ValueError(
                f"Need ≥ n_components + 1 = {self.n_components + 1} samples "
                f"to fit PCA, got {n_samples}"
            )
        if PCA is not None:
            sklearn_pca = PCA(n_components=self.n_components)
            sklearn_pca.fit(yields_np)
            mean = sklearn_pca.mean_
            components = sklearn_pca.components_
            explained_variance_ratio = sklearn_pca.explained_variance_ratio_
        else:
            # Full SVD is an equivalent deterministic PCA fit and avoids
            # requiring scikit-learn in the pinned Python 3.8/Torch 1.8.1
            # training runtime. Component signs are arbitrary; the saved PCA
            # buffers keep training and inference on the same basis.
            mean = yields_np.mean(axis=0)
            centered = yields_np - mean
            _, singular_values, right_vectors = np.linalg.svd(
                centered, full_matrices=False
            )
            components = right_vectors[:self.n_components]
            explained = singular_values ** 2 / max(n_samples - 1, 1)
            total_variance = np.var(yields_np, axis=0, ddof=1).sum()
            explained_variance_ratio = explained[:self.n_components] / max(
                total_variance, np.finfo(yields_np.dtype).tiny
            )
        # Store as torch buffers (frozen, not trainable)
        # C2v6 (2026-08-20): Match buffer device to model device (cuda support)
        fit_device = self.mean_.device
        self.register_buffer(
            "mean_",
            torch.tensor(mean, dtype=torch.float32,
                         device=fit_device),
        )
        self.register_buffer(
            "components_",
            torch.tensor(components, dtype=torch.float32,
                         device=fit_device),
        )
        # R31 (2026-08-16): save explained variance ratio for diagnostic.
        self.register_buffer(
            "_explained_variance_ratio",
            torch.tensor(
                explained_variance_ratio, dtype=torch.float32,
            ),
        )
        self._fitted = True
        return self

    def forward(self, yields: torch.Tensor) -> torch.Tensor:
        """Project yield curves to PCA space.

        Args:
            yields: (batch, n_maturities) yield curves.

        Returns:
            (batch, n_components) PCA projections.
        """
        if not self._fitted:
            raise RuntimeError(
                "YieldPCA not fitted. Call .fit(yields) before forward."
            )
        if yields.ndim != 2:
            raise ValueError(
                f"yields must be 2D, got shape {tuple(yields.shape)}"
            )
        # Center and project: (batch, n_mat) @ (n_mat, n_comp) → (batch, n_comp)
        centered = yields - self.mean_
        return centered @ self.components_.T

    def explained_variance_ratio(self) -> torch.Tensor | None:
        """Return explained variance ratio per component (R31: real value).

        Returns:
            (n_components,) tensor with variance ratio per component, or
            None if fit via pre-set buffers (no sklearn fitted).
        """
        if hasattr(self, "_explained_variance_ratio"):
            return self._explained_variance_ratio
        return None

    def extra_repr(self) -> str:
        return (
            f"n_components={self.n_components}, "
            f"fitted={self._fitted}, "
            f"mean_shape={tuple(self.mean_.shape)}, "
            f"components_shape={tuple(self.components_.shape)}"
        )
