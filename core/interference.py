"""Interference kernel representations and basis expansions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .types import ArrayFloat, ArrayInt


@dataclass(frozen=True, slots=True)
class PiecewiseConstantBasis:
    """Piecewise-constant basis on integer lags with half-open windows [start, end)."""

    lag_windows: list[tuple[int, int]]

    @property
    def n_basis(self) -> int:
        return len(self.lag_windows)

    def design_matrix(self, max_lag: int) -> ArrayFloat:
        """Return B of shape (max_lag+1, K) such that B[ℓ, k] = 1 if ℓ in window_k."""
        b = np.zeros((max_lag + 1, self.n_basis), dtype=float)
        for k, (a, bnd) in enumerate(self.lag_windows):
            a = max(0, a)
            bnd = min(max_lag + 1, bnd)
            if bnd > a:
                b[a:bnd, k] = 1.0
        return b

    def active_index(self, lag: int) -> int | None:
        """Return index k such that lag in window_k, else None."""
        for k, (a, bnd) in enumerate(self.lag_windows):
            if a <= lag < bnd:
                return k
        return None


@dataclass(frozen=True, slots=True)
class BasisInterferenceKernel:
    """Basis-parameterized interference kernel for a directed pair u→v."""

    basis: PiecewiseConstantBasis
    coefficients: ArrayFloat  # shape (K,)
    source_virus: int
    target_virus: int

    def to_dense_profile(self, max_lag: int) -> ArrayFloat:
        """Compute dense φ(ℓ) for ℓ=0..max_lag."""
        b = self.basis.design_matrix(max_lag)
        return (b @ np.asarray(self.coefficients, dtype=float)).astype(float, copy=False)

    def evaluate(self, lags: ArrayInt) -> ArrayFloat:
        """Evaluate φ at requested integer lags."""
        lags = np.asarray(lags, dtype=int)
        max_lag = int(lags.max()) if lags.size else 0
        dense = self.to_dense_profile(max_lag=max_lag)
        out = np.zeros_like(lags, dtype=float)
        in_range = (lags >= 0) & (lags <= max_lag)
        out[in_range] = dense[lags[in_range]]
        return out

    def max_lag(self) -> int:
        """Maximum lag implied by the basis."""
        return max(end for _, end in self.basis.lag_windows) - 1

    def integrated_effect(self, incidence_history: ArrayFloat) -> float:
        """Compute Σ_{ℓ=0}^{L-1} φ(ℓ) · I(t-ℓ)."""
        inc = np.asarray(incidence_history, dtype=float)
        max_lag = inc.shape[0] - 1
        phi = self.to_dense_profile(max_lag=max_lag)
        return float(np.dot(phi, inc))


def create_standard_basis(
    lag_windows: list[tuple[int, int]] | None = None,
) -> PiecewiseConstantBasis:
    """Default windows: [(0,2), (2,6), (6,12), (12,24)]."""
    if lag_windows is None:
        lag_windows = [(0, 2), (2, 6), (6, 12), (12, 24)]
    return PiecewiseConstantBasis(lag_windows=list(lag_windows))


def build_phi_profiles(
    *,
    n_viruses: int,
    theta_by_pair: dict[tuple[int, int], ArrayFloat],
    basis_matrix: ArrayFloat,
) -> ArrayFloat:
    """
    Precompute dense φ_{u→v}(ℓ) for all pairs as a tensor.
    
    Returns phi of shape (V, V, L_phi) with phi[u, v, :] defined for u!=v.
    """
    l_phi, k = basis_matrix.shape
    phi = np.zeros((n_viruses, n_viruses, l_phi), dtype=float)
    for (u, v), theta in theta_by_pair.items():
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (k,):
            raise ValueError(f"Theta for pair {(u, v)} must have shape {(k,)}.")
        phi[u, v, :] = basis_matrix @ theta
    return phi
