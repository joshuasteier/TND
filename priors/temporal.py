"""Temporal priors for latent trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.types import ArrayFloat


@dataclass(frozen=True, slots=True)
class GaussianRandomWalkPrior:
    """Random-walk prior: x(t)-x(t-1) ~ Normal(0, σ²)."""

    innovation_std: float

    def log_prior_density(self, *, x: ArrayFloat) -> float:
        """Compute RW(1) log density."""
        x = np.asarray(x, dtype=float)
        diffs = np.diff(x)
        sigma2 = float(self.innovation_std**2)
        return float(-0.5 * np.sum(diffs**2) / sigma2 - 0.5 * diffs.size * np.log(2.0 * np.pi * sigma2))

    def sample(self, *, t_max: int, seed: int, x0: float = 0.0) -> ArrayFloat:
        """Sample from the prior."""
        rng = np.random.default_rng(seed)
        eps = rng.normal(loc=0.0, scale=self.innovation_std, size=t_max - 1)
        x = np.empty(t_max, dtype=float)
        x[0] = x0
        x[1:] = x0 + np.cumsum(eps)
        return x
