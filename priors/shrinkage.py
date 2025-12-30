"""Shrinkage priors for interference coefficients."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.types import ArrayFloat


@dataclass(frozen=True, slots=True)
class HorseshoePrior:
    """
    Horseshoe prior for sparse interference coefficients.
    
    θ_k | τ, λ_k ~ Normal(0, τ² λ_k²)
    λ_k ~ HalfCauchy(1)
    τ ~ HalfCauchy(τ_0)
    """

    tau_0: float
    n_params: int
    slab_scale: float | None = None

    def log_prior_density(
        self,
        *,
        theta: ArrayFloat,
        tau: float,
        local_scales: ArrayFloat,
    ) -> float:
        """Compute log p(θ | τ, λ) (Gaussian conditional)."""
        theta = np.asarray(theta, dtype=float)
        local_scales = np.asarray(local_scales, dtype=float)
        if theta.shape != (self.n_params,) or local_scales.shape != (self.n_params,):
            raise ValueError("theta/local_scales shape mismatch with n_params.")

        var = (tau**2) * (local_scales**2)
        ll_theta = -0.5 * float(np.sum(theta**2 / (var + 1e-12)))
        ll_theta -= 0.5 * float(np.sum(np.log(2.0 * np.pi * (var + 1e-12))))
        return ll_theta

    @staticmethod
    def calibrate_tau0(
        *,
        typical_incidence: float,
        max_multiplier: float = 2.0,
        n_lags: int = 12,
        n_pairs: int = 6,
    ) -> float:
        """
        Calibrate τ_0 to match expected scale of multiplicative interference.
        
        Sets τ_0 so typical interference effects are on order of log(max_multiplier).
        """
        if typical_incidence <= 0:
            raise ValueError("typical_incidence must be positive.")
        target = float(np.log(max_multiplier))
        return float(target / (np.sqrt(n_lags * n_pairs) * typical_incidence))
