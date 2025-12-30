"""TND-inspired log-ratio likelihood component."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..core.types import ArrayFloat, ArrayInt


@dataclass(frozen=True, slots=True)
class TNDRatioObservation:
    """Gaussian penalty on log-ratio mismatch between model and observed."""

    noise_scale: float = 0.1
    reference_strategy: Literal["sum_others", "specific_virus"] = "sum_others"
    reference_virus: int | None = None
    pseudocount: float = 0.5
    eps: float = 1e-12

    def predicted_log_ratio(self, *, pi: ArrayFloat, target_virus: int) -> ArrayFloat:
        """Compute log(π_v / ref)."""
        pi = np.asarray(pi, dtype=float)

        num = pi[target_virus]
        if self.reference_strategy == "sum_others":
            den = pi.sum(axis=0) - pi[target_virus]
        else:
            if self.reference_virus is None:
                raise ValueError("reference_virus required for specific_virus strategy.")
            den = pi[self.reference_virus]

        return np.log(num + self.eps) - np.log(den + self.eps)

    def empirical_log_ratio(self, *, y: ArrayInt, target_virus: int) -> ArrayFloat:
        """Compute log((Y_v+c)/(Σ_{u≠v}Y_u+c))."""
        y = np.asarray(y, dtype=float)
        y = y + self.pseudocount
        num = y[target_virus]
        den = y.sum(axis=0) - y[target_virus]
        return np.log(num + self.eps) - np.log(den + self.eps)

    def log_likelihood(self, *, y: ArrayInt, pi: ArrayFloat, target_virus: int) -> float:
        """Gaussian log-likelihood for the ratio residual."""
        pred = self.predicted_log_ratio(pi=pi, target_virus=target_virus)
        obs = self.empirical_log_ratio(y=y, target_virus=target_virus)
        resid = obs - pred

        sigma2 = float(self.noise_scale**2)
        ll = -0.5 * float(np.sum(resid**2) / sigma2)
        ll -= 0.5 * resid.size * float(np.log(2.0 * np.pi * sigma2))
        return ll
