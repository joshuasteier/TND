"""R_t decomposition model with seasonal and covariate components."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import ArrayFloat


@dataclass(frozen=True, slots=True)
class HarmonicSeasonalBasis:
    """Fourier basis with n_harmonics sin/cos pairs."""

    n_harmonics: int
    period: int = 52

    @property
    def n_basis(self) -> int:
        return 2 * self.n_harmonics

    def design_matrix(self, t_max: int) -> ArrayFloat:
        """Return X_season of shape (T, 2H): [sin(2πht/P), cos(2πht/P)]."""
        t = np.arange(t_max, dtype=float)
        cols: list[ArrayFloat] = []
        for h in range(1, self.n_harmonics + 1):
            omega = 2.0 * np.pi * h / float(self.period)
            cols.append(np.sin(omega * t))
            cols.append(np.cos(omega * t))
        return np.vstack(cols).T.astype(float, copy=False)


@dataclass(frozen=True, slots=True)
class TransmissibilityDecomposition:
    """Computes log R trajectories: log R_v(t) = μ_v + S(t) + δ_v(t) + β_v'Z(t)."""

    n_viruses: int
    t_max: int
    seasonal_basis: HarmonicSeasonalBasis
    covariate_dim: int = 0

    def compute_log_r(
        self,
        *,
        mu: ArrayFloat,
        seasonal_coef: ArrayFloat,
        delta: ArrayFloat,
        beta: ArrayFloat | None = None,
        covariates: ArrayFloat | None = None,
    ) -> ArrayFloat:
        """Compute log R_v(t) for all viruses and times."""
        mu = np.asarray(mu, dtype=float)
        seasonal_coef = np.asarray(seasonal_coef, dtype=float)
        delta = np.asarray(delta, dtype=float)

        if mu.shape != (self.n_viruses,):
            raise ValueError("mu must have shape (V,).")
        if delta.shape != (self.n_viruses, self.t_max):
            raise ValueError("delta must have shape (V,T).")

        x_season = self.seasonal_basis.design_matrix(self.t_max)
        if seasonal_coef.shape != (x_season.shape[1],):
            raise ValueError("seasonal_coef has wrong length.")

        season = x_season @ seasonal_coef
        log_r = mu[:, None] + season[None, :] + delta

        if self.covariate_dim > 0:
            if beta is None or covariates is None:
                raise ValueError("beta and covariates required when covariate_dim>0.")
            beta = np.asarray(beta, dtype=float)
            covariates = np.asarray(covariates, dtype=float)
            if beta.shape != (self.n_viruses, self.covariate_dim):
                raise ValueError("beta must have shape (V,P).")
            if covariates.shape != (self.t_max, self.covariate_dim):
                raise ValueError("covariates must have shape (T,P).")
            log_r = log_r + beta @ covariates.T

        return log_r

    def compute_r(self, **kwargs) -> ArrayFloat:
        """Exponentiate log R."""
        return np.exp(self.compute_log_r(**kwargs))
