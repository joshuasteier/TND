"""Full TND-MultiRenewal model combining renewal dynamics, interference, and observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.convolution import convolve_same
from ..core.interference import PiecewiseConstantBasis, build_phi_profiles
from ..core.renewal import compute_renewal_dynamics, RenewalRuntimeConfig
from ..core.transmissibility import TransmissibilityDecomposition
from ..core.types import ArrayFloat, ArrayInt, VirusConfig, VirusPair
from ..data.schemas import SurveillanceData
from ..observation.multinomial import MultinomialObservationModel
from ..observation.tnd_ratio import TNDRatioObservation
from ..priors.shrinkage import HorseshoePrior
from ..priors.temporal import GaussianRandomWalkPrior


@dataclass
class ModelParameters:
    """Container for all model parameters."""
    
    # Transmissibility components
    mu: ArrayFloat  # (V,) virus-specific intercepts
    seasonal_coef: ArrayFloat  # (B,) shared seasonal
    delta: ArrayFloat  # (V, T) virus-specific deviations
    beta: ArrayFloat | None  # (V, P) covariate coefficients
    
    # Interference
    theta: dict[VirusPair, ArrayFloat]  # (u,v) -> (K,) basis coefficients
    
    # Observation
    lambda_v: ArrayFloat  # (V,) scaling factors
    log_q_v: ArrayFloat  # (V,) or (V, T) log assay sensitivity
    
    # Horseshoe hyperparameters
    tau: float | None = None
    local_scales: ArrayFloat | None = None
    
    def n_interference_params(self) -> int:
        return sum(arr.size for arr in self.theta.values())
    
    def theta_flat(self, pair_order: list[VirusPair]) -> ArrayFloat:
        return np.concatenate([self.theta[p] for p in pair_order])
    
    @staticmethod
    def theta_from_flat(
        flat: ArrayFloat, 
        pair_order: list[VirusPair], 
        n_basis: int
    ) -> dict[VirusPair, ArrayFloat]:
        theta = {}
        idx = 0
        for p in pair_order:
            theta[p] = flat[idx:idx + n_basis].copy()
            idx += n_basis
        return theta
    
    def to_flat_vector(self, pair_order: list[VirusPair]) -> ArrayFloat:
        parts = [
            self.mu.ravel(),
            self.seasonal_coef.ravel(),
            self.delta.ravel(),
            self.theta_flat(pair_order),
            self.lambda_v.ravel(),
            self.log_q_v.ravel(),
        ]
        if self.beta is not None:
            parts.insert(3, self.beta.ravel())
        return np.concatenate(parts)


@dataclass
class TNDMultiRenewalModel:
    """
    Complete multi-pathogen renewal model with interference.
    
    Supports:
    - log_prior(params): Prior log-densities
    - log_likelihood(params, data): Observation log-likelihood  
    - log_joint(params, data): Prior + likelihood
    - simulate(params): Generate synthetic observations
    """
    
    virus_configs: list[VirusConfig]
    interference_basis: PiecewiseConstantBasis
    transmissibility: TransmissibilityDecomposition
    obs_model: MultinomialObservationModel
    tnd_component: TNDRatioObservation | None
    interference_prior: HorseshoePrior
    delta_prior: GaussianRandomWalkPrior
    tnd_weight: float = 1.0
    
    def __post_init__(self) -> None:
        self._validate()
    
    def _validate(self) -> None:
        n_v = len(self.virus_configs)
        if self.transmissibility.n_viruses != n_v:
            raise ValueError("Virus count mismatch between configs and transmissibility.")
    
    @property
    def n_viruses(self) -> int:
        return len(self.virus_configs)
    
    @property
    def n_basis(self) -> int:
        return self.interference_basis.n_basis
    
    @property
    def pair_order(self) -> list[VirusPair]:
        pairs = []
        for u in range(self.n_viruses):
            for v in range(self.n_viruses):
                if u != v:
                    pairs.append((u, v))
        return pairs
    
    def generation_pmfs(self) -> list[ArrayFloat]:
        return [vc.generation_pmf for vc in self.virus_configs]
    
    def delay_pmfs(self) -> list[ArrayFloat]:
        return [vc.delay_pmf for vc in self.virus_configs]
    
    def compute_incidence(
        self, 
        params: ModelParameters,
        i_init: ArrayFloat,
    ) -> ArrayFloat:
        """Compute latent incidence I_v(t) from parameters."""
        r_t = self.transmissibility.compute_r(
            mu=params.mu,
            seasonal_coef=params.seasonal_coef,
            delta=params.delta,
            beta=params.beta,
            covariates=None,
        )
        
        max_lag = max(end for _, end in self.interference_basis.lag_windows) - 1
        basis_matrix = self.interference_basis.design_matrix(max_lag)
        
        incidence = compute_renewal_dynamics(
            t_max=self.transmissibility.t_max,
            r_t=r_t,
            gen_pmfs=self.generation_pmfs(),
            theta_by_pair=params.theta,
            basis_matrix=basis_matrix,
            i_init=i_init,
        )
        
        return incidence
    
    def compute_observation_probs(
        self,
        incidence: ArrayFloat,
        params: ModelParameters,
    ) -> ArrayFloat:
        """Compute observation probabilities π_v(t)."""
        q_v = np.exp(params.log_q_v)
        pi = self.obs_model.compute_pi(
            incidence=incidence,
            lambda_v=params.lambda_v,
            q_v=q_v,
        )
        return pi
    
    def log_prior(self, params: ModelParameters) -> float:
        """Compute log p(θ, δ, ...)."""
        ll = 0.0
        
        # Interference prior
        theta_flat = params.theta_flat(self.pair_order)
        if params.tau is not None and params.local_scales is not None:
            ll += self.interference_prior.log_prior_density(
                theta=theta_flat,
                tau=params.tau,
                local_scales=params.local_scales,
            )
        else:
            tau = self.interference_prior.tau_0
            local_scales = np.ones(theta_flat.size)
            ll += self.interference_prior.log_prior_density(
                theta=theta_flat,
                tau=tau,
                local_scales=local_scales,
            )
        
        # Delta prior
        for v in range(self.n_viruses):
            ll += self.delta_prior.log_prior_density(x=params.delta[v])
        
        # Weakly informative priors
        ll += -0.5 * np.sum(params.mu**2) / 4.0
        ll += -0.5 * np.sum((np.log(params.lambda_v + 1e-8))**2) / 1.0
        ll += -0.5 * np.sum(params.seasonal_coef**2) / 1.0
        
        return float(ll)
    
    def log_likelihood(
        self, 
        params: ModelParameters, 
        data: SurveillanceData,
        i_init: ArrayFloat,
    ) -> float:
        """Compute log p(Y | θ, I)."""
        incidence = self.compute_incidence(params, i_init)
        pi = self.compute_observation_probs(incidence, params)
        
        ll = self.obs_model.log_likelihood(y=data.y, n=data.n, pi=pi)
        
        if self.tnd_component is not None:
            for v in range(self.n_viruses):
                ll += self.tnd_weight * self.tnd_component.log_likelihood(
                    y=data.y, pi=pi, target_virus=v,
                )
        
        return float(ll)
    
    def log_joint(
        self,
        params: ModelParameters,
        data: SurveillanceData,
        i_init: ArrayFloat,
    ) -> float:
        """Compute log p(Y, θ) = log p(Y|θ) + log p(θ)."""
        return self.log_prior(params) + self.log_likelihood(params, data, i_init)
    
    def sample_observations(
        self,
        incidence: ArrayFloat,
        params: ModelParameters,
        n: ArrayInt,
        seed: int,
    ) -> ArrayInt:
        """Sample Y from the observation model."""
        pi = self.compute_observation_probs(incidence, params)
        return self.obs_model.sample(n=n, pi=pi, seed=seed)
    
    def init_params(
        self,
        data: SurveillanceData,
        seed: int,
    ) -> ModelParameters:
        """Initialize parameters for optimization."""
        rng = np.random.default_rng(seed)
        v = self.n_viruses
        t = data.t_max
        
        mu = rng.normal(0.0, 0.1, size=v)
        n_seasonal = self.transmissibility.seasonal_basis.n_basis
        seasonal_coef = rng.normal(0.0, 0.1, size=n_seasonal)
        delta = np.zeros((v, t), dtype=float)
        theta = {p: np.zeros(self.n_basis, dtype=float) for p in self.pair_order}
        
        total_pos = data.y.sum(axis=1).astype(float)
        total_tests = float(data.n.sum())
        lambda_v = (total_pos / total_tests) * v + 0.1
        log_q_v = np.zeros(v, dtype=float)
        
        return ModelParameters(
            mu=mu,
            seasonal_coef=seasonal_coef,
            delta=delta,
            beta=None,
            theta=theta,
            lambda_v=lambda_v,
            log_q_v=log_q_v,
        )
    
    def required_history_length(self) -> int:
        max_gen = max(vc.generation_pmf.size for vc in self.virus_configs)
        max_phi = max(end for _, end in self.interference_basis.lag_windows)
        return max(max_gen, max_phi)
