"""Synthetic data generation for experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..core.convolution import convolve_same
from ..core.interference import PiecewiseConstantBasis
from ..core.renewal import simulate_renewal_trajectory
from ..core.types import ArrayFloat, ArrayInt, VirusPair
from ..observation.multinomial import MultinomialObservationModel
from ..utils.random import SeedManager


@dataclass(frozen=True, slots=True)
class SyntheticScenario:
    """Specification for a synthetic experiment."""
    
    name: str
    n_seasons: int
    n_regions: int
    n_viruses: int = 3
    
    r_base: ArrayFloat | None = None
    seasonal_amplitude: float = 0.3
    seasonal_phase_shifts: ArrayFloat | None = None
    
    theta_by_pair: dict[VirusPair, ArrayFloat] | None = None
    
    observation_model: Literal["multinomial", "multinomial+tnd"] = "multinomial"
    tests_per_week: int = 10_000
    
    care_seeking_shocks: ArrayFloat | None = None
    panel_change_times: list[int] | None = None
    panel_change_effects: ArrayFloat | None = None
    severity_change_time: int | None = None
    severity_change_factor: float = 1.0
    
    region_r_scale: ArrayFloat | None = None
    
    seed: int = 42
    
    def t_max(self) -> int:
        return int(self.n_seasons * 52)


@dataclass(frozen=True, slots=True)
class SyntheticDataset:
    """Complete synthetic ground truth + observations."""
    
    scenario: SyntheticScenario
    weeks: ArrayInt
    
    true_incidence: ArrayFloat
    true_r_t: ArrayFloat
    true_theta_by_pair: dict[VirusPair, ArrayFloat]
    
    y: ArrayInt
    n: ArrayInt
    
    true_lambda_v: ArrayFloat
    true_q_v: ArrayFloat


def generate_r_t_trajectories(
    *,
    scenario: SyntheticScenario,
    rng: np.random.Generator,
) -> ArrayFloat:
    """Generate R_t trajectories with seasonality."""
    t_max = scenario.t_max()
    v = scenario.n_viruses
    r = scenario.n_regions
    
    if scenario.r_base is None:
        r_base = np.array([1.1, 1.15, 1.2][:v], dtype=float)
    else:
        r_base = np.asarray(scenario.r_base, dtype=float)
    
    if scenario.seasonal_phase_shifts is None:
        phase_shifts = np.zeros(v, dtype=float)
    else:
        phase_shifts = np.asarray(scenario.seasonal_phase_shifts, dtype=float)
    
    if scenario.region_r_scale is None:
        region_scale = np.ones(r, dtype=float)
    else:
        region_scale = np.asarray(scenario.region_r_scale, dtype=float)
    
    t = np.arange(t_max, dtype=float)
    r_t = np.zeros((r, v, t_max), dtype=float)
    
    for reg in range(r):
        for vi in range(v):
            seasonal = scenario.seasonal_amplitude * np.sin(
                2.0 * np.pi * (t - phase_shifts[vi]) / 52.0
            )
            r_t[reg, vi, :] = region_scale[reg] * r_base[vi] * np.exp(seasonal)
    
    r_t *= np.exp(rng.normal(0, 0.02, size=r_t.shape))
    
    return r_t


def generate_observations(
    *,
    incidence: ArrayFloat,
    scenario: SyntheticScenario,
    delay_pmfs: list[ArrayFloat],
    rng: np.random.Generator,
) -> tuple[ArrayInt, ArrayInt, ArrayFloat, ArrayFloat]:
    """Generate observations from incidence."""
    r, v, t_max = incidence.shape
    
    lambda_v = np.array([0.001, 0.0008, 0.0012][:v], dtype=float)
    q_v = np.ones((v, t_max), dtype=float)
    
    if scenario.panel_change_times is not None and scenario.panel_change_effects is not None:
        for i, t_change in enumerate(scenario.panel_change_times):
            if t_change < t_max:
                effect = scenario.panel_change_effects[:, i]
                q_v[:, t_change:] *= np.exp(effect[:, None])
    
    convolved = np.zeros_like(incidence)
    for reg in range(r):
        for vi in range(v):
            convolved[reg, vi, :] = convolve_same(
                incidence[reg, vi, :], 
                delay_pmfs[vi],
                method="auto"
            )
    
    obs_model = MultinomialObservationModel(delay_pmfs=delay_pmfs)
    
    n = np.full((r, t_max), scenario.tests_per_week, dtype=int)
    
    if scenario.care_seeking_shocks is not None:
        shocks = np.asarray(scenario.care_seeking_shocks, dtype=float)
        n = (n * shocks[None, :]).astype(int)
        n = np.maximum(n, 100)
    
    y = np.zeros((r, v, t_max), dtype=int)
    
    for reg in range(r):
        unnorm = q_v * lambda_v[:, None] * convolved[reg]
        denom = unnorm.sum(axis=0, keepdims=True) + 1e-12
        pi = unnorm / denom
        
        pi_sum = pi.sum(axis=0)
        pi = pi / np.maximum(pi_sum, 1.0)[None, :]
        
        for ti in range(t_max):
            p_neg = max(0.0, 1.0 - pi[:, ti].sum())
            probs = np.concatenate([pi[:, ti], [p_neg]])
            probs = probs / probs.sum()
            
            counts = rng.multinomial(n[reg, ti], probs)
            y[reg, :, ti] = counts[:v]
    
    return y, n, lambda_v, q_v


def generate_synthetic_data(
    *,
    scenario: SyntheticScenario,
    basis: PiecewiseConstantBasis,
    generation_pmfs: list[ArrayFloat],
    delay_pmfs: list[ArrayFloat],
) -> SyntheticDataset:
    """Generate complete synthetic dataset."""
    seed_mgr = SeedManager(master_seed=scenario.seed)
    rng_dynamics = seed_mgr.get_rng("dynamics")
    rng_obs = seed_mgr.get_rng("observations")
    
    t_max = scenario.t_max()
    v = scenario.n_viruses
    r = scenario.n_regions
    
    r_t = generate_r_t_trajectories(scenario=scenario, rng=rng_dynamics)
    
    if scenario.theta_by_pair is None:
        theta_by_pair: dict[VirusPair, ArrayFloat] = {}
    else:
        theta_by_pair = dict(scenario.theta_by_pair)
    
    l_phi = max(end for _, end in basis.lag_windows)
    basis_matrix = basis.design_matrix(max_lag=l_phi - 1)
    
    l_init = max(max(p.size for p in generation_pmfs), l_phi)
    true_incidence = np.zeros((r, v, t_max), dtype=float)
    
    for reg in range(r):
        i_init = rng_dynamics.gamma(shape=2.0, scale=5.0, size=(v, l_init))
        
        true_incidence[reg] = simulate_renewal_trajectory(
            t_max=t_max,
            r_t=r_t[reg],
            gen_pmfs=generation_pmfs,
            theta_by_pair=theta_by_pair,
            basis_matrix=basis_matrix,
            i_init=i_init,
            seed=seed_mgr.seed_for("renewal", str(reg)),
            stochastic=False,
        )
    
    y, n, lambda_v, q_v = generate_observations(
        incidence=true_incidence,
        scenario=scenario,
        delay_pmfs=delay_pmfs,
        rng=rng_obs,
    )
    
    return SyntheticDataset(
        scenario=scenario,
        weeks=np.arange(t_max, dtype=int),
        true_incidence=true_incidence,
        true_r_t=r_t,
        true_theta_by_pair=theta_by_pair,
        y=y,
        n=n,
        true_lambda_v=lambda_v,
        true_q_v=q_v,
    )


def get_e1_scenario(
    interference_strength: float = 0.05,
    n_seasons: int = 5,
) -> SyntheticScenario:
    """E1: Interference recovery."""
    return SyntheticScenario(
        name=f"e1_recovery_str{interference_strength}",
        n_seasons=n_seasons,
        n_regions=10,
        n_viruses=2,
        theta_by_pair={
            (0, 1): np.array([interference_strength, interference_strength * 0.6, 0.0, 0.0], dtype=float),
            (1, 0): np.array([interference_strength * 0.5, interference_strength * 0.3, 0.0, 0.0], dtype=float),
        },
        seasonal_phase_shifts=np.array([0.0, 4.0], dtype=float),
        observation_model="multinomial",
        seed=42,
    )


def get_e3_scenario(
    shared_seasonality: float = 0.5,
    n_seasons: int = 5,
) -> SyntheticScenario:
    """E3: Common driver confounding (no true interference)."""
    return SyntheticScenario(
        name=f"e3_confounding_seas{shared_seasonality}",
        n_seasons=n_seasons,
        n_regions=10,
        n_viruses=2,
        theta_by_pair={},
        seasonal_amplitude=shared_seasonality,
        seasonal_phase_shifts=np.array([0.0, 2.0], dtype=float),
        observation_model="multinomial",
        seed=42,
    )


def get_e5_scenario(
    use_tnd: bool = True,
    n_seasons: int = 5,
) -> SyntheticScenario:
    """E5: TND vs non-TND comparison."""
    return SyntheticScenario(
        name=f"e5_tnd_{use_tnd}",
        n_seasons=n_seasons,
        n_regions=10,
        n_viruses=3,
        theta_by_pair={
            (0, 1): np.array([0.05, 0.03, 0.01, 0.0], dtype=float),
            (1, 0): np.array([0.03, 0.02, 0.0, 0.0], dtype=float),
        },
        observation_model="multinomial+tnd" if use_tnd else "multinomial",
        care_seeking_shocks=None,
        seed=42,
    )
