"""Multi-pathogen renewal dynamics with multiplicative interference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .interference import build_phi_profiles
from .types import ArrayFloat


@dataclass(frozen=True, slots=True)
class RenewalRuntimeConfig:
    """Runtime toggles for numerical stability."""
    clip_R_max: float | None = 10.0
    clip_interference_sum_max: float | None = 50.0
    eps: float = 1e-12


def compute_renewal_dynamics(
    *,
    t_max: int,
    r_t: ArrayFloat,
    gen_pmfs: list[ArrayFloat],
    theta_by_pair: dict[tuple[int, int], ArrayFloat],
    basis_matrix: ArrayFloat,
    i_init: ArrayFloat,
    runtime: RenewalRuntimeConfig | None = None,
) -> ArrayFloat:
    """
    Compute latent incidence trajectories I_v(t) via renewal equation.
    
    I_v(t) = R_v(t) * Λ_v(t) * exp(-Σ_{u≠v} Σ_ℓ φ_{u→v}(ℓ) I_u(t-ℓ))
    
    where Λ_v(t) = Σ_τ g_v(τ) I_v(t-τ) is the infectious pressure.
    """
    if runtime is None:
        runtime = RenewalRuntimeConfig()

    r_t = np.asarray(r_t, dtype=float)
    i_init = np.asarray(i_init, dtype=float)

    v, t = r_t.shape
    if t != t_max:
        raise ValueError(f"r_t second dim {t} must equal t_max={t_max}.")

    l_phi, k = basis_matrix.shape
    l_init = i_init.shape[1]
    max_lg = max(int(p.shape[0]) for p in gen_pmfs)

    if l_init < max(max_lg, l_phi):
        raise ValueError("i_init history too short: need L_init >= max(L_g, L_phi).")

    phi = build_phi_profiles(n_viruses=v, theta_by_pair=theta_by_pair, basis_matrix=basis_matrix)

    i_full = np.zeros((v, t_max + l_init), dtype=float)
    i_full[:, :l_init] = i_init

    for t_idx in range(l_init, t_max + l_init):
        t_model = t_idx - l_init
        r_now = r_t[:, t_model]

        if runtime.clip_R_max is not None:
            r_now = np.clip(r_now, 0.0, runtime.clip_R_max)

        for v_idx in range(v):
            g = np.asarray(gen_pmfs[v_idx], dtype=float)
            l_g = g.shape[0]
            window = i_full[v_idx, t_idx - l_g : t_idx][::-1]
            lambda_intrinsic = float(np.dot(g, window))

            interaction_sum = 0.0
            if l_phi > 0:
                for u_idx in range(v):
                    if u_idx == v_idx:
                        continue
                    phi_uv = phi[u_idx, v_idx, :]
                    inc_uv = i_full[u_idx, t_idx - l_phi : t_idx][::-1]
                    interaction_sum += float(np.dot(phi_uv, inc_uv))

            if runtime.clip_interference_sum_max is not None:
                interaction_sum = float(
                    np.clip(interaction_sum, -runtime.clip_interference_sum_max, runtime.clip_interference_sum_max)
                )

            interference_mult = float(np.exp(-interaction_sum))
            i_full[v_idx, t_idx] = r_now[v_idx] * lambda_intrinsic * interference_mult

            if i_full[v_idx, t_idx] < 0:
                i_full[v_idx, t_idx] = 0.0

    return i_full[:, l_init:]


def simulate_renewal_trajectory(
    *,
    t_max: int,
    r_t: ArrayFloat,
    gen_pmfs: list[ArrayFloat],
    theta_by_pair: dict[tuple[int, int], ArrayFloat],
    basis_matrix: ArrayFloat,
    i_init: ArrayFloat,
    seed: int | None = None,
    stochastic: bool = False,
) -> ArrayFloat:
    """Simulate renewal dynamics with optional Poisson noise."""
    i = compute_renewal_dynamics(
        t_max=t_max,
        r_t=r_t,
        gen_pmfs=gen_pmfs,
        theta_by_pair=theta_by_pair,
        basis_matrix=basis_matrix,
        i_init=i_init,
    )

    if not stochastic:
        return i

    rng = np.random.default_rng(seed)
    return rng.poisson(lam=np.clip(i, 0.0, None)).astype(float)
