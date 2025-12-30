"""MAP estimation with numerical stability improvements."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.optimize import minimize

from ..core.types import ArrayFloat
from ..data.schemas import SurveillanceData
from ..models.full_model import ModelParameters, TNDMultiRenewalModel
from .base import InferenceResult


@dataclass(frozen=True, slots=True)
class MAPConfig:
    """Configuration for MAP estimation."""
    
    max_iterations: int = 1000
    tolerance: float = 1e-6
    method: str = "L-BFGS-B"
    n_restarts: int = 3
    verbose: bool = False
    
    mu_bounds: tuple[float, float] = (-1.5, 1.5)
    seasonal_bounds: tuple[float, float] = (-1.0, 1.0)
    delta_bounds: tuple[float, float] = (-1.0, 1.0)
    theta_bounds: tuple[float, float] = (-0.3, 0.3)
    log_lambda_bounds: tuple[float, float] = (-5.0, 2.0)
    log_q_bounds: tuple[float, float] = (-2.0, 2.0)


@dataclass(frozen=True, slots=True)
class MAPResult:
    """Results from MAP estimation."""
    
    params: ModelParameters
    log_joint: float
    converged: bool
    n_iterations: int
    hessian_inv: ArrayFloat | None = None


def _pack_params(params: ModelParameters, model: TNDMultiRenewalModel) -> ArrayFloat:
    parts = [
        params.mu,
        params.seasonal_coef,
        params.delta.ravel(),
        params.theta_flat(model.pair_order),
        np.log(np.clip(params.lambda_v, 1e-8, 1e8)),
        params.log_q_v.ravel(),
    ]
    return np.concatenate(parts)


def _unpack_params(
    x: ArrayFloat,
    model: TNDMultiRenewalModel,
    t_max: int,
    config: MAPConfig,
) -> ModelParameters:
    v = model.n_viruses
    n_seasonal = model.transmissibility.seasonal_basis.n_basis
    n_theta = len(model.pair_order) * model.n_basis
    
    idx = 0
    
    mu = np.clip(x[idx:idx + v], config.mu_bounds[0], config.mu_bounds[1])
    idx += v
    
    seasonal_coef = np.clip(x[idx:idx + n_seasonal], config.seasonal_bounds[0], config.seasonal_bounds[1])
    idx += n_seasonal
    
    delta = np.clip(x[idx:idx + v * t_max].reshape(v, t_max), config.delta_bounds[0], config.delta_bounds[1])
    idx += v * t_max
    
    theta_flat = np.clip(x[idx:idx + n_theta], config.theta_bounds[0], config.theta_bounds[1])
    idx += n_theta
    theta = ModelParameters.theta_from_flat(theta_flat, model.pair_order, model.n_basis)
    
    log_lambda_v = np.clip(x[idx:idx + v], config.log_lambda_bounds[0], config.log_lambda_bounds[1])
    idx += v
    lambda_v = np.exp(log_lambda_v)
    
    log_q_v = np.clip(x[idx:idx + v], config.log_q_bounds[0], config.log_q_bounds[1])
    
    return ModelParameters(
        mu=mu,
        seasonal_coef=seasonal_coef,
        delta=delta,
        beta=None,
        theta=theta,
        lambda_v=lambda_v,
        log_q_v=log_q_v,
    )


def _create_bounds(
    model: TNDMultiRenewalModel,
    t_max: int,
    config: MAPConfig,
) -> list[tuple[float, float]]:
    v = model.n_viruses
    n_seasonal = model.transmissibility.seasonal_basis.n_basis
    n_delta = v * t_max
    n_theta = len(model.pair_order) * model.n_basis
    
    bounds = []
    bounds.extend([config.mu_bounds] * v)
    bounds.extend([config.seasonal_bounds] * n_seasonal)
    bounds.extend([config.delta_bounds] * n_delta)
    bounds.extend([config.theta_bounds] * n_theta)
    bounds.extend([config.log_lambda_bounds] * v)
    bounds.extend([config.log_q_bounds] * v)
    
    return bounds


def fit_map(
    *,
    model: TNDMultiRenewalModel,
    data: SurveillanceData,
    i_init: ArrayFloat,
    config: MAPConfig | None = None,
    init_params: ModelParameters | None = None,
    seed: int = 42,
) -> MAPResult:
    """Find MAP estimate of model parameters."""
    if config is None:
        config = MAPConfig()
    
    rng = np.random.default_rng(seed)
    
    if init_params is None:
        init_params = model.init_params(data, seed=seed)
    
    x0 = _pack_params(init_params, model)
    bounds = _create_bounds(model, data.t_max, config)
    
    lower = np.array([b[0] for b in bounds])
    upper = np.array([b[1] for b in bounds])
    x0 = np.clip(x0, lower, upper)
    
    best_x = x0.copy()
    best_loss = np.inf
    best_nit = 0
    best_success = False
    
    def objective(x: ArrayFloat) -> float:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                params = _unpack_params(x, model, data.t_max, config)
                lj = model.log_joint(params, data, i_init)
            
            if not np.isfinite(lj):
                return 1e10
            
            return float(-lj)
            
        except Exception:
            return 1e10
    
    init_loss = objective(x0)
    if init_loss < 1e9:
        best_loss = init_loss
        best_x = x0.copy()
    
    for restart in range(config.n_restarts):
        if restart == 0:
            x_start = x0.copy()
        else:
            noise = rng.normal(0, 0.01, size=x0.shape)
            x_start = np.clip(best_x + noise, lower, upper)
        
        try:
            result = minimize(
                objective,
                x_start,
                method=config.method,
                bounds=bounds,
                options={
                    "maxiter": config.max_iterations,
                    "disp": config.verbose,
                    "ftol": config.tolerance,
                },
            )
            
            if result.fun < best_loss:
                best_loss = result.fun
                best_x = result.x.copy()
                best_nit = result.nit
                best_success = result.success
                
        except Exception:
            continue
    
    params = _unpack_params(best_x, model, data.t_max, config)
    final_lj = -best_loss if best_loss < 1e9 else float("-inf")
    
    return MAPResult(
        params=params,
        log_joint=final_lj,
        converged=best_success,
        n_iterations=best_nit,
        hessian_inv=None,
    )


def compute_laplace_approximation(
    *,
    model: TNDMultiRenewalModel,
    data: SurveillanceData,
    i_init: ArrayFloat,
    map_result: MAPResult,
) -> ArrayFloat:
    """Compute Hessian at MAP for Laplace approximation."""
    raise NotImplementedError("Laplace approximation not implemented.")
