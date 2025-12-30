# TND Multi-Pathogen Renewal Model

A statistical framework for estimating viral interference from test-negative design (TND) surveillance data using multi-pathogen renewal dynamics.

## Overview

This package implements a Bayesian model for inferring pathogen-pathogen interference effects from routine respiratory surveillance data. The model combines:

- **Renewal equation dynamics** for each pathogen's transmission
- **Multiplicative interference kernels** capturing how one pathogen's incidence affects another's transmission
- **Test-negative design observation model** that accounts for surveillance biases
- **Sparse shrinkage priors** (Horseshoe) for interference coefficients

## Model Structure

The core model follows the renewal equation with interference:

```
I_v(t) = R_v(t) × Λ_v(t) × exp(-Σ_{u≠v} Σ_ℓ φ_{u→v}(ℓ) × I_u(t-ℓ))
```

Where:
- `I_v(t)` is the incidence of virus `v` at time `t`
- `R_v(t)` is the time-varying reproduction number
- `Λ_v(t)` is the intrinsic infectious pressure (convolution with generation interval)
- `φ_{u→v}(ℓ)` is the interference kernel from virus `u` to `v` at lag `ℓ`

## Installation

```bash
# Clone the repository
git clone git@github.com:joshuasteier/TND.git
cd TND

# Install dependencies
pip install numpy scipy

# Optional: install in development mode
pip install -e .
```

## Project Structure

```
TND/
├── core/
│   ├── types.py              # Type aliases and config objects
│   ├── convolution.py        # FFT/direct convolution utilities
│   ├── interference.py       # Piecewise-constant interference kernels
│   ├── renewal.py            # Multi-pathogen renewal dynamics
│   └── transmissibility.py   # R_t decomposition (seasonal + covariates)
├── models/
│   └── full_model.py         # Complete TND-MultiRenewal model
├── observation/
│   ├── multinomial.py        # Multinomial observation model
│   └── tnd_ratio.py          # TND log-ratio likelihood component
├── priors/
│   ├── shrinkage.py          # Horseshoe prior for sparse interference
│   └── temporal.py           # Gaussian random walk prior
├── inference/
│   ├── base.py               # Base inference classes
│   └── map_laplace.py        # MAP estimation with L-BFGS-B
├── evaluation/
│   └── identifiability.py    # Interpretability diagnostics
├── simulation/
│   └── synthetic_data.py     # Synthetic data generation
└── utils/
    └── random.py             # Reproducible seed management
```

## Quick Start

```python
import numpy as np
from core.interference import create_standard_basis
from core.transmissibility import HarmonicSeasonalBasis, TransmissibilityDecomposition
from models.full_model import TNDMultiRenewalModel, ModelParameters
from simulation.synthetic_data import generate_synthetic_data, get_e1_scenario

# Create a synthetic scenario with known interference
scenario = get_e1_scenario(interference_strength=0.05, n_seasons=5)

# Define basis for interference kernels
basis = create_standard_basis()  # Default: [(0,2), (2,6), (6,12), (12,24)] week windows

# Generation interval PMFs (example: geometric-like)
gen_pmfs = [
    np.array([0.0, 0.3, 0.4, 0.2, 0.1]),  # Virus 0
    np.array([0.0, 0.2, 0.4, 0.3, 0.1]),  # Virus 1
]

# Delay PMFs (reporting delay)
delay_pmfs = [
    np.array([0.1, 0.5, 0.3, 0.1]),
    np.array([0.1, 0.5, 0.3, 0.1]),
]

# Generate synthetic data
dataset = generate_synthetic_data(
    scenario=scenario,
    basis=basis,
    generation_pmfs=gen_pmfs,
    delay_pmfs=delay_pmfs,
)

print(f"Generated {dataset.y.shape} observations over {scenario.t_max()} weeks")
```

## Key Components

### Interference Kernels

Interference effects are parameterized using piecewise-constant basis functions:

```python
from core.interference import PiecewiseConstantBasis, BasisInterferenceKernel

# Define custom lag windows
basis = PiecewiseConstantBasis(lag_windows=[(0, 2), (2, 6), (6, 12)])

# Coefficients for each window
coefficients = np.array([0.05, 0.03, 0.01])

kernel = BasisInterferenceKernel(
    basis=basis,
    coefficients=coefficients,
    source_virus=0,
    target_virus=1,
)

# Get dense profile
phi = kernel.to_dense_profile(max_lag=12)
```

### Transmissibility Decomposition

R_t is decomposed into interpretable components:

```python
from core.transmissibility import HarmonicSeasonalBasis, TransmissibilityDecomposition

seasonal = HarmonicSeasonalBasis(n_harmonics=2, period=52)
decomp = TransmissibilityDecomposition(
    n_viruses=3,
    t_max=260,
    seasonal_basis=seasonal,
)

# Compute R_t from components
r_t = decomp.compute_r(
    mu=np.array([0.1, 0.15, 0.12]),           # Virus intercepts
    seasonal_coef=np.array([0.2, 0.1, -0.1, 0.05]),  # Seasonal coefficients
    delta=np.zeros((3, 260)),                  # Virus-specific deviations
)
```

### MAP Inference

```python
from inference.map_laplace import fit_map, MAPConfig

config = MAPConfig(
    max_iterations=1000,
    n_restarts=3,
    verbose=True,
)

result = fit_map(
    model=model,
    data=surveillance_data,
    i_init=initial_incidence,
    config=config,
)

print(f"Converged: {result.converged}")
print(f"Log joint: {result.log_joint:.2f}")
```

## Simulation Experiments

Pre-defined scenarios for validation:

| Scenario | Description |
|----------|-------------|
| `get_e1_scenario()` | Interference recovery with known ground truth |
| `get_e3_scenario()` | Common driver confounding (no true interference) |
| `get_e5_scenario()` | TND vs non-TND observation model comparison |

## Dependencies

- Python ≥ 3.10
- NumPy
- SciPy

## License

MIT

## Citation

If you use this code, please cite:

```bibtex
@software{tnd_multi_renewal,
  author = {Steier, Joshua},
  title = {TND Multi-Pathogen Renewal Model},
  year = {2025},
  url = {https://github.com/joshuasteier/TND}
}
```
