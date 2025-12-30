"""Core type aliases and config objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

ArrayFloat: TypeAlias = NDArray[np.floating]
ArrayInt: TypeAlias = NDArray[np.integer]
VirusPair: TypeAlias = tuple[int, int]


class InterferenceKernel(Protocol):
    """Protocol for φ_{u→v}(ℓ) evaluated on integer lags."""

    def evaluate(self, lags: ArrayInt) -> ArrayFloat: ...
    def max_lag(self) -> int: ...


@dataclass(frozen=True, slots=True)
class VirusConfig:
    """Per-virus fixed configuration."""

    name: str
    index: int
    generation_pmf: ArrayFloat
    delay_pmf: ArrayFloat

    def validate(self) -> None:
        if self.generation_pmf.ndim != 1 or self.delay_pmf.ndim != 1:
            raise ValueError("generation_pmf and delay_pmf must be 1D arrays.")
        if not np.isclose(self.generation_pmf.sum(), 1.0, atol=1e-8):
            raise ValueError("generation_pmf must sum to 1.")
        if not np.isclose(self.delay_pmf.sum(), 1.0, atol=1e-8):
            raise ValueError("delay_pmf must sum to 1.")
        if (self.generation_pmf < 0).any() or (self.delay_pmf < 0).any():
            raise ValueError("PMFs must be nonnegative.")
