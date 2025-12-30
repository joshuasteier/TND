"""Deterministic seed management for reproducibility."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any

import numpy as np


@dataclass
class SeedManager:
    """
    Deterministic seed derivation from a master seed.
    
    Same arguments always produce the same derived seed.
    """
    
    master_seed: int
    seed_log: dict[str, int] = field(default_factory=dict)
    _counter: int = field(default=0, repr=False)
    
    def seed_for(self, *keys: str) -> int:
        """Derive a deterministic seed from master seed and string keys."""
        combined = f"{self.master_seed}:" + ":".join(str(k) for k in keys)
        h = hashlib.sha256(combined.encode("utf-8")).hexdigest()
        seed = int(h[:8], 16)
        
        log_key = "/".join(str(k) for k in keys)
        self.seed_log[log_key] = seed
        return seed
    
    def next_seed(self) -> int:
        """Get the next sequential seed."""
        seed = self.seed_for(f"_seq_{self._counter}")
        self._counter += 1
        return seed
    
    def get_rng(self, *keys: str) -> np.random.Generator:
        """Return a seeded numpy Generator."""
        return np.random.default_rng(self.seed_for(*keys))


def set_global_seeds(seed: int) -> None:
    """Set seeds for numpy."""
    np.random.seed(seed)


@dataclass(frozen=True, slots=True)
class ReproducibilityInfo:
    """Snapshot of seed state for logging."""
    master_seed: int
    derived_seeds: dict[str, int]
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "master_seed": self.master_seed,
            "derived_seeds": self.derived_seeds,
        }
