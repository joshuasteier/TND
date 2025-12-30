"""Interpretability gate for interference estimates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class InterpretabilityThresholds:
    max_multimodality_score: float = 0.3
    max_prior_sensitivity: float = 0.5
    max_profile_flatness: float = 0.5


@dataclass(frozen=True, slots=True)
class InterpretabilityReport:
    passes: bool
    failures: list[str]
    multimodality_score: float | None = None
    prior_sensitivity: dict[str, float] | None = None
    profile_flatness: dict[str, float] | None = None


def interpretability_gate(
    *,
    multimodality_score: float,
    prior_sensitivity: dict[str, float],
    profile_flatness: dict[str, float] | None = None,
    thresholds: InterpretabilityThresholds | None = None,
) -> InterpretabilityReport:
    """Check if interference estimates pass interpretability criteria."""
    if thresholds is None:
        thresholds = InterpretabilityThresholds()

    failures: list[str] = []
    if multimodality_score > thresholds.max_multimodality_score:
        failures.append(f"multimodality_score={multimodality_score:.3f}")

    for name, s in prior_sensitivity.items():
        if s > thresholds.max_prior_sensitivity:
            failures.append(f"prior_sensitivity[{name}]={s:.3f}")

    if profile_flatness is not None:
        for name, f in profile_flatness.items():
            if f > thresholds.max_profile_flatness:
                failures.append(f"profile_flatness[{name}]={f:.3f}")

    return InterpretabilityReport(
        passes=(len(failures) == 0),
        failures=failures,
        multimodality_score=multimodality_score,
        prior_sensitivity=prior_sensitivity,
        profile_flatness=profile_flatness,
    )
