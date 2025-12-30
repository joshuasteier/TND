"""Discrete convolution utilities for renewal dynamics."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .types import ArrayFloat


def convolve_same(
    x: ArrayFloat,
    k: ArrayFloat,
    *,
    method: Literal["direct", "fft", "auto"] = "auto",
) -> ArrayFloat:
    """
    Compute (x * k) with output length len(x) ("same" alignment).
    
    Uses FFT for long sequences, direct convolution otherwise.
    """
    x = np.asarray(x, dtype=float)
    k = np.asarray(k, dtype=float)

    t = x.shape[0]
    l = k.shape[0]
    if method == "auto":
        method = "fft" if (t > 512 and l > 32) else "direct"

    if method == "direct":
        out = np.convolve(x, k, mode="same")
        return out.astype(float, copy=False)

    if method == "fft":
        n = t + l - 1
        fx = np.fft.rfft(x, n=n)
        fk = np.fft.rfft(k, n=n)
        full = np.fft.irfft(fx * fk, n=n)
        start = (l - 1) // 2
        out = full[start : start + t]
        return out.astype(float, copy=False)

    raise ValueError(f"Unknown method: {method}")
