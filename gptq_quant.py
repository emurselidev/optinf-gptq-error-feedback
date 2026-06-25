"""GPTQ-style 1D error-feedback quantization (column-wise error diffusion)."""

from __future__ import annotations

import numpy as np


def quantize_rtn(W: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Plain round-to-nearest onto a coarse per-row grid."""
    return np.round(W / scale) * scale


def quantize_error_feedback(
    W: np.ndarray, scale: np.ndarray, levels: int
) -> np.ndarray:
    """Quantize each column left-to-right, pushing rounding residual into the next."""
    rows, cols = W.shape
    s = scale[:, 0]
    lim = (levels - 1) / 2.0
    Wq = np.empty_like(W)
    carry = W[:, 0].copy()
    for j in range(cols):
        g = np.round(carry / s)
        np.clip(g, -lim, lim, out=g)
        q = g * s
        Wq[:, j] = q
        residual = carry - q
        if j + 1 < cols:
            carry = W[:, j + 1] + residual
    return Wq


def make_smooth_weights(
    rows: int = 512, cols: int = 512, seed: int = 0
) -> np.ndarray:
    """Smooth sine+drift weights — the regime where error feedback helps most."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, cols, dtype=np.float64)
    phases = rng.uniform(0, 2 * np.pi, size=(rows, 3))
    amps = rng.uniform(0.5, 1.5, size=(rows, 3))
    freqs = np.array([1.0, 2.0, 3.0])
    W = np.zeros((rows, cols), dtype=np.float64)
    for k in range(3):
        W += amps[:, k : k + 1] * np.sin(
            2 * np.pi * freqs[k] * t[None, :] + phases[:, k : k + 1]
        )
    W += np.cumsum(rng.standard_normal((rows, cols)) * 0.02, axis=1)
    return W


def run_discovery(levels: int = 8) -> dict:
    """Run the core experiment and return measured statistics."""
    rows, cols = 512, 512
    W = make_smooth_weights(rows, cols)
    t = np.linspace(0.0, 1.0, cols, dtype=np.float64)
    x = np.sin(2 * np.pi * 2.0 * t) + 0.5 * np.sin(2 * np.pi * 1.0 * t + 0.7)
    x = x.astype(np.float64)

    half = (levels - 1) / 2.0
    scale = np.abs(W).max(axis=1, keepdims=True) / half
    y_ref = W @ x

    Wq_rtn = quantize_rtn(W, scale)
    Wq_ef = quantize_error_feedback(W, scale, levels)

    err_rtn = np.linalg.norm(Wq_rtn @ x - y_ref) / np.linalg.norm(y_ref)
    err_ef = np.linalg.norm(Wq_ef @ x - y_ref) / np.linalg.norm(y_ref)
    fro_rtn = np.linalg.norm(Wq_rtn - W) / np.linalg.norm(W)
    fro_ef = np.linalg.norm(Wq_ef - W) / np.linalg.norm(W)

    return {
        "levels": levels,
        "bits": float(np.log2(levels)),
        "matvec_err_rtn": float(err_rtn),
        "matvec_err_ef": float(err_ef),
        "improvement": float(err_rtn / err_ef),
        "fro_rtn": float(fro_rtn),
        "fro_ef": float(fro_ef),
    }


if __name__ == "__main__":
    stats = run_discovery()
    print(f"Levels: {stats['levels']} (~{stats['bits']:.1f} bits)")
    print(f"Matvec rel err RTN : {stats['matvec_err_rtn']*100:.3f}%")
    print(f"Matvec rel err EF  : {stats['matvec_err_ef']*100:.3f}%")
    print(f"Improvement        : {stats['improvement']:.2f}x lower error")
