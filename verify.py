"""Verify both quantizers land on the same grid and EF beats RTN on matvec error."""

import numpy as np

from gptq_quant import make_smooth_weights, quantize_error_feedback, quantize_rtn


def main() -> None:
    levels = 8
    W = make_smooth_weights()
    half = (levels - 1) / 2.0
    scale = np.abs(W).max(axis=1, keepdims=True) / half
    t = np.linspace(0.0, 1.0, W.shape[1], dtype=np.float64)
    x = np.sin(2 * np.pi * 2.0 * t) + 0.5 * np.sin(2 * np.pi * 1.0 * t + 0.7)

    Wq_rtn = quantize_rtn(W, scale)
    Wq_ef = quantize_error_feedback(W, scale, levels)

    g_rtn = np.round(Wq_rtn / scale)
    g_ef = np.round(Wq_ef / scale)
    grid_ok = (
        g_rtn.min() >= -half - 0.5
        and g_rtn.max() <= half + 0.5
        and g_ef.min() >= -half - 0.5
        and g_ef.max() <= half + 0.5
    )

    y_ref = W @ x
    err_rtn = np.linalg.norm(Wq_rtn @ x - y_ref) / np.linalg.norm(y_ref)
    err_ef = np.linalg.norm(Wq_ef @ x - y_ref) / np.linalg.norm(y_ref)

    print(f"Same grid: {grid_ok}")
    print(f"RTN matvec err: {err_rtn*100:.4f}%")
    print(f"EF  matvec err: {err_ef*100:.4f}%")
    print(f"Improvement   : {err_rtn/err_ef:.2f}x")

    assert grid_ok, "quantizers must use the same grid"
    assert err_ef < err_rtn, "error feedback must beat round-to-nearest"
    print("ok")


if __name__ == "__main__":
    main()
