"""Benchmark round-to-nearest vs GPTQ-style error-feedback quantization."""

from gptq_quant import run_discovery


def main() -> None:
    stats = run_discovery()
    print("=" * 72)
    print("GPTQ error-feedback vs round-to-nearest (same bit budget)")
    print("=" * 72)
    print(f"Grid           : {stats['levels']} levels (~{stats['bits']:.1f} bits), per-row scale")
    print(f"Weight matrix  : 512x512 smooth (sine + drift)")
    print("-" * 72)
    print(f"Weight Frobenius err  RTN : {stats['fro_rtn']*100:7.3f}%")
    print(f"Weight Frobenius err  EF  : {stats['fro_ef']*100:7.3f}%")
    print("-" * 72)
    print(f"Matvec rel err  RTN : {stats['matvec_err_rtn']*100:7.3f}%")
    print(f"Matvec rel err  EF  : {stats['matvec_err_ef']*100:7.3f}%")
    print(f"Improvement         : {stats['improvement']:7.2f}x lower matvec error")
    print("=" * 72)

    assert stats["improvement"] > 10.0, "expected large matvec error reduction"
    print("PASS: error-feedback beats round-to-nearest at same bit budget")


if __name__ == "__main__":
    main()
