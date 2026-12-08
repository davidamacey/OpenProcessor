# gpu_parity

Parity measurement for GPU kernels and models. It depends on no CUDA crate, no `cudakit`, no
`tonic` or `axum` (the layering check in `scripts/codegen/check_layering.py` enforces this), so it
builds and tests on any machine and a GPU test crate can use it without pulling a driver in.

| Module | What it gives |
|---|---|
| `metrics` | `compare_f16` and `compare_f32` return an `Agreement` (max ulp distance, relative L2, max abs, share of differing elements); `scaled_excess` judges an accumulated FP16 value against the terms it sums (Higham, section 3.1) |
| `tolerance` | `ToleranceFile`: the classes `exact`, `one_rounding`, `accumulation_order`, `fused`, `fp32_reduction` and `probability`, one row per kernel; `Tolerance::check`, `worst_ratio`, `check_planted`; `limit_from_figures` |

## Rules the file format enforces

- A kernel with no row has no tolerance: `tolerance_for` fails, there is no default that passes.
- A row that sets a limit looser than its class needs a non-empty `reason`; without one the file is
  refused. Tightening needs none.
- Limits must be finite and not negative; unknown keys are refused.
- A limit is twice the largest of three figures (device agreement, host emulation of the kernel as
  written, host reference against the framework): `limit_from_figures`.
- A planted defect (unbiased variance, a flushed FP16 subnormal, a dropped chunk of a reduction) must
  miss its limit by at least `PLANTED_MARGIN` (2x): `Tolerance::check_planted`. `tests/planted_defects.rs`
  shows the method on host emulations; the real kernel rows live in `engine/kernels/tolerances.toml`.

## Tests

```bash
cd engine && cargo test -p gpu_parity --locked
```

Code from the sibling transcription project's `ot-whisper::parity` and `ot-nn` tests carries its
source path and commit in the file header.
