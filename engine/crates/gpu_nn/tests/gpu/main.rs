//! The kernels of `elementwise`, `gelu`, `norm`, `attn`, `clip`, `conv`, `convmma`, `ocr16`, `vit16` and `yolo` on a real device, through `cudakit::Runtime`:
//! each result against the f64 oracle under the kernel's row of `engine/kernels/tolerances.toml`
//! (the device's figure, which with the host emulation's and the oracle's against the framework
//! sets the limit, plan section 7 rung 2), and against the host emulation (printed).
//!
//! Pending wave run: needs `--features kernels`, the three areas built in the pinned builder image
//! (`engine/kernels/manifest.toml`) and `CUDAKIT_REQUIRE_GPU=1`, cudakit's switch for tests that
//! touch a shared device; without it every test returns at once.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- --nocapture`

mod anchor;
#[path = "../anchor_case/mod.rs"]
mod anchor_case;
mod attn;
mod capture_isolation;
mod clip;
#[expect(
    dead_code,
    reason = "the device legs run the token program only; the squeeze-excite block is the host tests'"
)]
#[path = "../clip_programs/mod.rs"]
mod clip_programs;
#[path = "../common/mod.rs"]
mod common;
mod conv;
mod convmma;
mod convmma_tiles;
mod device;
mod elementwise;
#[path = "../common/first_cases.rs"]
mod first_cases;
mod first_golden;
#[path = "../common/fp16_bound.rs"]
mod fp16_bound;
mod fusions;
mod gelu;
#[path = "../common/letterbox_cases.rs"]
mod letterbox_cases;
mod linear;
#[expect(
    dead_code,
    reason = "the device leg judges against the FP32 reference; PyTorch's bits are the host test's"
)]
#[path = "../common/mask_cases.rs"]
mod mask_cases;
mod net_cuda;
#[expect(
    dead_code,
    reason = "the device legs run the convolution and transformer programs only"
)]
#[path = "../net_programs/mod.rs"]
mod net_programs;
mod norm;
mod norm_rows;
mod obb;
mod ocr16;
#[path = "../common/scaled.rs"]
mod scaled;
mod segpose;
mod selection_none;
mod track;
mod track_fft;
mod transpose;
#[path = "../transpose_programs/mod.rs"]
mod transpose_programs;
mod trunk;
mod trunk_captures;
mod trunk_counts;
mod values;
#[path = "../values_programs/mod.rs"]
mod values_programs;
mod vit16;
mod vprep;
#[path = "../common/vprep_cases.rs"]
mod vprep_cases;
mod vprep_letterbox;
