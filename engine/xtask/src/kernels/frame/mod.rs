//! The frame engine's CUDA C kernels, compiled offline by NVRTC into committed cubins.
//!
//! The eight files of `crates/frame_engine/kernels/` used to be compiled by NVRTC at every start
//! of the engine, with the options CuPy 14.2.0 passes. This module is that compile step, run once
//! in the pinned builder image (`docker/kernel-builder/Dockerfile`): the same NVRTC (version pinned
//! below), the same options, one exact cubin per kernel file and architecture.
//! `cargo xtask kernels frame-cubins` writes the cubins, `kernels/frame_cubins.toml` (the hashes
//! of every source and cubin) and the generated embed crate `frame_engine_cubins`; `check` fails
//! when any of them is stale or edited by hand; `check --rebuild` recompiles every cubin and
//! compares bytes.
//!
//! CuPy's rule, which the engine's run-time loader applied and this step keeps (read from
//! `cupy/cuda/compiler.py` at v14.2.0): `-ftz=true` first, then `-arch=sm_<arch>` (the device's
//! compute capability, capped at what NVRTC can target, which is 121 for NVRTC 13), then
//! `--device-as-default-execution-space`; the output is a cubin; jitify and `--pch` are off.
//!
//! NVRTC: <https://docs.nvidia.com/cuda/nvrtc/index.html> (`nvrtcCompileProgram` options,
//! `nvrtcGetCUBIN`). CuPy: <https://github.com/cupy/cupy/blob/v14.2.0/cupy/cuda/compiler.py>.

mod build;
mod embed;
mod manifest;
#[expect(
    unsafe_code,
    reason = "the NVRTC FFI wrappers of the offline compile step; each block carries a SAFETY note"
)]
mod nvrtc;

pub(crate) use build::{build, check, embeds};
pub(crate) use embed::render as render_embed;
pub(crate) use nvrtc::Nvrtc;

/// The project name `--project` selects.
pub(crate) const PROJECT: &str = "frame-engine";

/// The kernel sources, relative to the engine root.
pub(crate) const SOURCE_DIR: &str = "crates/frame_engine/kernels";

/// The generated embed crate, relative to the engine root.
pub(crate) const CRATE_DIR: &str = "crates/frame_engine_cubins";

/// The state, hashes and header of the build, relative to the engine root.
pub(crate) const MANIFEST: &str = "kernels/frame_cubins.toml";

/// The kernel files (without `.cu`), which are the names `frame_engine` loads them under.
pub(crate) const PROGRAMS: [&str; 8] = [
    "prep",
    "orient",
    "colour",
    "signals",
    "planes_to_rgb",
    "ocr_warp",
    "faces_warp",
    "video",
];

/// The architectures with an exact cubin: Turing through Blackwell, `sm_86` (the cards the engine
/// is tuned on) included, and every architecture the run-time compile served that NVRTC 13.2
/// targets (`sm_100`, the data-centre Blackwell, and `sm_121`, GB10). All are in NVRTC 13.2's
/// `--gpu-architecture` list (<https://docs.nvidia.com/cuda/archive/13.2.0/nvrtc/index.html>) and
/// at or below its highest target (121), so CuPy's cap never lowers one. The op-nn kernels'
/// `CUBIN_ARCHES` are a subset (they have no exact `sm_100` or `sm_121` cubin).
pub(crate) const ARCHES: [u32; 8] = [75, 80, 86, 89, 90, 100, 120, 121];

/// The NVRTC (major, minor) the cubins are built with: the wheel the engine image carried
/// (`nvidia-cuda-nvrtc==13.2.86`, `docker/frame-engine/cuda-pins.txt` before it was dropped) and
/// the builder image installs (`docker/kernel-builder/Dockerfile`, `NVRTC_WHEEL`).
pub(crate) const NVRTC_VERSION: (i32, i32) = (13, 2);

/// The NVRTC options in CuPy's order; `{arch}` is the architecture number.
pub(crate) const OPTIONS: [&str; 3] = [
    "-ftz=true",
    "-arch=sm_{arch}",
    "--device-as-default-execution-space",
];

/// The options for one architecture.
pub(crate) fn options(arch: u32) -> Vec<String> {
    OPTIONS
        .iter()
        .map(|option| option.replace("{arch}", &arch.to_string()))
        .collect()
}

/// What compiles CUDA C to a cubin: NVRTC itself, or a stand-in in the tests.
pub(crate) trait Compiler {
    /// The compiler's (major, minor) version.
    ///
    /// # Errors
    ///
    /// A message when the compiler cannot be loaded.
    fn version(&self) -> Result<(i32, i32), String>;

    /// The cubin of `source`, a program called `name`, under `options`.
    ///
    /// # Errors
    ///
    /// The compiler's log or the failed call.
    fn compile(&self, name: &str, source: &str, options: &[String]) -> Result<Vec<u8>, String>;
}

/// The path of a cubin, relative to the embed crate.
pub(crate) fn cubin_path(program: &str, arch: u32) -> String {
    format!("cubins/sm_{arch}/{program}.cubin")
}

#[cfg(test)]
mod tests {
    use super::{ARCHES, NVRTC_VERSION, options};

    #[test]
    fn the_builder_images_nvrtc_wheel_is_the_pinned_version() {
        // The wheel pin of the builder image and `NVRTC_VERSION` move together.
        let dockerfile = include_str!("../../../../../docker/kernel-builder/Dockerfile");
        let (major, minor) = NVRTC_VERSION;
        let pin = format!("ARG NVRTC_WHEEL=nvidia-cuda-nvrtc=={major}.{minor}.");
        assert!(
            dockerfile.contains(&pin),
            "docker/kernel-builder/Dockerfile does not pin {pin}<patch>"
        );
    }

    #[test]
    fn the_option_list_is_cupys_in_cupys_order() {
        assert_eq!(
            options(86),
            [
                "-ftz=true",
                "-arch=sm_86",
                "--device-as-default-execution-space"
            ]
        );
    }

    #[test]
    fn every_arch_is_below_what_the_pinned_nvrtc_targets() {
        // CuPy caps the arch at 121 for NVRTC 13+ (`_get_max_compute_capability`), so none of the
        // exact arches is lowered; a 13.0 or 12.x pin would break this and the rule with it.
        assert_eq!(NVRTC_VERSION.0, 13);
        assert!(ARCHES.iter().all(|arch| *arch <= 121));
        assert!(ARCHES.windows(2).all(|pair| pair[0] < pair[1]));
    }
}
