//! The kernel project of the engine: one `cudakit_build::Project`, plus what the gate needs to
//! know about the host crate that embeds its artifacts.
//!
//! Every pin is written out in full rather than taken from `Pins::CURRENT`, as cudakit's guide
//! asks: a cudakit-build release that moves its defaults must never make committed artifacts
//! stale. The pins move only together with a rebuild in the builder image, whose build arguments
//! (`docker/kernel-builder/Dockerfile`) carry the same values.
//!
//! Source: `engine/xtask/src/kernels/projects.rs` of the sibling transcription project
//! (`release/v0.8.0`, commit `748d2d78e`); the declaration, names and paths are this repository's.

use cudakit_build::{Area, CubinArch, Pins, Project, Tier, TierCrate};

/// One kernel project: the cudakit-build declaration and its host side.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KernelProject {
    /// The toolchain declaration; `build.host_kernels` is the generated embed module.
    pub build: Project,
    /// The workspace package whose `<feature_prefix>-<tier>` features embed the artifacts.
    pub host_crate: &'static str,
    /// The host features' common prefix: `kernels` for `kernels`, `kernels-sm75`, ...
    pub feature_prefix: &'static str,
}

/// The toolchain pins: cuda-oxide v0.5.0 (commit `32b93c1`, tag `cuda-oxide/v0.5.0` of
/// NVIDIA/cuda-rust) on the official stable Rust 1.99.1 it pins (cuda-oxide runs on stable since
/// v0.3.0; the field keeps cudakit-build's name `cuda_oxide_nightly` and is only the
/// `cargo +<toolchain>` string), PTX ISA 9.0 (the newest a CUDA 13.0 / R580 driver JITs), and the
/// CUDA 13.0.88 ptxas.
pub(crate) const PINS: Pins = Pins {
    cuda_oxide_rev: "32b93c104dc6e6445a9884f8e16f4862f2da951f",
    cuda_oxide_nightly: "1.99.1",
    max_ptx_isa: (9, 0),
    ptxas: "Cuda compilation tools, release 13.0, V13.0.88",
};

/// Exact capabilities with ready SASS: Turing through consumer Blackwell, `sm_86` (the RTX 3080 Ti
/// and A6000 the engine is tuned on) included. Strictly ascending, as cudakit-build requires.
pub(crate) const CUBIN_ARCHES: &[CubinArch] = &[
    CubinArch(75),
    CubinArch(80),
    CubinArch(86),
    CubinArch(89),
    CubinArch(90),
    CubinArch(120),
];

/// The engine's kernels: `op-nn-kernels`, tier crates `gpu_kernels_ptx_sm75|sm80|sm120`, embedded
/// by `gpu_nn`. The sm75 tier is the correctness tier for Turing cards (plan question 6).
pub(crate) const NN: KernelProject = KernelProject {
    build: Project {
        name: "op-nn",
        command: "cargo xtask kernels",
        kernel_crate: "kernels/op-nn-kernels",
        kernel_package: "op-nn-kernels",
        manifest_dir: "kernels/manifests",
        host_kernels: "crates/gpu_nn/src/kernels/embedded.rs",
        host_feature: "kernels-{tier}",
        targets: &[Tier::Sm75, Tier::Sm80, Tier::Sm120],
        tier_crate: TierCrate {
            path: "crates/gpu_kernels_ptx_{tier}",
            description:
                "Prebuilt {tier} tier CUDA kernels (PTX and cubins) of the OpenProcessor GPU engine

`gpu_nn` embeds these files through its `kernels-*` features. Licence: AGPL-3.0-or-later,
like the rest of the engine workspace.",
            example_area: "ncopy",
        },
        areas: &[
            Area::new("ncopy", &[Tier::Sm75]),
            Area::new("elementwise", &[Tier::Sm75]),
            Area::new("gelu", &[Tier::Sm75]),
            Area::new("norm", &[Tier::Sm75]),
            Area::new("conv", &[Tier::Sm75]),
            Area::new("yolo", &[Tier::Sm75]),
            Area::new("attn", &[Tier::Sm75]),
            Area::new("obb", &[Tier::Sm75]),
            Area::new("clip", &[Tier::Sm75]),
            Area::new("convmma", &[Tier::Sm75, Tier::Sm80]),
            Area::new("track", &[Tier::Sm75]),
            Area::new("anchor", &[Tier::Sm75]),
            Area::new("vprep", &[Tier::Sm75]),
            Area::new("vit16", &[Tier::Sm75, Tier::Sm80]),
            Area::new("ocr16", &[Tier::Sm75]),
        ],
        pins: PINS,
        cubin_arches: CUBIN_ARCHES,
    },
    host_crate: "gpu_nn",
    feature_prefix: "kernels",
};

/// Every kernel project, in the order `check` reports them.
pub(crate) const PROJECTS: &[KernelProject] = &[NN];

/// The project called `name`.
pub(crate) fn find(name: &str) -> Option<&'static KernelProject> {
    PROJECTS.iter().find(|project| project.build.name == name)
}

/// A two-area project for the unit tests: `tone` ships the baseline only, `ttop` also sm80, so
/// the narrowing of a project and the embed module of a tier crate only one feature enables have
/// something to act on while the real project has one area.
#[cfg(test)]
pub(crate) const TWO_AREAS: KernelProject = KernelProject {
    build: Project {
        name: "test-nn",
        command: "cargo xtask kernels",
        kernel_crate: "kernels/test-kernels",
        kernel_package: "test-kernels",
        manifest_dir: "kernels/manifests",
        host_kernels: "crates/gpu_test/src/embedded.rs",
        host_feature: "kernels-{tier}",
        targets: &[Tier::Sm75, Tier::Sm80],
        tier_crate: TierCrate {
            path: "crates/gpu_test_ptx_{tier}",
            description: "Prebuilt {tier} kernels of the unit tests",
            example_area: "tone",
        },
        areas: &[
            Area::new("tone", &[Tier::Sm75]),
            Area::new("ttop", &[Tier::Sm75, Tier::Sm80]),
        ],
        pins: PINS,
        cubin_arches: CUBIN_ARCHES,
    },
    host_crate: "gpu_test",
    feature_prefix: "kernels",
};

#[cfg(test)]
mod tests {
    use cudakit_build::Tier;

    use super::{NN, PROJECTS, find};

    #[test]
    fn projects_are_found_by_name_and_their_names_are_unique() {
        for project in PROJECTS {
            let found = find(project.build.name).map(|found| found.build.kernel_crate);
            assert_eq!(found, Some(project.build.kernel_crate));
        }
        let mut names: Vec<&str> = PROJECTS.iter().map(|p| p.build.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), PROJECTS.len());
    }

    #[test]
    fn the_pins_equal_the_builder_images() {
        // The Dockerfile's build arguments and these pins move together (docker/kernel-builder).
        let dockerfile = include_str!("../../../../docker/kernel-builder/Dockerfile");
        let pins = NN.build.pins;
        for (arg, value) in [
            ("CUDA_OXIDE_REV", pins.cuda_oxide_rev),
            ("CUDA_OXIDE_NIGHTLY", pins.cuda_oxide_nightly),
        ] {
            assert!(
                dockerfile.contains(&format!("ARG {arg}={value}\n")),
                "docker/kernel-builder/Dockerfile does not pin {arg}={value}"
            );
        }
        assert!(
            dockerfile.contains(&format!("ARG PTXAS_PIN=\"{}\"\n", pins.ptxas)),
            "docker/kernel-builder/Dockerfile does not pin the ptxas of the project"
        );
        // The stable toolchain that runs the xtask in the image is the workspace's own.
        let stable = include_str!("../../../rust-toolchain.toml")
            .lines()
            .find_map(|line| line.strip_prefix("channel = \""))
            .and_then(|rest| rest.strip_suffix('"'))
            .unwrap_or_default();
        assert!(
            dockerfile.contains(&format!("ARG RUST_STABLE={stable}\n")),
            "docker/kernel-builder/Dockerfile does not build with the workspace toolchain {stable:?}"
        );
        let toolchain = include_str!("../../../kernels/rust-toolchain.toml");
        assert!(toolchain.contains(&format!("channel = \"{}\"", pins.cuda_oxide_nightly)));
        // cuda-oxide's codegen backend is a rustc plugin: it links rustc's own crates.
        assert!(toolchain.contains("\"rustc-dev\""));
        assert!(toolchain.contains("\"llvm-tools\""));
        let kernel_crate = include_str!("../../../kernels/op-nn-kernels/Cargo.toml");
        assert!(kernel_crate.contains(&format!("rev = \"{}\"", pins.cuda_oxide_rev)));
    }

    #[test]
    fn every_target_tier_has_a_crate_and_every_area_ships_the_baseline() {
        assert_eq!(NN.build.targets, [Tier::Sm75, Tier::Sm80, Tier::Sm120]);
        for area in NN.build.areas {
            assert_eq!(area.tiers().first(), Some(&Tier::Sm75), "{}", area.name());
        }
        assert!(
            NN.build
                .areas
                .iter()
                .any(|area| area.name() == NN.build.tier_crate.example_area)
        );
    }
}
