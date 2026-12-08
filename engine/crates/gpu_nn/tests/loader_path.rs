//! The loader path of the `ncopy` smoke area on fake devices, with no GPU.
//!
//! `Runtime::load_embedded` is: pick the best tier the device may run (`Profile::select`), resolve
//! the embedded variant to an exact artifact (`AreaPtx::driver_request`), hand exactly those bytes
//! to the driver (`load_artifact`). Each step is a pure function of the device's compute
//! capability, so a fake capability runs the whole path up to the driver call, which a closure
//! stands in for. The PTX is `tests/fixtures/ncopy.sm75.ptx`, hand-written to the entry name and
//! parameter layout cuda-oxide emits and assembled with `ptxas -arch=sm_75`; the artifact
//! `cargo xtask kernels build` commits replaces it (pending wave run: `tests/kernels_gpu.rs` loads
//! that one on a real device).

use cudakit::{
    AreaPtx, ArtifactHash, ArtifactLoadError, ComputeCapability, EmbeddedCubin, EmbeddedPtx, Error,
    ExtraSymbols, KernelArea, LibraryPolicy, LoadedArtifact, Profile, PtxTier, TierSet,
    load_artifact,
};
use gpu_nn::kernels::{COPY_U32, NnKernels, PROFILE};

const PTX: &str = include_str!("fixtures/ncopy.sm75.ptx");

const SM_86_CUBIN: EmbeddedCubin = EmbeddedCubin {
    arch: ComputeCapability::new(8, 6),
    bytes: b"stand-in sm_86 cubin",
};

/// The policy of a build with `kernels-sm75` on, as `gpu_nn`'s own profile is with that feature.
static SM75_BUILD: Profile = Profile {
    consumer: "gpu_nn-test",
    compiled: TierSet::of(&[PtxTier::Sm75]),
    shipped: TierSet::of(&[PtxTier::Sm75, PtxTier::Sm80, PtxTier::Sm120]),
    tier_features: &[
        (PtxTier::Sm75, "kernels-sm75"),
        (PtxTier::Sm80, "kernels-sm80"),
        (PtxTier::Sm120, "kernels-sm120"),
    ],
    libraries: LibraryPolicy::DriverOnly,
    extra_symbols: ExtraSymbols::NONE,
};

/// The area as a built `kernels-sm75` binary embeds it: the baseline PTX and one exact cubin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct EmbeddedCopy;

impl KernelArea for EmbeddedCopy {
    const PROFILE: &'static Profile = &SM75_BUILD;

    fn name(self) -> &'static str {
        "ncopy"
    }

    fn variants(self) -> AreaPtx {
        static CUBINS: [EmbeddedCubin; 1] = [SM_86_CUBIN];
        AreaPtx::baseline(Some(EmbeddedPtx {
            text: PTX,
            cubins: &CUBINS,
        }))
    }
}

fn device(major: u32, minor: u32) -> ComputeCapability {
    ComputeCapability::new(major, minor)
}

/// What `Runtime::embedded_request` resolves for `capability`.
fn resolve(capability: ComputeCapability) -> Result<Option<LoadedArtifact>, Error> {
    let tier = SM75_BUILD.select(capability, None)?;
    Ok(EmbeddedCopy
        .variants()
        .driver_request(EmbeddedCopy, tier, capability)
        .map(cudakit::ModuleRequest::artifact))
}

#[test]
fn the_fixture_exports_the_entry_the_host_looks_up() {
    assert!(PTX.contains(&format!(".visible .entry {COPY_U32}(")));
    assert_eq!(NnKernels::Copy.host_entry_points(), [COPY_U32]);
    assert_eq!(NnKernels::Copy.name(), "ncopy");
}

#[test]
fn a_device_with_an_exact_cubin_loads_it_and_every_other_device_jits_the_ptx() {
    let jit = LoadedArtifact::PtxJit {
        sha256: ArtifactHash::of(PTX.as_bytes()),
    };
    let cubin = LoadedArtifact::Cubin {
        arch: SM_86_CUBIN.arch,
        sha256: SM_86_CUBIN.sha256(),
    };
    assert_eq!(resolve(device(8, 6)).unwrap(), Some(cubin));
    // An older or newer compatible cubin never stands in for the exact one.
    for other in [device(7, 5), device(8, 0), device(8, 9), device(12, 0)] {
        assert_eq!(resolve(other).unwrap(), Some(jit), "{other}");
    }
}

#[test]
fn the_fake_driver_receives_exactly_the_resolved_bytes() {
    let ptx_hash = ArtifactHash::of(PTX.as_bytes());
    let jit = LoadedArtifact::PtxJit { sha256: ptx_hash };
    let (loaded, identity) = load_artifact(
        jit,
        None,
        ptx_hash,
        |_| Err::<String, &str>("a PTX request must not load a cubin"),
        || Ok(PTX.to_owned()),
    )
    .unwrap();
    assert_eq!((loaded.as_str(), identity), (PTX, jit));

    let cubin = LoadedArtifact::Cubin {
        arch: SM_86_CUBIN.arch,
        sha256: SM_86_CUBIN.sha256(),
    };
    let (bytes, identity) = load_artifact(
        cubin,
        Some(SM_86_CUBIN),
        ptx_hash,
        |bytes| Ok::<Vec<u8>, &str>(bytes.to_vec()),
        || Err("a cubin request must not JIT the PTX"),
    )
    .unwrap();
    assert_eq!((bytes.as_slice(), identity), (SM_86_CUBIN.bytes, cubin));

    // A request for bytes this binary does not embed is refused, never substituted.
    let stale = LoadedArtifact::PtxJit {
        sha256: ArtifactHash::of(b"an older build's PTX"),
    };
    let refused = load_artifact(stale, None, ptx_hash, |_| Ok::<(), &str>(()), || Ok(()));
    assert_eq!(refused, Err(ArtifactLoadError::Unavailable));
}

#[test]
fn a_device_the_build_cannot_serve_is_refused_with_a_typed_error() {
    // Below the Turing baseline.
    assert!(matches!(
        resolve(device(7, 0)),
        Err(Error::UnsupportedDevice { .. })
    ));
    // A build with no tier compiled in names the feature of the device's own tier, never a silent
    // fallback to another one.
    let none = Profile {
        compiled: TierSet::EMPTY,
        ..SM75_BUILD
    };
    for (capability, feature) in [
        (device(7, 5), "kernels-sm75"),
        (device(8, 6), "kernels-sm80"),
        (device(12, 0), "kernels-sm120"),
    ] {
        assert!(
            matches!(
                none.select(capability, None),
                Err(Error::TierNotCompiledIn { feature: Some(named), .. }) if named == feature
            ),
            "{capability}"
        );
    }
    // An area that embeds nothing resolves to no request, which `load_embedded` reports as
    // `AreaTierNotCompiledIn`.
    assert!(
        AreaPtx::EMPTY
            .driver_request(EmbeddedCopy, PtxTier::Sm75, device(8, 6))
            .is_none()
    );
}

#[test]
fn the_real_area_embeds_exactly_what_the_manifest_has_built() {
    let manifest = include_str!("../../../kernels/manifest.toml")
        .parse::<toml_edit::DocumentMut>()
        .unwrap();
    let built = manifest["area"]
        .as_array_of_tables()
        .unwrap()
        .iter()
        .any(|area| {
            area.get("name").and_then(toml_edit::Item::as_str) == Some("ncopy")
                && area.get("state").and_then(toml_edit::Item::as_str) == Some("built")
        });
    let embedded = NnKernels::Copy.variants().iter().count() > 0;
    assert_eq!(embedded, built && cfg!(feature = "kernels-sm75"));
    // gpu_nn's own policy compiles a tier in exactly when its feature is on.
    assert_eq!(
        PROFILE.is_compiled_in(PtxTier::Sm75),
        cfg!(feature = "kernels-sm75")
    );
}
