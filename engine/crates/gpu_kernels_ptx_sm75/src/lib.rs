//! Prebuilt sm75 tier CUDA kernels (PTX and cubins) of the OpenProcessor GPU engine
//!
//! `gpu_nn` embeds these files through its `kernels-*` features. Licence: AGPL-3.0-or-later,
//! like the rest of the engine workspace.
//!
//! No kernel area is built yet (`engine/kernels/manifest.toml`), so this crate is empty;
//! `cargo xtask kernels build` writes it from the first build in the pinned builder image.
#![no_std]
