"""The native frame engine's image builds from the repository root (plan 17 N0,
``docker/frame-engine/Dockerfile``): the root ``.dockerignore`` must let through what that
build reads from the context and keep excluding the rest of what it excluded before. The contract
file the engine embeds is not read from the context (``contracts/`` stays excluded): the compose
file hands it over as a named build context."""

from __future__ import annotations

import pytest

from tests.installer.test_dockerignore_context import is_ignored, load_rules


NEEDED = [
    'engine/Cargo.toml',
    'engine/Cargo.lock',
    'engine/rust-toolchain.toml',
    'engine/crates/frame_engine/Cargo.toml',
    'engine/crates/frame_engine/build.rs',
    'engine/crates/frame_engine/src/main.rs',
    'engine/crates/frame_engine/kernels/prep.cu',
    'engine/crates/gpu_frame/proto/grpc_service.proto',
    'engine/crates/frame_engine_loadgen/Cargo.toml',
    'engine/crates/op_server/Cargo.toml',
    'engine/crates/op_server/src/main.rs',
    'engine/crates/op_api/src/lib.rs',
    'engine/crates/op_config/src/retired.rs',
    'docker/frame-engine/cuda-pins.txt',
]
STILL_EXCLUDED = [
    'contracts/json/frame_engine_v1.json',  # the image reads it as a named build context instead
    'contracts/json/retired_env.json',  # so does the server image
    'requirements.lock',
    'docker/frame-engine/stand_in/null_detector_640/1/model.plan',
    'engine/target/release/op-frame-engine',
]


@pytest.mark.parametrize('path', NEEDED)
def test_the_native_build_reads_it(path: str) -> None:
    assert not is_ignored(load_rules('.'), path), f'{path} would not reach the build'


@pytest.mark.parametrize('path', STILL_EXCLUDED)
def test_the_rest_stays_out_of_the_context(path: str) -> None:
    assert is_ignored(load_rules('.'), path), f'{path} would now be sent to every build'
