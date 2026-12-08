"""The default install group of the plate detector: built by every core install, never gating ``/ready``.

Its ONNX is a release asset (``scripts/release/publish_onnx_assets.py``); the step is
``export/export_identity_text_detector.py``.
"""

from __future__ import annotations

from installer_harness import REPO_ROOT


LIB = 'scripts/lib/model_setup.sh'
GROUP = 'identity_text_detector'
MODEL = 'identity_text_detector'


def _source(extra: str) -> str:
    return f'set -euo pipefail; source {LIB}; {extra}'


def test_every_core_install_builds_the_group(bash) -> None:
    every = bash(_source('echo "${MODEL_SETUP_ALL_GROUPS[*]}"')).stdout.split()
    assert GROUP in every
    for tiers in ('core', 'core curation'):
        groups = bash(_source(f'model_setup_groups_for_tiers "{tiers}"')).stdout.split()
        assert GROUP in groups, tiers
        assert MODEL in bash(_source(f'model_setup_all_models "{tiers}"')).stdout.split(), tiers
    curation_only = bash(_source('model_setup_groups_for_tiers "curation"')).stdout.split()
    assert GROUP not in curation_only


def test_faces_off_keeps_the_group(bash) -> None:
    groups = bash(
        _source('OP_FACES_ENABLED=false model_setup_groups_for_tiers "core"')
    ).stdout.split()
    assert GROUP in groups
    assert 'faces' not in groups


def test_the_detector_never_gates_readiness(bash) -> None:
    for tiers in ('core', 'core curation'):
        required = bash(_source(f'model_setup_required_models "{tiers}"')).stdout.strip().split(',')
        assert MODEL not in required, tiers
        assert 'yolov11_small_trt_end2end' in required


def test_the_group_has_its_tables(bash) -> None:
    assert bash(_source(f'model_setup_group_models {GROUP}')).stdout.split() == [MODEL]
    outputs = bash(_source(f'OP_DIR=/op; model_setup_group_outputs {GROUP}')).stdout
    assert outputs.split() == [f'/op/models/{MODEL}/1/model.plan']
    engines = bash(_source(f'model_setup_group_engines {GROUP}')).stdout.splitlines()
    assert [row.split('\t') for row in engines] == [
        [MODEL, 'pytorch_models/identity_text_detector/identity_text_detector.onnx', 'fp16']
    ]


def test_the_group_runs_the_export_script_and_records_a_stamp() -> None:
    steps = (REPO_ROOT / LIB).read_text()
    assert '/app/export/export_identity_text_detector.py ||' in steps
    assert '_ms_record_group_stamps identity_text_detector' in steps


def test_the_export_time_estimate_exists(bash) -> None:
    done = bash(
        'set -euo pipefail; source scripts/lib/export.sh; echo "${EXPORT_TIMES[identity_text_detector]}"'
    )
    assert done.stdout.strip() == '3'


def test_the_standard_footprint_loads_the_detector_at_start_and_the_home_ones_on_demand(
    bash,
) -> None:
    from compose._helpers import default_triton_preload

    assert MODEL in default_triton_preload()
    for footprint, free in (('tiny', 4), ('small', 8), ('small', 12)):
        listed = bash(
            f'source scripts/lib/footprint.sh; footprint_preload {footprint} {free}'
        ).stdout.strip()
        assert MODEL not in listed.split(','), footprint
