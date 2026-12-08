"""The install group of the plate reader (the identity text line reader): in the default install since the owner's
answer of 5 Dec 2026 (plate plan, "Owner answers"), built with the core tier, preloaded, never required."""

from __future__ import annotations

from installer_harness import REPO_ROOT


LIB = 'scripts/lib/model_setup.sh'
MODEL = 'identity_text_reader'


def _source(extra: str) -> str:
    return f'set -euo pipefail; source {LIB}; {extra}'


def test_the_core_tier_installs_the_group_and_no_tier_requires_its_model(bash) -> None:
    for tiers, built in (('core', True), ('curation', False), ('core curation', True)):
        groups = bash(_source(f'model_setup_groups_for_tiers "{tiers}"')).stdout.split()
        assert ('identity_text' in groups) is built, tiers
        everything = bash(_source(f'model_setup_all_models "{tiers}"')).stdout.split()
        assert (MODEL in everything) is built, tiers
        required = bash(_source(f'model_setup_required_models "{tiers}"')).stdout
        assert MODEL not in required, tiers


def test_the_group_is_in_the_tier_list_after_the_detector_and_has_its_tables(bash) -> None:
    every = bash(_source('echo "${MODEL_SETUP_ALL_GROUPS[*]}"')).stdout.split()
    assert every.index('identity_text') == every.index('identity_text_detector') + 1
    assert bash(_source('model_setup_group_models identity_text')).stdout.split() == [MODEL]
    outputs = bash(_source('OP_DIR=/op; model_setup_group_outputs identity_text')).stdout
    assert outputs.split() == [f'/op/models/{MODEL}/1/model.plan']
    engines = bash(_source('model_setup_group_engines identity_text')).stdout.splitlines()
    assert [row.split('\t') for row in engines] == [
        [MODEL, 'pytorch_models/identity_text/cct_s_v2_global.onnx', 'fp32']
    ]


def test_the_group_runs_the_export_script_and_records_a_stamp() -> None:
    steps = (REPO_ROOT / LIB).read_text()
    assert '/app/export/export_identity_text_reader.py ||' in steps
    assert '_ms_record_group_stamps identity_text' in steps


def test_the_model_gets_its_config_by_name_only() -> None:
    configs = (REPO_ROOT / 'scripts/lib/config.sh').read_text()
    # The plate pair is a member of the profile pass since the instance counts moved there: a seed
    # sync carries an installed count, so only the pass can bring an upgraded install down to one.
    assert configs.count(MODEL) == 3, (
        'a case arm, a member of generate_all_configs, an instance cap'
    )
    compose = (REPO_ROOT / 'docker-compose.yml').read_text()
    assert f',{MODEL}}}' in compose, "Triton preloads the default install's plate reader"
