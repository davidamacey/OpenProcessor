"""The opt-in install group of the identity text line reader: built only by
``./openprocessor models install --only identity_text``, never by a tier."""

from __future__ import annotations

from installer_harness import REPO_ROOT


LIB = 'scripts/lib/model_setup.sh'
MODEL = 'identity_text_reader'


def _source(extra: str) -> str:
    return f'set -euo pipefail; source {LIB}; {extra}'


def test_no_tier_installs_the_group(bash) -> None:
    for tiers in ('core', 'curation', 'core curation'):
        groups = bash(_source(f'model_setup_groups_for_tiers "{tiers}"')).stdout.split()
        assert 'identity_text' not in groups, tiers
        everything = bash(_source(f'model_setup_all_models "{tiers}"')).stdout.split()
        assert MODEL not in everything, tiers
        required = bash(_source(f'model_setup_required_models "{tiers}"')).stdout
        assert MODEL not in required, tiers


def test_the_group_is_outside_the_tier_list_and_has_its_tables(bash) -> None:
    every = bash(_source('echo "${MODEL_SETUP_ALL_GROUPS[*]}"')).stdout.split()
    assert 'identity_text' not in every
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
    assert configs.count(MODEL) == 1, 'a case arm, not a member of generate_all_configs'
    compose = (REPO_ROOT / 'docker-compose.yml').read_text()
    assert MODEL not in compose, 'the server does not load an opt-in model at start'
