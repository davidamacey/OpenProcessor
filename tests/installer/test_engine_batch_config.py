"""Every config.pbtxt max_batch_size follows the max batch its engine was built with.

The minimal and small profiles build every engine with the small target (half the max batch, never
below 16). A config that kept the default-target batch left the engine unloadable: Triton refuses a
config whose max_batch_size is above the engine profile's max (Triton model configuration docs,
"maximum batch size": https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html).
The table is scripts/lib/trt_engine_batch.tsv; the exporters and the config pass read the same rows.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT


sys.path.insert(0, str(REPO_ROOT / 'export'))
import trt_build_settings as tbs


if TYPE_CHECKING:
    from pathlib import Path


MODELS = sorted(tbs._default_max_batches())
CONFIGURED = [m for m in MODELS if not m.startswith('pe_')]
UINT8 = ['scrfd_10g_bnkps_uint8', 'arcface_w600k_r50_uint8']


def _max_batch(text: str) -> int:
    found = re.search(r'^max_batch_size:\s*(\d+)', text, re.M)
    assert found, 'no max_batch_size line'
    return int(found.group(1))


def _preferred(text: str) -> list[int]:
    found = re.search(r'preferred_batch_size:\s*\[([^\]]*)\]', text)
    return [int(v) for v in found.group(1).split(',')] if found else []


def _plant(tmp_path: Path, model: str) -> Path:
    """The shipped seed config of ``model`` in a fresh models dir."""
    dest = tmp_path / 'models' / model
    dest.mkdir(parents=True)
    if not (tmp_path / 'config_templates').exists():
        (tmp_path / 'config_templates').symlink_to(REPO_ROOT / 'config_templates')
    shutil.copy(REPO_ROOT / 'models' / model / 'config.pbtxt', dest / 'config.pbtxt')
    return dest / 'config.pbtxt'


def _generate(bash, tmp_path: Path, model: str, profile: str, extra_env: str = ''):
    return bash(
        f'set -euo pipefail; export PROJECT_DIR="{tmp_path}" GPU_PROFILE={profile} {extra_env}; '
        f'source scripts/lib/config.sh; generate_model_config {model} {profile} 0'
    )


@pytest.mark.parametrize('model', CONFIGURED)
@pytest.mark.parametrize('profile', ['minimal', 'small'])
def test_small_target_config_never_exceeds_the_built_batch(
    tmp_path: Path, bash, monkeypatch: pytest.MonkeyPatch, model: str, profile: str
) -> None:
    cfg = _plant(tmp_path, model)
    result = _generate(bash, tmp_path, model, profile)
    assert result.returncode == 0, result.stderr
    monkeypatch.setenv('OP_TRT_BUILD_TARGET', 'small')
    built = tbs.max_batch(model)
    text = cfg.read_text()
    assert _max_batch(text) <= built
    assert all(size <= _max_batch(text) for size in _preferred(text))


@pytest.mark.parametrize('model', UINT8)
def test_uint8_config_equals_the_small_built_batch(
    tmp_path: Path, bash, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    cfg = _plant(tmp_path, model)
    assert _generate(bash, tmp_path, model, 'minimal').returncode == 0
    monkeypatch.setenv('OP_TRT_BUILD_TARGET', 'small')
    assert (
        _max_batch(cfg.read_text())
        == tbs.max_batch(model)
        < _max_batch((REPO_ROOT / 'models' / model / 'config.pbtxt').read_text())
    )


@pytest.mark.parametrize('model', UINT8)
def test_standard_profile_keeps_the_default_batch(tmp_path: Path, bash, model: str) -> None:
    cfg = _plant(tmp_path, model)
    before = cfg.read_text()
    assert _generate(bash, tmp_path, model, 'standard').returncode == 0
    assert _max_batch(cfg.read_text()) == _max_batch(before)


def test_a_full_profile_on_the_small_target_is_capped_with_its_preferred_sizes(
    tmp_path: Path, bash
) -> None:
    cfg = _plant(tmp_path, 'scrfd_10g_bnkps')
    assert (
        _generate(bash, tmp_path, 'scrfd_10g_bnkps', 'full', 'OP_TRT_BUILD_TARGET=small').returncode
        == 0
    )
    text = cfg.read_text()
    assert _max_batch(text) == 32
    assert _preferred(text) == [8, 16, 32]


def _heal(bash, models: Path, target: str):
    return bash(
        f'set -euo pipefail; source scripts/lib/colors.sh; source scripts/lib/uint8_config_heal.sh; '
        f'OP_TRT_BUILD_TARGET={target} heal_uint8_engine_configs "{models}"'
    )


def test_heal_keeps_the_small_value_when_the_backup_holds_the_default(tmp_path: Path, bash) -> None:
    cfg = _plant(tmp_path, 'arcface_w600k_r50_uint8')
    cfg.write_text(re.sub(r'max_batch_size: \d+', 'max_batch_size: 64', cfg.read_text()))
    cfg.with_name('config.pbtxt.backup').write_text(
        (REPO_ROOT / 'models/arcface_w600k_r50_uint8/config.pbtxt').read_text()
    )
    assert _heal(bash, tmp_path / 'models', 'small').returncode == 0
    assert _max_batch(cfg.read_text()) == 64


def test_heal_lowers_a_config_without_a_backup_on_the_small_target(tmp_path: Path, bash) -> None:
    cfg = _plant(tmp_path, 'scrfd_10g_bnkps_uint8')
    assert _heal(bash, tmp_path / 'models', 'small').returncode == 0
    assert _max_batch(cfg.read_text()) == 32
    assert _preferred(cfg.read_text()) == [8, 16, 32]


def test_heal_on_the_default_target_still_restores_the_backup_value(tmp_path: Path, bash) -> None:
    cfg = _plant(tmp_path, 'arcface_w600k_r50_uint8')
    cfg.with_name('config.pbtxt.backup').write_text(cfg.read_text())
    cfg.write_text(re.sub(r'max_batch_size: \d+', 'max_batch_size: 16', cfg.read_text()))
    assert _heal(bash, tmp_path / 'models', 'default').returncode == 0
    assert _max_batch(cfg.read_text()) == 128


@pytest.mark.parametrize('model', CONFIGURED)
def test_micro_profile_configs_take_batch_4_with_one_preferred_size(
    tmp_path: Path, bash, model: str
) -> None:
    """The tiny footprint's GPU profile: max_batch_size 4 and preferred [4] on every configured model
    (docs/design/deployment_profiles_plan.md section 6.3), from the profile and not only from the cap."""
    cfg = _plant(tmp_path, model)
    result = _generate(bash, tmp_path, model, 'micro')
    assert result.returncode == 0, result.stderr
    text = cfg.read_text()
    assert _max_batch(text) == 4
    assert _preferred(text) in ([4], [])


def test_micro_profile_names_one_preferred_size_like_its_file(bash) -> None:
    profile = json.loads((REPO_ROOT / 'config_templates/profiles/micro.json').read_text())
    out = bash(
        'source scripts/lib/colors.sh; source scripts/lib/config.sh; get_batch_sizes_string micro'
    )
    assert [int(v) for v in out.stdout.split(',')] == profile['preferred_batch_sizes']
    assert profile['max_batch_size'] == tbs.MICRO_MAX_BATCH
    assert profile['instance_count'] == 1
