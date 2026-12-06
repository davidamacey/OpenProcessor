"""Where the export container finds the ONNX asset set, and what an install does without one.

Order: the user's ``OP_ONNX_ASSET_SOURCE`` (shell, then ``.env``), then the ``onnx_assets/`` folder of the
release bundle (mounted at ``/app/onnx_assets``), then the release URL (the export script's own default).
A default install never fails for want of the set: the group is recorded ``unavailable`` and the summary
names the variable to set. Offline: ``dc`` is a stub.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import yaml
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

LIB = 'scripts/lib/model_setup.sh'
GROUP = 'identity_text_detector'


def _prelude(tmp: Path) -> str:
    return (
        f'source {LIB}; OP_DIR="{tmp}"; mkdir -p "{tmp}/.install"; sleep() {{ :; }}; '
        'unset OP_ONNX_ASSET_SOURCE; '
    )


def _source_env(bash, tmp: Path, extra: str = '') -> str:
    return bash(_prelude(tmp) + extra + ' _ms_onnx_source_env').stdout.strip()


def _bundle(tmp: Path) -> None:
    (tmp / 'onnx_assets').mkdir()
    (tmp / 'onnx_assets' / 'manifest.json').write_text('{}')


def test_the_bundle_copy_is_the_source_when_nothing_is_set(tmp_path: Path, bash) -> None:
    _bundle(tmp_path)
    assert _source_env(bash, tmp_path) == 'OP_ONNX_ASSET_SOURCE=/app/onnx_assets'


def test_the_shell_variable_wins_over_the_bundle_copy(tmp_path: Path, bash) -> None:
    _bundle(tmp_path)
    got = _source_env(bash, tmp_path, 'export OP_ONNX_ASSET_SOURCE=/app/pytorch_models/mine;')
    assert got == 'OP_ONNX_ASSET_SOURCE=/app/pytorch_models/mine'


def test_a_value_in_env_wins_over_the_bundle_copy_and_is_left_to_the_env_file(
    tmp_path: Path, bash
) -> None:
    _bundle(tmp_path)
    (tmp_path / '.env').write_text('OP_ONNX_ASSET_SOURCE=https://example.invalid/assets\n')
    assert _source_env(bash, tmp_path) == ''  # compose's env_file hands the .env value over


def test_with_neither_the_export_falls_back_to_the_release_url(tmp_path: Path, bash) -> None:
    assert _source_env(bash, tmp_path) == ''
    (tmp_path / 'onnx_assets').mkdir()  # an empty folder is not a set
    assert _source_env(bash, tmp_path) == ''


def test_the_source_reaches_the_export_container_as_an_environment_variable(
    tmp_path: Path, bash
) -> None:
    _bundle(tmp_path)
    script = (
        _prelude(tmp_path)
        + f'{"_ms_compute_cap() { echo 8.6; }; _ms_trt_version() { echo v110100; };"} '
        + f'dc() {{ echo "DC $*" >> "{tmp_path}/dc.log"; return 0; }}; '
        + '_ms_trt_env; _ms_export python /app/export/x.py'
    )
    bash(script)
    assert 'OP_ONNX_ASSET_SOURCE=/app/onnx_assets' in (tmp_path / 'dc.log').read_text()


def _group_script(tmp: Path, step_output: str, rc: int) -> str:
    return (
        _prelude(tmp)
        + '_ms_trt_env() { _MS_TRT_ENV=(); }; '
        + f'dc() {{ if [[ "$*" == *export_identity_text_detector* ]]; then echo "{step_output}" >&2; '
        + f'return {rc}; fi; return 0; }}; '
        + f'model_setup_run_groups core {GROUP}; echo "rc=$?"; '
        + 'echo "unavailable=${MODEL_SETUP_UNAVAILABLE_GROUPS:-}"'
    )


def _statuses(tmp: Path) -> dict[str, str]:
    rows = (tmp / '.install' / 'groups.tsv').read_text().splitlines()
    return dict(r.split('\t')[:2] for r in rows)


def test_an_install_without_the_set_reports_the_group_unavailable_and_does_not_fail(
    tmp_path: Path, bash
) -> None:
    out = bash(_group_script(tmp_path, 'ONNX assets unavailable: no such asset file', 3)).stdout
    assert 'failed_groups=\n' in out
    assert 'rc=0' in out
    assert f'unavailable={GROUP}' in out
    assert _statuses(tmp_path)[GROUP] == 'unavailable'


def test_a_real_failure_of_the_group_still_fails(tmp_path: Path, bash) -> None:
    out = bash(_group_script(tmp_path, 'ValueError: not the pinned file', 1)).stdout
    assert f'failed_groups={GROUP}' in out
    assert 'rc=1' in out
    assert _statuses(tmp_path)[GROUP] == 'failed'


def test_the_unavailable_marker_is_a_permanent_failure_with_a_hint(tmp_path: Path, bash) -> None:
    log = tmp_path / 'step.log'
    log.write_text('ONNX assets unavailable: x\n')
    got = bash(f'source {LIB}; classify_failure "{log}"').stdout.strip()
    assert got == 'permanent:assets_unavailable'
    assert 'OP_ONNX_ASSET_SOURCE' in bash(f'source {LIB}; permanent_hint {got}').stdout


def test_the_install_summary_names_the_variable_to_set() -> None:
    text = (REPO_ROOT / 'scripts/lib/install_summary.sh').read_text()
    assert '$2 != "unavailable"' in text
    assert 'OP_ONNX_ASSET_SOURCE' in text


def test_the_export_container_mounts_the_bundle_copy_read_only() -> None:
    compose = yaml.safe_load((REPO_ROOT / 'docker-compose.yml').read_text())
    assert './onnx_assets:/app/onnx_assets:ro' in compose['services']['model-export']['volumes']


def test_the_folder_is_made_by_the_installer_user_and_shipped_by_the_manifest(bash) -> None:
    assert 'onnx_assets' in (REPO_ROOT / 'scripts/lib/bind_dirs.sh').read_text()
    assert 'onnx_assets' in (REPO_ROOT / 'Makefile').read_text()
    manifest = (REPO_ROOT / 'release-manifest.txt').read_text().splitlines()
    assert 'onnx_assets/**\toptional' in manifest
