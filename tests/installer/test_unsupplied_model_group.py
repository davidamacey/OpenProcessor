"""What an install does when a group's model cannot be had here: the plate detector is not published, so an
install that supplied none reports the group ``unavailable`` and goes on. Offline: ``dc`` is a stub.

The weights of every other group come from the publisher's own files, converted on the machine
(``export/install_weights.py``); there is no release asset set to point the install at.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

LIB = 'scripts/lib/model_setup.sh'
GROUP = 'identity_text_detector'
MARKER = 'model unavailable'


def _prelude(tmp: Path) -> str:
    return f'source {LIB}; OP_DIR="{tmp}"; mkdir -p "{tmp}/.install"; sleep() {{ :; }}; '


def _group_script(tmp: Path, step_output: str, rc: int) -> str:
    return (
        _prelude(tmp)
        + f'dc() {{ if [[ "$*" == *install_weights.py*identity_text_detector* ]]; then echo "{step_output}" >&2; '
        + f'return {rc}; fi; return 0; }}; '
        + f'model_setup_run_groups core {GROUP}; echo "rc=$?"; '
        + 'echo "unavailable=${MODEL_SETUP_UNAVAILABLE_GROUPS:-}"'
    )


def _statuses(tmp: Path) -> dict[str, str]:
    rows = (tmp / '.install' / 'groups.tsv').read_text().splitlines()
    return dict(r.split('\t')[:2] for r in rows)


def test_an_install_without_the_detector_reports_the_group_unavailable_and_does_not_fail(
    tmp_path: Path, bash
) -> None:
    out = bash(_group_script(tmp_path, f'WARNING: {MARKER}: no detector supplied', 3)).stdout
    assert 'failed_groups=\n' in out
    assert 'rc=0' in out
    assert f'unavailable={GROUP}' in out
    assert _statuses(tmp_path)[GROUP] == 'unavailable'


def test_a_real_failure_of_the_group_still_fails(tmp_path: Path, bash) -> None:
    out = bash(_group_script(tmp_path, 'ERROR: x: convert failed: FAILED: shape', 1)).stdout
    assert f'failed_groups={GROUP}' in out
    assert 'rc=1' in out
    assert _statuses(tmp_path)[GROUP] == 'failed'


def test_the_unavailable_marker_is_a_permanent_failure_whose_hint_says_where_to_put_the_detector(
    tmp_path: Path, bash
) -> None:
    log = tmp_path / 'step.log'
    log.write_text(f'WARNING: {MARKER}: x\n')
    got = bash(f'source {LIB}; classify_failure "{log}"').stdout.strip()
    assert got == 'permanent:not_supplied'
    hint = bash(f'source {LIB}; permanent_hint {got}').stdout
    assert 'identity_text_detector.pt' in hint
    assert 'OP_ONNX_ASSET_SOURCE' not in hint


def test_no_installer_text_points_at_a_release_asset_set() -> None:
    for rel in (
        'scripts/lib/model_setup.sh',
        'scripts/lib/install_summary.sh',
        'scripts/lib/cli_core.sh',
        'scripts/setup.sh',
    ):
        text = (REPO_ROOT / rel).read_text()
        assert 'OP_ONNX_ASSET_SOURCE' not in text, rel
        assert 'asset set' not in text, rel


def test_the_summary_names_the_file_to_supply() -> None:
    text = (REPO_ROOT / 'scripts/lib/install_summary.sh').read_text()
    assert '$2 == "unavailable"' in text
    assert 'identity_text_detector.pt' in text


def test_the_yolo_group_installs_both_detectors_and_only_the_first_gates_readiness(bash) -> None:
    def run(script: str) -> list[str]:
        return bash(f'source {LIB}; {script}').stdout.split()

    assert run('model_setup_group_models yolo') == [
        'yolov11_small_trt_end2end',
        'yolo26_small_trt',
    ]
    required = bash(f'source {LIB}; model_setup_required_models "core"').stdout.strip().split(',')
    assert 'yolov11_small_trt_end2end' in required
    assert 'yolo26_small_trt' not in required


def test_the_video_group_fetches_its_sources_before_it_exports(bash) -> None:
    steps = bash(
        f'source {LIB}; _rec() {{ shift; echo "$*"; }}; _ms_run_group_steps video _rec'
    ).stdout
    fetch = steps.index('--sources-only')
    assert fetch < steps.index('video_models.py')
    assert 'yolo26_small_trt' in steps[fetch:]
    assert 'scrfd_10g_bnkps' in steps[fetch:]
