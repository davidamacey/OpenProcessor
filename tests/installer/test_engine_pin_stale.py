"""An engine built from an older pin is stale, the upgrade rebuilds it, and a rebuild that
cannot run says so (the PP-OCRv6 medium pin of 4 December that an upgraded install never served).

The hash of the ONNX cannot tell a changed pin: an ONNX outside the install dir is recorded as
"-", and a pinned ONNX that is not downloaded yet has no hash. The stamp therefore names the
ONNX it was built from (the onnx= token), and the OCR pair carries a recipe so a stamp written
before the token (it could come from any earlier OCR pin) is stale once.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from installer_harness import REPO_ROOT
from test_cli_project import cli
from test_engine_stamps import ENGINES, GROUPS, OCR_DET, OCR_REC, _installed, _onnx_rel, _row, _rows
from test_model_setup import LIB, STAMP_STUBS


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst

# What an install built by the w13 images holds for the OCR pair: the ONNX is outside the install
# dir ("-"), the flags carry neither a recipe nor an onnx= token.
W13_DET = f'{OCR_DET}\tfp32\t\tv110100\t8.6\t-\ttrt-python-api fp32 input=uint8 target=default workspace=4G\n'
W13_REC = f'{OCR_REC}\tfp32\t\tv110100\t8.6\t-\ttrt-python-api fp32 input=uint8 target=default workspace=8G\n'
SMALL_DET = 'pytorch_models/paddleocr/ppocrv6_det_small.onnx'
MEDIUM_DET = _onnx_rel(OCR_DET)
FAILING_DC = 'dc() { echo "$*" >> "$OP_DIR/dc.log"; echo "export step failed"; return 1; }; '
REBUILDING_DC = 'dc() { echo "$*" >> "$OP_DIR/dc.log"; return 0; }; '
NO_SLEEP = 'sleep() { :; }; '


def _w13_ocr(tmp_path: Path) -> str:
    """The OCR group as an upgraded w13 install has it: engines READY, stamps from the old pin, and
    the pinned medium ONNX not on the host."""
    prelude = _installed(tmp_path, 'ocr', {OCR_DET: W13_DET, OCR_REC: W13_REC})
    for rel, _ in ENGINES['ocr'].values():
        (tmp_path / rel).unlink()
    return prelude + NO_SLEEP


def _stale_why(bash, prelude: str, model: str, rel: str) -> tuple[int, str]:
    out = bash(prelude + f'model_setup_stamp_stale {model} {rel}; echo "rc=$?"').stdout
    why, _, rc = out.rpartition('rc=')
    return int(rc), why.strip()


@pytest.mark.parametrize('group', GROUPS)
def test_a_pin_change_marks_the_engine_stale(tmp_path: Path, bash, group: str) -> None:
    model, (rel, _) = next(iter(ENGINES[group].items()))
    old = 'pytorch_models/an_earlier_pin.onnx'
    stamps = {model: _row(model, ENGINES[group][model][1], sha='-', onnx=old)}
    prelude = _installed(tmp_path, group, stamps)
    (tmp_path / rel).unlink()  # the pinned ONNX is not downloaded: only the name can tell
    rc, why = _stale_why(bash, prelude, model, rel)
    assert rc == 0
    assert why == f'built from an_earlier_pin.onnx, this release pins {rel.rsplit("/", 1)[-1]}'


@pytest.mark.parametrize('group', GROUPS)
def test_the_stamp_of_the_pinned_onnx_stays_current_without_the_file(
    tmp_path: Path, bash, group: str
) -> None:
    model, (rel, precision) = next(iter(ENGINES[group].items()))
    prelude = _installed(tmp_path, group, {model: _row(model, precision, sha='-')})
    (tmp_path / rel).unlink()
    assert _stale_why(bash, prelude, model, rel)[0] == 1


@pytest.mark.parametrize('model', [OCR_DET, OCR_REC])
def test_a_w13_ocr_stamp_is_stale_though_no_hash_can_say(tmp_path: Path, bash, model: str) -> None:
    prelude = _w13_ocr(tmp_path)
    rc, why = _stale_why(bash, prelude, model, _onnx_rel(model))
    assert rc == 0
    assert why == 'exported by recipe none, now ppocrv6-medium-v1'


def test_the_upgrade_rebuilds_a_stale_ocr_group_and_stamps_the_pin(tmp_path: Path, bash) -> None:
    prelude = _w13_ocr(tmp_path) + REBUILDING_DC
    out = bash(prelude + 'model_setup_run_groups core ocr; echo "rc=$?"')
    assert 'group ocr: engine stamp is stale' in out.stdout
    assert 'skipped' not in out.stdout
    assert 'rc=0' in out.stdout
    steps = (tmp_path / 'dc.log').read_text()
    assert 'export_paddleocr_det.py' in steps
    assert 'export_paddleocr_rec.py' in steps


def test_a_rebuild_records_the_pin_so_the_next_upgrade_skips(tmp_path: Path, bash) -> None:
    # the stamp step runs for real: after it the ledger names the medium ONNX
    prelude = _w13_ocr(tmp_path) + REBUILDING_DC
    stamped = bash(prelude + 'model_setup_run_group ocr; echo "rc=$?"')
    assert 'rc=0' in stamped.stdout
    for model in (OCR_DET, OCR_REC):
        assert f' onnx={_onnx_rel(model)}' in _rows(tmp_path)[model][6]
        assert 'recipe=ppocrv6-medium-v1' in _rows(tmp_path)[model][6]
    again = bash(prelude + 'model_setup_run_group ocr; echo "rc=$?"')
    assert 'up to date, skipped' in again.stdout


def test_a_failed_rebuild_keeps_the_old_engine_and_says_how_to_repair(tmp_path: Path, bash) -> None:
    prelude = _w13_ocr(tmp_path) + FAILING_DC
    before = (tmp_path / '.install' / 'precision.tsv').read_text()
    done = bash(prelude + 'model_setup_run_group ocr; echo "rc=$?"')
    out = done.stdout + done.stderr
    assert 'rc=4' in done.stdout
    assert f'stale: {OCR_DET} (exported by recipe none, now ppocrv6-medium-v1)' in out
    assert f'stale: {OCR_REC}' in out
    assert 'rebuild it with: ./openprocessor models repair --only ocr' in out
    assert (tmp_path / '.install' / 'precision.tsv').read_text() == before
    assert re.search(r'^ocr\tstale\t', (tmp_path / '.install' / 'groups.tsv').read_text(), re.M)


def test_the_run_of_all_groups_completes_with_the_stale_group_named(tmp_path: Path, bash) -> None:
    prelude = _w13_ocr(tmp_path) + FAILING_DC
    out = bash(
        prelude + 'model_setup_run_groups core ocr > "$OP_DIR/run.out"; echo "rc=$?"; '
        'echo "stale=[$MODEL_SETUP_STALE_GROUPS]"'
    ).stdout
    assert 'rc=0' in out
    assert 'stale=[ocr]' in out
    assert (tmp_path / 'run.out').read_text().strip().endswith('failed_groups=')


def test_a_failed_first_build_is_still_a_failure(tmp_path: Path, bash) -> None:
    # no engine was serving: nothing to keep
    (tmp_path / '.install').mkdir()
    prelude = (
        f'source {LIB}; OP_DIR="{tmp_path}"; {STAMP_STUBS} {NO_SLEEP}'
        'triton_model_ready() { return 1; }; ' + FAILING_DC
    )
    out = bash(prelude + 'model_setup_run_group ocr; echo "rc=$?"').stdout
    assert 'rc=1' in out
    assert re.search(r'^ocr\tfailed\t', (tmp_path / '.install' / 'groups.tsv').read_text(), re.M)


def test_a_failed_rebuild_with_the_old_engine_not_serving_is_a_failure(
    tmp_path: Path, bash
) -> None:
    prelude = _w13_ocr(tmp_path) + FAILING_DC
    # the preload finds the engine on disk, but Triton does not hold it once the rebuild failed
    prelude += 'triton_model_ready() { [[ ! -e "$OP_DIR/dc.log" ]]; }; '
    assert 'rc=1' in bash(prelude + 'model_setup_run_group ocr; echo "rc=$?"').stdout


def test_the_engine_report_names_current_stale_and_missing(tmp_path: Path, bash) -> None:
    stamps = {OCR_DET: W13_DET, OCR_REC: _row(OCR_REC, 'fp32')}
    prelude = _installed(tmp_path, 'ocr', stamps)
    prelude += 'triton_model_ready() { return 0; }; '
    (tmp_path / 'models' / 'scrfd_10g_bnkps').mkdir(parents=True)
    out = bash(prelude + 'model_setup_engine_report ocr faces').stdout.splitlines()
    rows = [line.split('\t') for line in out]
    by_model = {r[1]: r[2:] for r in rows}
    assert by_model[OCR_DET] == ['stale', 'exported by recipe none, now ppocrv6-medium-v1']
    assert by_model[OCR_REC] == ['current', '']
    assert by_model['scrfd_10g_bnkps'] == ['missing', 'no engine file']
    assert {r[0] for r in rows if r[1] == OCR_DET} == {'ocr'}


def _ledger(inst: Path, stamps: str) -> None:
    (inst / '.install').mkdir(exist_ok=True)
    (inst / '.install' / 'precision.tsv').write_text(stamps)
    for model in (OCR_DET, OCR_REC):
        plan = inst / 'models' / model / '1' / 'model.plan'
        plan.parent.mkdir(parents=True, exist_ok=True)
        plan.write_text('x')


def test_models_status_says_stale_and_the_repair_command(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('health_down')
    _ledger(inst, W13_DET + _row(OCR_REC, 'fp32'))
    done = cli(shimmed, inst, 'models', 'status')
    out = re.sub(r'\x1b\[[0-9;]*m', '', done.stdout)
    assert 'Engines against this release:' in out
    assert (
        f'[STALE] {OCR_DET}: exported by recipe none, now ppocrv6-medium-v1. '
        'It keeps serving its old build; run ./openprocessor models repair --only ocr'
    ) in out
    assert f'[CURRENT] {OCR_REC}' in out
    assert (
        '[MISSING] yolov11_small_trt_end2end: no engine file; run ./openprocessor models install --only yolo'
        in out
    )


def test_models_repair_reports_a_group_whose_rebuild_failed(tmp_path: Path, bash) -> None:
    lib = tmp_path / 'lib'
    lib.mkdir()
    (lib / 'model_setup.sh').write_text(
        'model_setup_run_groups() { MODEL_SETUP_STALE_GROUPS=ocr; return 0; }\n'
    )
    (lib / 'uint8_config_heal.sh').write_text('heal_uint8_engine_configs() { :; }\n')
    out = bash(
        f'source {REPO_ROOT / "scripts/lib/cli_core.sh"}; '
        'eval "$(sed -n "/^_env_value() {/,/^}/p" '
        f'{REPO_ROOT / "openprocessor"})"; SCRIPT_DIR="{tmp_path}"; PROJECT_DIR="{tmp_path}"; '
        'dc() { :; }; log_info() { :; }; log_success() { echo SUCCESS; }; '
        'log_error() { echo "ERROR: $*"; }; cmd_models_install ocr; echo "rc=$?"'
    ).stdout
    assert 'rc=1' in out
    assert 'ERROR: the rebuild failed for: ocr; the old engines keep serving' in out
    assert 'SUCCESS' not in out


def test_the_summary_lists_a_stale_group_with_its_repair_command_not_as_failed(
    tmp_path: Path, bash
) -> None:
    (tmp_path / '.install').mkdir()
    (tmp_path / '.install' / 'groups.tsv').write_text('ocr\tstale\t12\nfaces\tok\t3\n')
    out = bash(
        f'source {REPO_ROOT / "scripts/lib/install_summary.sh"}; OP_DIR="{tmp_path}"; '
        'read_env_var() { echo 1; }; log_step() { :; }; _short_ref() { echo r; }; '
        '_has_tier() { return 1; }; is_loopback_ipv4() { return 0; }; log_warn() { :; }; '
        'OP_REAL_DIR=/x; INSTALL_REF=r; RESOLVED_MODE=m; IMAGE_MODE=i; OP_PROJECT=p; '
        'SELECTED_TIERS=core; HEALTH_RESULT=ok; OP_IMAGE_REPO=r; OP_IMAGE_TAG=t; '
        'OP_WITH_MONITORING=0; OP_DOCS_URL=; OP_BIND_ADDRESS=127.0.0.1; OP_NO_START=0; '
        'print_summary localhost'
    ).stdout
    assert 'STALE model groups' in out
    assert 'rebuild: ./openprocessor models repair --only ocr' in out
    assert 'Failed model groups' not in out


def _export_image_lines(tmp_path: Path, bash, docker_stub: str) -> str:
    (tmp_path / '.install').mkdir(exist_ok=True)
    return bash(
        f'source {REPO_ROOT / "scripts/lib/install_summary.sh"}; OP_DIR="{tmp_path}"; '
        f'{docker_stub}; '
        'read_env_var() { echo 1; }; log_step() { :; }; _short_ref() { echo r; }; '
        '_has_tier() { return 1; }; is_loopback_ipv4() { return 0; }; log_warn() { :; }; '
        'OP_REAL_DIR=/x; INSTALL_REF=r; RESOLVED_MODE=m; IMAGE_MODE=i; OP_PROJECT=p; '
        'SELECTED_TIERS=core; HEALTH_RESULT=ok; OP_IMAGE_REPO=r; OP_IMAGE_TAG=t; '
        'OP_WITH_MONITORING=0; OP_DOCS_URL=; OP_BIND_ADDRESS=127.0.0.1; OP_NO_START=0; '
        'print_summary localhost'
    ).stdout


def test_the_summary_prints_the_space_removing_the_export_image_frees(tmp_path: Path, bash) -> None:
    out = _export_image_lines(
        tmp_path, bash, 'docker() { [ "$1 $2" = "image inspect" ] && echo 12884901888; }'
    )
    assert 'docker image rm 1' in out
    assert 'frees about 12.0 GB' in out


def test_the_summary_still_names_the_command_when_the_size_is_unknown(tmp_path: Path, bash) -> None:
    out = _export_image_lines(tmp_path, bash, 'docker() { return 1; }')
    assert 'docker image rm 1' in out
    assert 'frees about' not in out
