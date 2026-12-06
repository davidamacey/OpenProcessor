"""Unit tests for scripts/lib/model_setup.sh's retry classifier and skip
logic (installer plan section 9.2, last paragraph)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING

from compose._helpers import default_triton_preload
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path


LIB = 'scripts/lib/model_setup.sh'
FP32_FACE_MODELS = {'scrfd_10g_bnkps', 'arcface_w600k_r50'}
UINT8_FACE_MODELS = {'scrfd_10g_bnkps_uint8', 'arcface_w600k_r50_uint8'}
FACE_MODELS = FP32_FACE_MODELS | UINT8_FACE_MODELS


def _source(extra: str) -> str:
    return f'set -euo pipefail; source {LIB}; {extra}'


def test_classify_failure_transient(tmp_path: Path, bash) -> None:
    log = tmp_path / 'step.log'
    log.write_text('some noise\nCUDA initialization failure: error 100\nmore noise\n')
    result = bash(_source(f'classify_failure "{log}"'))
    assert result.returncode == 0
    assert result.stdout.strip() == 'transient'


def test_classify_failure_permanent_module_not_found(tmp_path: Path, bash) -> None:
    log = tmp_path / 'step.log'
    log.write_text("Traceback ...\nModuleNotFoundError: No module named 'core'\n")
    result = bash(_source(f'classify_failure "{log}"'))
    assert result.stdout.strip() == 'permanent:stale_image'


def test_classify_failure_permanent_gated(tmp_path: Path, bash) -> None:
    log = tmp_path / 'step.log'
    log.write_text('huggingface_hub.utils.GatedRepoError: access denied\n')
    result = bash(_source(f'classify_failure "{log}"'))
    assert result.stdout.strip() == 'permanent:gated'


def test_classify_failure_unknown(tmp_path: Path, bash) -> None:
    log = tmp_path / 'step.log'
    log.write_text('something totally unrelated blew up\n')
    result = bash(_source(f'classify_failure "{log}"'))
    assert result.stdout.strip() == 'unknown'


def test_permanent_hint_matches_class(bash) -> None:
    result = bash(_source('permanent_hint "permanent:stale_image"'))
    assert 'repair --images' in result.stdout


def test_retry_step_retries_on_transient_then_succeeds(tmp_path: Path, bash) -> None:
    # A fake step that fails once with a transient signature, then succeeds.
    marker = tmp_path / 'attempt_count'
    fake_step = tmp_path / 'fake_step.sh'
    fake_step.write_text(
        '#!/bin/bash\n'
        f'count_file="{marker}"\n'
        'n=$(cat "$count_file" 2>/dev/null || echo 0)\n'
        'n=$((n + 1))\n'
        'echo "$n" > "$count_file"\n'
        'if [[ "$n" -lt 2 ]]; then\n'
        '  echo "CUDA initialization failure: error 100" >&2\n'
        '  exit 1\n'
        'fi\n'
        'echo ok\n'
    )
    fake_step.chmod(0o755)

    script = _source(
        f'MODEL_SETUP_LOGDIR="{tmp_path}/logs" retry_step fake_transient 3 -- bash "{fake_step}"'
    )
    # Backoff is 15s/45s; patch sleep away for a fast test.
    script = f'sleep() {{ :; }}; {script}'
    result = bash(script)
    assert result.returncode == 0, result.stderr
    assert marker.read_text().strip() == '2'


def test_retry_step_no_retry_on_permanent(tmp_path: Path, bash) -> None:
    marker = tmp_path / 'attempt_count'
    fake_step = tmp_path / 'fake_step.sh'
    fake_step.write_text(
        '#!/bin/bash\n'
        f'count_file="{marker}"\n'
        'n=$(cat "$count_file" 2>/dev/null || echo 0)\n'
        'n=$((n + 1))\n'
        'echo "$n" > "$count_file"\n'
        'echo "ModuleNotFoundError: No module named \'core\'" >&2\n'
        'exit 1\n'
    )
    fake_step.chmod(0o755)

    script = _source(
        f'MODEL_SETUP_LOGDIR="{tmp_path}/logs" retry_step fake_permanent 3 -- bash "{fake_step}"'
    )
    script = f'sleep() {{ :; }}; {script}'
    result = bash(script)
    assert result.returncode != 0
    assert marker.read_text().strip() == '1'


def test_retry_step_unknown_gets_exactly_one_retry(tmp_path: Path, bash) -> None:
    marker = tmp_path / 'attempt_count'
    fake_step = tmp_path / 'fake_step.sh'
    fake_step.write_text(
        '#!/bin/bash\n'
        f'count_file="{marker}"\n'
        'n=$(cat "$count_file" 2>/dev/null || echo 0)\n'
        'n=$((n + 1))\n'
        'echo "$n" > "$count_file"\n'
        'echo "totally unrelated failure" >&2\n'
        'exit 1\n'
    )
    fake_step.chmod(0o755)

    script = _source(
        f'MODEL_SETUP_LOGDIR="{tmp_path}/logs" retry_step fake_unknown 5 -- bash "{fake_step}"'
    )
    script = f'sleep() {{ :; }}; {script}'
    result = bash(script)
    assert result.returncode != 0
    # One retry: two total attempts, then the group fails.
    assert marker.read_text().strip() == '2'


def test_group_should_skip_true_when_outputs_exist_and_models_are_ready(
    tmp_path: Path, bash
) -> None:
    out1 = tmp_path / 'a.plan'
    out1.write_text('x')

    script = _source(
        f'triton_model_ready() {{ return 0; }}; '
        f'group_should_skip "{out1}" "m1 m2" && echo SKIP || echo RUN'
    )
    assert bash(script).stdout.strip() == 'SKIP'


def test_group_should_skip_false_when_a_model_is_not_ready(tmp_path: Path, bash) -> None:
    out1 = tmp_path / 'a.plan'
    out1.write_text('x')

    script = _source(
        f'triton_model_ready() {{ [[ "$1" == m1 ]]; }}; '
        f'group_should_skip "{out1}" "m1 m2" && echo SKIP || echo RUN'
    )
    assert bash(script).stdout.strip() == 'RUN'


def test_group_should_skip_false_when_output_missing(tmp_path: Path, bash) -> None:
    script = _source(f'group_should_skip "{tmp_path}/missing.plan" "" && echo SKIP || echo RUN')
    assert bash(script).stdout.strip() == 'RUN'


def test_classify_failure_ignores_a_bare_403_count(tmp_path: Path, bash) -> None:
    log = tmp_path / 'step.log'
    log.write_text('downloaded 403 files in 12s\n')
    assert bash(_source(f'classify_failure "{log}"')).stdout.strip() == 'unknown'


def test_classify_failure_http_auth_errors_are_gated(tmp_path: Path, bash) -> None:
    for text in (
        'urllib.error.HTTPError: HTTP Error 403: Forbidden',
        'requests.exceptions.HTTPError: 401 Client Error: Unauthorized for url',
        'huggingface_hub: status code 403',
    ):
        log = tmp_path / 'step.log'
        log.write_text(text + '\n')
        assert bash(_source(f'classify_failure "{log}"')).stdout.strip() == 'permanent:gated', text


def test_retry_step_leaves_the_callers_errexit_alone(tmp_path: Path, bash) -> None:
    off = bash(
        f'source {LIB}; MODEL_SETUP_LOGDIR="{tmp_path}" retry_step ok 1 -- true; '
        '[[ $- == *e* ]] && echo ON || echo OFF'
    )
    assert off.stdout.strip().splitlines()[-1] == 'OFF'
    on = bash(
        f'set -e; source {LIB}; MODEL_SETUP_LOGDIR="{tmp_path}" retry_step ok 1 -- true; '
        '[[ $- == *e* ]] && echo ON || echo OFF'
    )
    assert on.stdout.strip().splitlines()[-1] == 'ON'


def test_step_logs_are_private_and_redacted(tmp_path: Path, bash) -> None:
    secret = 'hf_ABCDEFGHIJKLMNOP'  # gitleaks:allow
    result = bash(
        f'source {LIB}; OP_DIR="{tmp_path}" retry_step leaky 1 -- '
        f'bash -c \'echo "token {secret}"; echo "Authorization: Bearer abc"; echo "X_API_KEY=zzz"\''
    )
    assert result.returncode == 0, result.stderr
    log = tmp_path / '.install' / 'logs' / 'leaky.log'
    text = log.read_text()
    assert secret not in text
    assert 'Bearer abc' not in text
    assert 'zzz' not in text
    assert (log.stat().st_mode & 0o777) == 0o600
    assert (log.parent.stat().st_mode & 0o777) == 0o700


def test_step_logs_never_default_to_the_working_directory(tmp_path: Path, bash) -> None:
    result = bash(
        f'cd "{tmp_path}"; source {LIB}; unset OP_DIR MODEL_SETUP_LOGDIR; retry_step x 1 -- true'
    )
    assert result.returncode != 0
    assert not (tmp_path / 'x.log').exists()


def test_groups_follow_the_tiers(bash) -> None:
    core = bash(_source('model_setup_groups_for_tiers "core"')).stdout.split()
    assert core == [
        'preflight',
        'base',
        'yolo',
        'faces',
        'ocr',
        'identity_text_detector',
        'identity_text',
        'pe',
    ]
    cur = bash(_source('model_setup_groups_for_tiers "core curation"')).stdout.split()
    assert cur == core
    only = bash(_source('model_setup_groups_for_tiers "curation"')).stdout.split()
    assert only == ['pe']


def test_mobileclip_installs_only_when_the_core_encoder_is_chosen(bash) -> None:
    chosen = bash(
        _source('OP_CORE_ENCODER=mobileclip model_setup_groups_for_tiers "core"')
    ).stdout.split()
    assert chosen == [
        'preflight',
        'base',
        'yolo',
        'mobileclip',
        'faces',
        'ocr',
        'identity_text_detector',
        'identity_text',
    ]
    explicit = bash(
        _source('OP_CORE_ENCODER=pe model_setup_groups_for_tiers "core"')
    ).stdout.split()
    assert 'mobileclip' not in explicit
    curation = bash(
        _source('OP_CORE_ENCODER=mobileclip model_setup_groups_for_tiers "curation"')
    ).stdout.split()
    assert curation == ['pe']


def test_required_models_follow_the_core_encoder(bash) -> None:
    default = bash(_source('model_setup_required_models "core"')).stdout.strip().split(',')
    assert 'pe_image_encoder' in default
    assert not {m for m in default if m.startswith('mobileclip2')}
    chosen = (
        bash(_source('OP_CORE_ENCODER=mobileclip model_setup_required_models "core"'))
        .stdout.strip()
        .split(',')
    )
    assert {'mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder'} <= set(chosen)
    assert not {m for m in chosen if m.startswith('pe_')}


def test_a_core_encoder_that_is_not_known_fails_the_group_list(bash) -> None:
    result = bash(_source('OP_CORE_ENCODER=clip model_setup_groups_for_tiers "core"'))
    assert result.returncode != 0
    assert 'OP_CORE_ENCODER=clip: not one of pe, mobileclip' in result.stderr


def test_the_mobileclip_group_downloads_its_weights_before_the_export() -> None:
    steps = (REPO_ROOT / LIB).read_text()
    download = steps.index('download_model mobileclip_s2.pt')
    assert download < steps.index('/app/export/export_mobileclip_image_encoder.py')
    essential = (REPO_ROOT / 'scripts/lib/download.sh').read_text()
    listed = essential.split('local models=(', 1)[1].split(')', 1)[0]
    assert 'mobileclip_s2.pt' not in listed


def test_a_failed_group_does_not_stop_later_groups(tmp_path: Path, bash) -> None:
    script = (
        f'source {LIB}; OP_DIR="{tmp_path}"; mkdir -p "{tmp_path}/.install"; sleep() {{ :; }}; '
        'triton_load_and_wait() { return 0; }; '
        'dc() { if [[ "$*" == *export_mobileclip_image* ]]; then echo "ModuleNotFoundError: x"; return 1; fi; return 0; }; '
        'export OP_CORE_ENCODER=mobileclip; model_setup_run_groups "core"; echo "rc=$?"'
    )
    result = bash(script)
    assert 'failed_groups=mobileclip' in result.stdout
    assert 'rc=1' in result.stdout
    statuses = dict(
        ln.split('\t')[:2] for ln in (tmp_path / '.install' / 'groups.tsv').read_text().splitlines()
    )
    assert statuses['mobileclip'] == 'failed'
    assert statuses['faces'] == statuses['ocr'] == 'ok'


def test_classify_failure_trt_cuda_init_error_2_is_oom(tmp_path: Path, bash) -> None:
    """TensorRT's message when the card is full (#111): not a transient race."""
    log = tmp_path / 'step.log'
    log.write_text(
        '[TRT] [E] createInferBuilder: Error Code 6: API Usage Error '
        '(CUDA initialization failure with error: 2. Please check your CUDA installation)\n'
    )
    assert bash(_source(f'classify_failure "{log}"')).stdout.strip() == 'permanent:oom'


def test_classify_failure_cuda_init_other_errors_stay_transient(tmp_path: Path, bash) -> None:
    for text in (
        'CUDA initialization failure with error: 100\n',
        'CUDA initialization failure with error: 205\n',
    ):
        log = tmp_path / 'step.log'
        log.write_text(text)
        assert bash(_source(f'classify_failure "{log}"')).stdout.strip() == 'transient', text


def test_retry_step_does_not_retry_an_export_oom(tmp_path: Path, bash) -> None:
    marker = tmp_path / 'attempt_count'
    fake_step = tmp_path / 'fake_step.sh'
    fake_step.write_text(
        '#!/bin/bash\n'
        f'count_file="{marker}"\n'
        'n=$(cat "$count_file" 2>/dev/null || echo 0)\n'
        'echo $((n + 1)) > "$count_file"\n'
        'echo "[TRT] [E] createInferBuilder: CUDA initialization failure with error: 2" >&2\n'
        'exit 1\n'
    )
    fake_step.chmod(0o755)
    script = _source(
        f'MODEL_SETUP_LOGDIR="{tmp_path}/logs" retry_step yolo_export 3 -- bash "{fake_step}"'
    )
    result = bash(f'sleep() {{ :; }}; {script}')
    assert result.returncode != 0
    assert marker.read_text().strip() == '1'
    assert 'permanent failure (oom)' in result.stdout + result.stderr
    assert '--gpu-plan' in result.stdout + result.stderr


# ---- PE precision fallback must be loud, recorded and never a clean success ----

FP16_TRT_ERROR = (
    '[E] Error[4]: ITensor::getDimensions: Error Code 4: API Usage Error '
    '(/visual/Einsum: IEinsumLayer must have all inputs of same type.)'
)


STAMP_STUBS = '_ms_compute_cap() { echo 8.6; }; _ms_trt_version() { echo v110100; }; '
ONNX_BYTES = b'pe-onnx-v1'
ONNX_SHA = hashlib.sha256(ONNX_BYTES).hexdigest()


def _put_onnx(tmp_path: Path, data: bytes = ONNX_BYTES) -> None:
    (tmp_path / 'pytorch_models').mkdir(exist_ok=True)
    (tmp_path / 'pytorch_models' / 'pe_image_encoder.onnx').write_bytes(data)


def _pe_group_script(tmp_path: Path, *, fp16_build_fails: bool) -> str:
    """Runs the real `pe` group with dc() standing in for docker compose:
    the plan build fails on the FP16-baked ONNX (first call) when asked to, and
    succeeds once the FP32 ONNX has been copied into place."""
    fail = 'true' if fp16_build_fails else 'false'
    _put_onnx(tmp_path)
    return (
        f'source {LIB}; OP_DIR="{tmp_path}"; mkdir -p "{tmp_path}/.install"; sleep() {{ :; }}; '
        'triton_load_and_wait() { return 0; }; '
        f'{STAMP_STUBS} '
        'fp32_staged=0; '
        'dc() { '
        '  if [[ "$*" == *"cp /app/pytorch_models/pe_image_encoder.onnx"* ]]; then touch "$OP_DIR/fp32_staged"; fi; '
        f'  if [[ "$*" == *build_pe_engine* && {fail} == true && ! -e "$OP_DIR/fp32_staged" ]]; then '
        f"    echo '{FP16_TRT_ERROR}'; return 1; "
        '  fi; return 0; }; '
        'model_setup_run_group pe; echo "rc=$?"'
    )


def test_pe_fp32_fallback_warns_loudly_and_is_recorded_as_degraded(tmp_path: Path, bash) -> None:
    result = bash(_pe_group_script(tmp_path, fp16_build_fails=True))
    out = result.stdout + result.stderr
    assert 'rc=0' in out  # the FP32 engine is kept: better than none
    assert '[WARN]' in out
    assert 'pe_image_encoder' in out
    assert 'FP32' in out
    assert 'IEinsumLayer must have all inputs of same type' in out  # the reason
    assert 'throughput' in out  # the consequence
    assert 'models install --only pe' in out
    statuses = dict(
        ln.split('\t')[:2] for ln in (tmp_path / '.install' / 'groups.tsv').read_text().splitlines()
    )
    assert statuses['pe'] == 'degraded'
    model, precision, reason = (
        (tmp_path / '.install' / 'precision.tsv').read_text().rstrip().split('\t')[:3]
    )
    assert (model, precision) == ('pe_image_encoder', 'fp32_fallback')
    assert 'IEinsumLayer' in reason


def test_pe_fp16_build_is_a_clean_ok_with_no_warning(tmp_path: Path, bash) -> None:
    result = bash(_pe_group_script(tmp_path, fp16_build_fails=False))
    out = result.stdout + result.stderr
    assert 'rc=0' in out
    assert '[WARN]' not in out
    statuses = dict(
        ln.split('\t')[:2] for ln in (tmp_path / '.install' / 'groups.tsv').read_text().splitlines()
    )
    assert statuses['pe'] == 'ok'
    assert (tmp_path / '.install' / 'precision.tsv').read_text().split('\t')[:2] == [
        'pe_image_encoder',
        'fp16',
    ]


def test_a_degraded_group_is_not_skipped_as_up_to_date(tmp_path: Path, bash) -> None:
    models = tmp_path / 'models'
    (models / 'pe_image_encoder' / '1').mkdir(parents=True)
    (models / 'pe_image_encoder' / '1' / 'model.plan').write_text('x')
    (models / 'pe_crop_encoder' / '1').mkdir(parents=True)
    (models / 'pe_crop_encoder' / '1' / 'model.plan').write_text('x')
    (models / 'pe_text_encoder' / '1').mkdir(parents=True)
    (models / 'pe_text_encoder' / '1' / 'model.plan').write_text('x')
    (tmp_path / '.install').mkdir()
    _put_onnx(tmp_path)
    (tmp_path / 'pytorch_models' / 'pe_crop_encoder.onnx').write_bytes(ONNX_BYTES)
    (tmp_path / '.install' / 'precision.tsv').write_text(_pe_stamps())
    base = (
        f'source {LIB}; OP_DIR="{tmp_path}"; {STAMP_STUBS}'
        'triton_model_ready() { return 0; }; triton_load_and_wait() { return 0; }; '
        'dc() { echo STEP-RAN; return 0; }; '
    )
    (tmp_path / '.install' / 'groups.tsv').write_text('pe\tok\t5\n')
    assert 'up to date, skipped' in bash(base + 'model_setup_run_group pe').stdout
    (tmp_path / '.install' / 'groups.tsv').write_text('pe\tdegraded\t5\n')
    rerun = bash(base + 'model_setup_run_group pe').stdout
    assert 'skipped' not in rerun
    assert 'STEP-RAN' not in rerun  # step output goes to the step log...
    assert 'step pe_weights: ok' in rerun  # ...but the steps did run again


def test_precision_report_lists_only_non_fp16_models(tmp_path: Path, bash) -> None:
    (tmp_path / '.install').mkdir()
    (tmp_path / '.install' / 'precision.tsv').write_text(
        'yolo\tfp16\t\npe_image_encoder\tfp32_fallback\tIEinsumLayer mismatch\n'
    )
    out = bash(f'source {LIB}; OP_DIR="{tmp_path}" model_setup_precision_report').stdout
    assert out.strip() == 'pe_image_encoder\tfp32_fallback\tIEinsumLayer mismatch'


# ---- build stamp: what was built, for which GPU, from which ONNX ----


def test_pe_build_records_a_full_stamp(tmp_path: Path, bash) -> None:
    bash(_pe_group_script(tmp_path, fp16_build_fails=False))
    row = (tmp_path / '.install' / 'precision.tsv').read_text().rstrip().split('\t')
    assert row[:2] == ['pe_image_encoder', 'fp16']
    assert row[3:6] == ['v110100', '8.6', ONNX_SHA]
    assert 'opt8' in row[6]


def _installed_pe(tmp_path: Path, *, stamp: str | None) -> str:
    """An installed, READY, up-to-date-looking PE group; returns the bash prelude."""
    models = tmp_path / 'models'
    for rel in (
        'pe_image_encoder/1/model.plan',
        'pe_crop_encoder/1/model.plan',
        'pe_text_encoder/1/model.plan',
    ):
        (models / rel).parent.mkdir(parents=True, exist_ok=True)
        (models / rel).write_text('x')
    (tmp_path / '.install').mkdir(exist_ok=True)
    (tmp_path / '.install' / 'groups.tsv').write_text('pe\tok\t5\n')
    if stamp is not None:
        (tmp_path / '.install' / 'precision.tsv').write_text(stamp)
    _put_onnx(tmp_path)
    (tmp_path / 'pytorch_models' / 'pe_crop_encoder.onnx').write_bytes(ONNX_BYTES)
    return (
        f'source {LIB}; OP_DIR="{tmp_path}"; {STAMP_STUBS}'
        'triton_model_ready() { return 0; }; triton_load_and_wait() { return 0; }; '
        'dc() { return 0; }; '
    )


def _stamp_row(
    *,
    precision: str = 'fp16',
    cc: str = '8.6',
    sha: str = ONNX_SHA,
    model: str = 'pe_image_encoder',
) -> str:
    workspace = 4 if model == 'pe_crop_encoder' else 8  # trt_settings.sh: only the frame PE gets 8
    return f'{model}\t{precision}\t\tv110100\t{cc}\t{sha}\tflags target=default workspace={workspace}G\n'


def _pe_stamps(**kw) -> str:
    """The stamps of an installed PE group: the frame and the crop encoder."""
    return _stamp_row(**kw) + _stamp_row(model='pe_crop_encoder', **kw)


def test_a_current_stamp_lets_the_group_skip(tmp_path: Path, bash) -> None:
    prelude = _installed_pe(tmp_path, stamp=_pe_stamps())
    assert 'up to date, skipped' in bash(prelude + 'model_setup_run_group pe').stdout


def test_a_stale_or_missing_stamp_forces_a_rebuild(tmp_path: Path, bash) -> None:
    cases = {
        'no build stamp': None,
        'compute capability 7.5': _pe_stamps(cc='7.5'),
        'ONNX changed': _pe_stamps(sha='0' * 64),
    }
    for reason, stamp in cases.items():
        prelude = _installed_pe(tmp_path, stamp=stamp)
        out = bash(prelude + 'model_setup_run_group pe')
        assert 'skipped' not in out.stdout, reason
        assert 'engine stamp is stale' in out.stdout, reason
        assert reason in out.stdout, reason
        assert 'step pe_weights: ok' in out.stdout, reason


def test_stamp_report_lists_every_stamped_engine(tmp_path: Path, bash) -> None:
    (tmp_path / '.install').mkdir()
    (tmp_path / '.install' / 'precision.tsv').write_text(_stamp_row())
    out = bash(f'source {LIB}; OP_DIR="{tmp_path}" model_setup_stamp_report').stdout
    assert out.strip() == f'pe_image_encoder\tfp16\tv110100\t8.6\t{ONNX_SHA[:12]}'


def _faces_off(extra: str) -> str:
    return _source(f'export OP_FACES_ENABLED=false; {extra}')


def test_faces_off_skips_the_faces_group(bash) -> None:
    got = bash(_faces_off('model_setup_groups_for_tiers "core"')).stdout.split()
    assert got == [
        'preflight',
        'base',
        'yolo',
        'ocr',
        'identity_text_detector',
        'identity_text',
        'pe',
    ]


def test_faces_off_leaves_the_face_models_out_of_the_required_list(bash) -> None:
    required = bash(_faces_off('model_setup_required_models "core"')).stdout.strip().split(',')
    assert 'yolov11_small_trt_end2end' in required
    assert not FACE_MODELS & set(required)


def test_faces_off_drops_exactly_the_face_models_from_the_setup_wait(bash) -> None:
    """Catches a substring filter: removing ``scrfd_10g_bnkps`` from ``scrfd_10g_bnkps_uint8``
    left ``_uint8``, a model setup then waited for and never saw."""
    script = (
        'set -euo pipefail; PROJECT_DIR=/nonexistent; export OP_FACES_ENABLED=false; '
        'source scripts/lib/setup_services.sh; _setup_required_models'
    )
    waited = bash(script).stdout.split()
    assert not FACE_MODELS & set(waited)
    assert all(m.startswith(('yolov11', 'pe_', 'paddleocr')) for m in waited)
    assert {'paddleocr_det_trt_uint8', 'paddleocr_rec_trt_uint8'} <= set(waited)
    on = bash(script.replace('=false', '=true')).stdout.split()
    assert set(on) >= UINT8_FACE_MODELS
    assert not FP32_FACE_MODELS & set(on)


def test_the_setup_wait_follows_the_core_encoder(bash) -> None:
    """A default install waits for the PE models it builds and not for MobileCLIP, which it
    does not build; OP_CORE_ENCODER=mobileclip waits for both MobileCLIP models instead of PE."""
    script = (
        'set -euo pipefail; PROJECT_DIR=/nonexistent; source scripts/lib/setup_services.sh; '
        '_setup_required_models'
    )
    default = bash(script).stdout.split()
    assert {'pe_image_encoder', 'pe_crop_encoder'} <= set(default)
    assert 'pe_text_encoder' not in default
    assert not {m for m in default if m.startswith('mobileclip2')}
    chosen = bash(f'export OP_CORE_ENCODER=mobileclip; {script}').stdout.split()
    assert {'mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder'} <= set(chosen)
    assert not {m for m in chosen if m.startswith('pe_')}


def test_a_malformed_faces_switch_fails_the_group_list(bash) -> None:
    result = bash(_source('OP_FACES_ENABLED=maybe model_setup_groups_for_tiers "core"'))
    assert result.returncode != 0
    assert 'OP_FACES_ENABLED=maybe: not a boolean' in result.stderr


def test_running_only_the_faces_group_with_faces_off_fails_without_touching_docker(
    tmp_path: Path, bash
) -> None:
    script = (
        f'source {LIB}; OP_DIR="{tmp_path}"; mkdir -p "{tmp_path}/.install"; '
        f'dc() {{ echo "DC $*" >> "{tmp_path}/dc.log"; return 0; }}; '
        'export OP_FACES_ENABLED=false; '
        'model_setup_run_groups "core" faces; echo "rc=$?"'
    )
    result = bash(script)
    assert 'failed_groups=faces' in result.stdout
    assert 'rc=1' in result.stdout
    assert not (tmp_path / 'dc.log').exists()


def test_the_faces_group_builds_stamps_and_loads_the_frame_engine_uint8_models(bash) -> None:
    uint8 = {'scrfd_10g_bnkps_uint8', 'arcface_w600k_r50_uint8'}
    models = bash(_source('model_setup_group_models faces')).stdout.split()
    assert uint8 <= set(models)
    outputs = bash(_source('OP_DIR=/op; model_setup_group_outputs faces')).stdout
    assert all(f'/op/models/{m}/1/model.plan' in outputs for m in uint8)
    engines = bash(_source('model_setup_group_engines faces')).stdout.splitlines()
    assert uint8 <= {row.split('\t')[0] for row in engines}
    steps = (REPO_ROOT / LIB).read_text()
    for exporter in ('export_face_recognition.py', 'export_scrfd.py'):
        assert f'/app/export/{exporter} --uint8' in steps


def test_the_uint8_face_models_are_required_and_generate_a_config(bash) -> None:
    required = bash(_source('model_setup_required_models "core"')).stdout.strip().split(',')
    assert set(required) >= UINT8_FACE_MODELS
    minimal = json.loads((REPO_ROOT / 'config_templates/profiles/minimal.json').read_text())
    assert {'scrfd_10g_bnkps_uint8', 'arcface_w600k_r50_uint8'} <= set(minimal['models'])
    configs = (REPO_ROOT / 'scripts/lib/config.sh').read_text()
    assert configs.count('scrfd_10g_bnkps_uint8') >= 2  # the case and generate_all_configs


def test_the_ocr_group_builds_stamps_and_loads_the_frame_engine_uint8_models(bash) -> None:
    uint8 = {'paddleocr_det_trt_uint8', 'paddleocr_rec_trt_uint8'}
    models = bash(_source('model_setup_group_models ocr')).stdout.split()
    assert uint8 == set(models)
    outputs = bash(_source('OP_DIR=/op; model_setup_group_outputs ocr')).stdout
    assert all(f'/op/models/{m}/1/model.plan' in outputs for m in uint8)
    engines = bash(_source('model_setup_group_engines ocr')).stdout.splitlines()
    assert uint8 <= {row.split('\t')[0] for row in engines}
    steps = (REPO_ROOT / LIB).read_text()
    for exporter in ('export_paddleocr_det.py', 'export_paddleocr_rec.py'):
        assert f'/app/export/{exporter} ||' in steps
        assert f'/app/export/{exporter} --uint8' not in steps


def test_the_uint8_ocr_models_generate_a_config_and_load_with_the_server() -> None:
    configs = (REPO_ROOT / 'scripts/lib/config.sh').read_text()
    assert configs.count('paddleocr_det_trt_uint8') >= 2  # the case and generate_all_configs
    compose = (REPO_ROOT / 'docker-compose.yml').read_text()
    default = re.search(r'- OP_TRITON_PRELOAD=\$\{OP_TRITON_PRELOAD:-([^}]*)\}', compose)
    assert default, 'docker-compose.yml has no OP_TRITON_PRELOAD default'
    preload = default.group(1).split(',')
    assert 'paddleocr_det_trt_uint8' in preload
    assert 'paddleocr_rec_trt_uint8' in preload


def test_the_fp32_face_pair_is_built_but_never_loaded_or_required(bash) -> None:
    """Nothing calls the FP32 pair (the frame engine runs the uint8 builds), and the compose
    default preload leaves it out, so a list that names it would hold /health red after the
    first restart of Triton. The plans stay built for a load on demand (``make load-face-models``)."""
    loaded = set(bash(_source('model_setup_group_models faces')).stdout.split())
    assert loaded == UINT8_FACE_MODELS
    required = set(bash(_source('model_setup_required_models "core"')).stdout.strip().split(','))
    assert not FP32_FACE_MODELS & required
    outputs = bash(_source('OP_DIR=/op; model_setup_group_outputs faces')).stdout
    assert all(f'/op/models/{m}/1/model.plan' in outputs for m in FP32_FACE_MODELS)


def test_every_model_the_installer_loads_or_requires_is_in_the_default_preload(bash) -> None:
    """A model the installer loads after its build but Triton does not preload is gone after the
    next restart; one it requires then keeps /health red."""
    preload = set(default_triton_preload())
    tiers = 'core curation'
    loaded = set(bash(_source(f'model_setup_all_models "{tiers}"')).stdout.split())
    required = set(
        bash(_source(f'model_setup_required_models "{tiers}"')).stdout.strip().split(',')
    )
    assert loaded <= preload, sorted(loaded - preload)
    assert required <= preload, sorted(required - preload)


def test_the_plate_reader_is_in_the_default_install_but_never_gates_readiness(bash) -> None:
    """Owner, 5 Dec 2026 (plate plan, "Owner answers"): the plate reader ships in the default install and reads
    beside PP-OCR. Without it PP-OCR reads alone, so like the detector and OCR it never holds /health red, and
    Triton preloads it so a restart keeps it (the standard footprint's preload is the compose default)."""
    groups = bash(_source('model_setup_groups_for_tiers "core"')).stdout.split()
    assert 'identity_text' in groups
    assert bash(_source('model_setup_group_models identity_text')).stdout.split() == [
        'identity_text_reader'
    ]
    required = bash(_source('model_setup_required_models "core"')).stdout.strip().split(',')
    assert 'identity_text_reader' not in required
    assert 'identity_text_reader' in default_triton_preload()
