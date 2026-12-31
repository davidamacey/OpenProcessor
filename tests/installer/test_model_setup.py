"""Unit tests for scripts/lib/model_setup.sh's retry classifier and skip
logic (installer plan section 9.2, last paragraph)."""

from __future__ import annotations

import importlib
import json
from typing import TYPE_CHECKING

import pytest
from compose._helpers import default_model_preload
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path


LIB = 'scripts/lib/model_setup.sh'
FP32_FACE_MODELS = {'scrfd_10g_bnkps', 'arcface_w600k_r50'}
UINT8_FACE_MODELS = {'scrfd_10g_bnkps_uint8', 'arcface_w600k_r50_uint8'}
EXPRESSION_MODELS = {'facemesh_v2', 'blendshape_v2'}
FACE_MODELS = FP32_FACE_MODELS | UINT8_FACE_MODELS | EXPRESSION_MODELS


def _source(extra: str) -> str:
    return f'set -euo pipefail; source {LIB}; {extra}'


def test_classify_failure_transient(tmp_path: Path, bash) -> None:
    log = tmp_path / 'step.log'
    log.write_text('some noise\nConnection reset by peer\nmore noise\n')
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


def test_a_file_the_model_store_lacks_is_permanent_and_the_hint_names_it(
    tmp_path: Path, bash, monkeypatch
) -> None:
    """The line ``export/source_fetch.py`` writes: a second attempt reads the same read-only folder."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / 'export'))
    source_fetch = importlib.import_module('source_fetch')
    model_store = importlib.import_module('model_store')
    monkeypatch.setattr(model_store, 'read_only', lambda folder: True)
    with pytest.raises(source_fetch.SourceError) as refused:
        source_fetch.fetch(source_fetch.SourceFile('yolo26s.pt', (), 'a' * 64), tmp_path)
    log = tmp_path / 'step.log'
    log.write_text(f'ERROR: yolo26_small: {refused.value}\n')

    assert bash(_source(f'classify_failure "{log}"')).stdout.strip() == 'permanent:store'
    hint = bash(_source(f'permanent_hint permanent:store "{log}"')).stdout
    assert f'{tmp_path}/yolo26s.pt is not there' in hint


def test_classify_failure_unknown(tmp_path: Path, bash) -> None:
    log = tmp_path / 'step.log'
    log.write_text('something totally unrelated blew up\n')
    result = bash(_source(f'classify_failure "{log}"'))
    assert result.stdout.strip() == 'unknown'


def test_permanent_hint_matches_class(bash) -> None:
    result = bash(_source('permanent_hint "permanent:stale_image"'))
    assert 'repair --images' in result.stdout


# What build_engines.py printed when the first install with --executor tensorrt failed the PE encoders
# (one JSON line per engine; a reason is a JSON string, its line breaks written as \\n).
ENGINE_BUILD_LINES = [
    {'model': 'yolov11_small_trt_end2end', 'precision': 'fp32', 'status': 'current', 'key': 'b8'},
    {
        'model': 'pe_image_encoder',
        'precision': 'fp32',
        'status': 'failed',
        'reason': 'ValidationError: 1 validation error for SourceEntry\nurl\n  String should have at '
        "least 1 character [type=string_too_short, input_value='', input_type=str]",
    },
    {
        'model': 'pe_crop_encoder',
        'precision': 'fp32',
        'status': 'failed',
        'reason': 'BuildError: the identity proof failed: "projected" differs by 0.2',
    },
]


def _engine_build_log(tmp_path: Path) -> Path:
    log = tmp_path / 'engines_build.log'
    log.write_text(
        '2026-12-11 06:15:17 | ERROR    | pe_image_encoder fp32: ValidationError\n'
        + ''.join(json.dumps(line) + '\n' for line in ENGINE_BUILD_LINES)
    )
    return log


def test_classify_failure_a_failed_engine_build_is_permanent(tmp_path: Path, bash) -> None:
    log = _engine_build_log(tmp_path)
    assert bash(_source(f'classify_failure "{log}"')).stdout.strip() == 'permanent:engine_build'


def test_a_current_engine_line_is_not_a_failed_build(tmp_path: Path, bash) -> None:
    log = tmp_path / 'engines_build.log'
    log.write_text(json.dumps(ENGINE_BUILD_LINES[0]) + '\nsomething unrelated\n')
    assert bash(_source(f'classify_failure "{log}"')).stdout.strip() == 'unknown'


def test_the_engine_build_hint_names_each_failed_model_and_its_reason(tmp_path: Path, bash) -> None:
    log = _engine_build_log(tmp_path)
    result = bash(_source(f'permanent_hint permanent:engine_build "{log}"'))
    hint = result.stdout
    assert 'pe_image_encoder fp32: ValidationError: 1 validation error for SourceEntry' in hint, (
        hint
    )
    assert 'pe_crop_encoder fp32: BuildError: the identity proof failed' in hint, hint
    assert 'yolov11_small_trt_end2end' not in hint
    assert str(log) in hint


BUILDER_TRACEBACK = (
    'Traceback (most recent call last):\n'
    '  File "/app/export/build_engines.py", line 412, in <module>\n'
    '    main()\n'
    '  File "/opt/modelopt/quantize.py", line 88, in calibrate\n'
    '    scale = table[name]\n'
    "KeyError: 'model.layers.3.amax'\n"
)


def test_a_builder_traceback_is_a_permanent_engine_build_failure(tmp_path: Path, bash) -> None:
    log = tmp_path / 'engines_build.log'
    log.write_text('building\n' + BUILDER_TRACEBACK)
    assert bash(_source(f'classify_failure "{log}"')).stdout.strip() == 'permanent:engine_build'


def test_the_hint_of_a_builder_traceback_is_its_last_exception_line(tmp_path: Path, bash) -> None:
    log = tmp_path / 'engines_build.log'
    log.write_text('building\n' + BUILDER_TRACEBACK)
    hint = bash(_source(f'permanent_hint permanent:engine_build "{log}"')).stdout
    assert "KeyError: 'model.layers.3.amax'" in hint, hint
    assert str(log) in hint


def test_a_traceback_of_another_script_is_not_an_engine_build(tmp_path: Path, bash) -> None:
    log = tmp_path / 'step.log'
    log.write_text(
        'Traceback (most recent call last):\n  File "/app/other.py", line 1, in <module>\n'
        'RuntimeError: nope\n'
    )
    assert bash(_source(f'classify_failure "{log}"')).stdout.strip() == 'unknown'


def test_a_failed_engine_build_step_says_why_and_is_not_retried(tmp_path: Path, bash) -> None:
    marker = tmp_path / 'attempt_count'
    fake_step = tmp_path / 'fake_step.sh'
    lines = ''.join(f'{json.dumps(line)}\n' for line in ENGINE_BUILD_LINES)
    fake_step.write_text(
        f'#!/bin/bash\necho x >> "{marker}"\ncat <<\'LINES\'\n{lines}LINES\nexit 1\n'
    )
    fake_step.chmod(0o755)
    script = _source(
        f'MODEL_SETUP_LOGDIR="{tmp_path}/logs" retry_step engines_build 3 -- bash "{fake_step}"'
    )
    result = bash(f'sleep() {{ :; }}; {script}')
    out = result.stdout + result.stderr
    assert result.returncode != 0
    assert marker.read_text().count('x') == 1
    assert 'unknown failure' not in out, out
    assert 'step engines_build: permanent failure (engine_build)' in out, out
    assert 'pe_image_encoder fp32: ValidationError: 1 validation error for SourceEntry' in out, out


def test_an_engine_build_that_passes_with_a_users_model_unbuilt_warns_naming_it(
    tmp_path: Path, bash
) -> None:
    """build_engines.py exits 0 when the only failed engine is a person's model that ``auto`` serves on rust: the
    step passes and the model and its reason are said, not left in the log."""
    fake_step = tmp_path / 'fake_step.sh'
    line = {
        'model': 'acc-r3__wheels',
        'precision': 'fp16',
        'status': 'failed',
        'reason': 'BuildError: the graph fixes its input height at 640; '
        'the auto executor serves this model on rust',
    }
    built = {'model': 'yolo26_small_trt', 'precision': 'fp16', 'status': 'built', 'key': 'k'}
    fake_step.write_text(
        f"#!/bin/bash\necho '{json.dumps(built)}'\necho '{json.dumps(line)}'\nexit 0\n"
    )
    script = _source(
        f'MODEL_SETUP_LOGDIR="{tmp_path}/logs" retry_step engines_build 3 -- bash "{fake_step}"'
    )
    result = bash(script)
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert 'step engines_build: ok' in out, out
    assert 'no TensorRT engine for: acc-r3__wheels fp16: BuildError: the graph fixes' in out, out
    assert 'yolo26_small_trt' not in out.split('no TensorRT engine for:')[1], out


def test_a_step_with_no_failed_engine_line_passes_quietly(tmp_path: Path, bash) -> None:
    fake_step = tmp_path / 'fake_step.sh'
    fake_step.write_text("#!/bin/bash\necho 'converted'\nexit 0\n")
    script = _source(
        f'MODEL_SETUP_LOGDIR="{tmp_path}/logs" retry_step yolo 3 -- bash "{fake_step}"'
    )
    result = bash(script)
    assert result.returncode == 0
    assert 'no TensorRT engine' not in result.stdout + result.stderr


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
        '  echo "Connection reset by peer" >&2\n'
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
        'yolo',
        'faces',
        'ocr',
        'plate_detector',
        'plate_reader',
        'pose',
        'pe',
        'engines',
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
        'yolo',
        'mobileclip',
        'faces',
        'ocr',
        'plate_detector',
        'plate_reader',
        'pose',
        'engines',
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


def test_a_failed_group_does_not_stop_later_groups(tmp_path: Path, bash) -> None:
    script = (
        f'source {LIB}; OP_DIR="{tmp_path}"; mkdir -p "{tmp_path}/.install"; sleep() {{ :; }}; '
        'dc() { if [[ "$*" == *mobileclip2_s2_image_encoder* ]]; then echo "ModuleNotFoundError: x"; return 1; fi; return 0; }; '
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


def _faces_off(extra: str) -> str:
    return _source(f'export OP_FACES_ENABLED=false; {extra}')


def test_faces_off_skips_the_faces_group(bash) -> None:
    got = bash(_faces_off('model_setup_groups_for_tiers "core"')).stdout.split()
    assert got == [
        'preflight',
        'yolo',
        'ocr',
        'plate_detector',
        'plate_reader',
        'pose',
        'pe',
        'engines',
    ]


def test_faces_off_leaves_the_face_models_out_of_the_required_list(bash) -> None:
    required = bash(_faces_off('model_setup_required_models "core"')).stdout.strip().split(',')
    assert 'yolo26_small_trt' in required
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
    assert all(m.startswith(('yolo26', 'pe_', 'paddleocr')) for m in waited)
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


def test_the_faces_group_installs_the_uint8_models_the_frame_engine_runs(
    bash,
) -> None:
    models = bash(_source('model_setup_group_models faces')).stdout.split()
    assert set(models) == UINT8_FACE_MODELS | EXPRESSION_MODELS


def test_the_uint8_face_models_are_required_and_generate_a_config(bash) -> None:
    required = bash(_source('model_setup_required_models "core"')).stdout.strip().split(',')
    assert set(required) >= UINT8_FACE_MODELS
    minimal = json.loads((REPO_ROOT / 'config_templates/profiles/minimal.json').read_text())
    assert {'scrfd_10g_bnkps_uint8', 'arcface_w600k_r50_uint8'} <= set(minimal['models'])
    configs = (REPO_ROOT / 'scripts/lib/config.sh').read_text()
    assert configs.count('scrfd_10g_bnkps_uint8') >= 2  # the case and generate_all_configs


def test_the_ocr_group_installs_the_uint8_models(bash) -> None:
    models = bash(_source('model_setup_group_models ocr')).stdout.split()
    assert set(models) == {'paddleocr_det_trt_uint8', 'paddleocr_rec_trt_uint8'}


def test_the_uint8_ocr_models_are_in_the_engine_preload() -> None:
    preload = default_model_preload()
    assert 'paddleocr_det_trt_uint8' in preload
    assert 'paddleocr_rec_trt_uint8' in preload


def test_the_fp32_face_pair_is_never_installed_loaded_or_required(bash) -> None:
    """Nothing calls the FP32 pair (the frame engine runs the uint8 models)."""
    required = set(bash(_source('model_setup_required_models "core"')).stdout.strip().split(','))
    assert not FP32_FACE_MODELS & required
    assert not FP32_FACE_MODELS & set(default_model_preload())


def test_every_model_of_the_start_list_is_installed_and_no_opt_in_model_is_required(bash) -> None:
    """The engine refuses to start with a start-list model the install never put in the repository. Every other
    installed model loads on its first call; an opt-in model (the pose model and the previous default detector) is
    never required."""
    tiers = 'core curation'
    opt_in = set(bash(_source('model_setup_opt_in_models')).stdout.split())
    assert opt_in == {'yolo26_small_pose', 'yolov11_small_trt_end2end'}
    installed = set(bash(_source(f'model_setup_all_models "{tiers}"')).stdout.split())
    required = set(
        bash(_source(f'model_setup_required_models "{tiers}"')).stdout.strip().split(',')
    )
    assert set(default_model_preload()) <= installed, sorted(
        set(default_model_preload()) - installed
    )
    assert required <= installed, sorted(required - installed)
    assert not opt_in & required


def test_the_plate_reader_is_in_the_default_install_but_never_gates_readiness(bash) -> None:
    """Owner, 5 Dec 2026 (plate plan, "Owner answers"): the plate reader ships in the default install and reads
    beside PP-OCR. Without it PP-OCR reads alone, so like the detector and OCR it never holds /health red. It is
    an add-on outside the start list and loads on its first call."""
    groups = bash(_source('model_setup_groups_for_tiers "core"')).stdout.split()
    assert 'plate_reader' in groups
    assert bash(_source('model_setup_group_models plate_reader')).stdout.split() == ['plate_reader']
    required = bash(_source('model_setup_required_models "core"')).stdout.strip().split(',')
    assert 'plate_reader' not in required
    assert 'plate_reader' not in default_model_preload()


def test_classify_failure_a_step_killed_with_137_is_out_of_memory(tmp_path: Path, bash) -> None:
    log = tmp_path / 'engines_build.log'
    log.write_text('building pe_image_encoder\n')
    assert (
        bash(_source(f'classify_failure "{log}" 137')).stdout.strip() == 'permanent:out_of_memory'
    )


def test_classify_failure_137_with_no_log_is_still_out_of_memory(tmp_path: Path, bash) -> None:
    missing = tmp_path / 'absent.log'
    assert (
        bash(_source(f'classify_failure "{missing}" 137')).stdout.strip()
        == 'permanent:out_of_memory'
    )


def test_classify_failure_an_ordinary_exit_code_is_not_out_of_memory(tmp_path: Path, bash) -> None:
    log = tmp_path / 'step.log'
    log.write_text('something odd\n')
    assert bash(_source(f'classify_failure "{log}" 1')).stdout.strip() == 'unknown'


def test_the_out_of_memory_hint_says_what_happened(bash) -> None:
    hint = bash(_source('permanent_hint permanent:out_of_memory')).stdout
    assert 'killed' in hint
    assert 'memory' in hint


def test_retry_step_does_not_retry_a_step_killed_for_memory(tmp_path: Path, bash) -> None:
    script = _source(
        f'export MODEL_SETUP_LOGDIR={tmp_path}; '
        'log_error() { echo "ERR $*"; }; log_warn() { echo "WARN $*"; }; log_success() { :; }; '
        'step() { echo run >> "$MODEL_SETUP_LOGDIR/runs"; return 137; }; '
        'retry_step demo 3 -- step || echo "rc=$?"'
    )
    result = bash(script)
    assert 'rc=137' in result.stdout
    assert 'out_of_memory' in result.stdout
    assert (tmp_path / 'runs').read_text().count('run') == 1
