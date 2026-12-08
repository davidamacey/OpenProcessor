"""``openprocessor vlm status|use|apply|probe`` (any-domain), driven
through the installer shim harness: docker, curl, nvidia-smi are test
doubles, so nothing here starts a container or touches a GPU."""

from __future__ import annotations

import stat
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from installer_harness import GPU_48, PROJECT
from test_cli_project import HOSTILE, cli, make_hostile


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

# The fixture that runs the real installer into a temp dir (defined once, in
# the project-safety tests) is reused as is.
inst = test_cli_project.inst

TEST_API_KEY = 'op_TESTKEY0123456789'  # gitleaks:allow
QWEN = 'qwen3-vl-4b'
QWEN_REPO = 'Qwen/Qwen3-VL-4B-Instruct'
GPU_12 = '0, NVIDIA GeForce RTX 3080 Ti, 12288, 0, 8.6\n'
# one fast poll so a failed wait ends the test in a couple of seconds
WAIT = {'OP_VLM_WAIT_S': '2', 'OP_VLM_POLL_S': '1'}


def env_value(inst: Path, key: str) -> str | None:
    found = None
    for line in (inst / '.env').read_text().splitlines():
        if line.startswith(f'{key}='):
            found = line.split('=', 1)[1]
    return found


def set_env(inst: Path, **values: str) -> None:
    text = (inst / '.env').read_text()
    for key, value in values.items():
        lines = [ln for ln in text.splitlines() if not ln.startswith(f'{key}=')]
        lines.append(f'{key}={value}')
        text = '\n'.join(lines) + '\n'
    (inst / '.env').write_text(text)


@pytest.fixture
def stack(shimmed: Shimmed, inst: Path) -> Path:
    """An install with an in-compose vlm, on one 48 GB card, mutations on."""
    shimmed.flag('allow_mutations')
    shimmed.gpus(GPU_48)
    set_env(inst, OP_LOCAL_VLM_ENDPOINT='env', VLM_GPU_ID='0')
    return inst


def use(shimmed: Shimmed, inst: Path, *args: str, root: str = QWEN_REPO, **env: str):
    return cli(shimmed, inst, 'vlm', 'use', QWEN, '--yes', *args, SHIM_VLM_ROOT=root, **WAIT, **env)


def compose_calls(shimmed: Shimmed) -> list[str]:
    """Each state-changing compose call, as what follows the last ``-f FILE``;
    the shim writes one ``EXEC <action>`` line per state-volume action."""
    calls = []
    for line in shimmed.mutating_docker_calls():
        tokens = line.split()
        if tokens[:3] == ['docker', 'compose', 'EXEC']:
            calls.append(f'exec {tokens[3]}')
            continue
        if tokens[:2] != ['docker', 'compose'] or '-f' not in tokens:
            continue  # a continuation line of a multi-line exec script
        last_file = max(i for i, t in enumerate(tokens) if t == '-f')
        call = ' '.join(tokens[last_file + 2 :])
        if not call.startswith('exec '):  # its EXEC line stands for it
            calls.append(call)
    return calls


def http_calls(shimmed: Shimmed) -> list[str]:
    return [ln for ln in shimmed.log_lines('curl') if '/curation/' in ln]


# ---- the happy path ----------------------------------------------------------


def test_use_rewrites_env_recreates_the_vlm_probes_and_unpauses(
    shimmed: Shimmed, stack: Path
) -> None:
    result = use(shimmed, stack)
    assert result.returncode == 0, result.stdout + result.stderr

    assert env_value(stack, 'VLM_CATALOG_ID') == QWEN
    assert env_value(stack, 'VLM_MODEL') == QWEN_REPO
    assert env_value(stack, 'VLM_REVISION') == 'ebb281ec70b05090aa6165b016eac8ec08e71b17'
    assert (env_value(stack, 'VLM_IMAGE') or '').startswith('vllm/vllm-openai')
    assert '@sha256:' in (env_value(stack, 'VLM_IMAGE') or '')
    assert env_value(stack, 'VLM_REASONING_PARSER') == ''  # set but empty: no parser
    assert env_value(stack, 'VLM_CHAT_TEMPLATE') == ''
    assert env_value(stack, 'VLM_MAX_MODEL_LEN') == '16384'
    assert env_value(stack, 'VLM_LIMIT_MM_IMAGES') == '8'
    assert env_value(stack, 'OP_VLM_MAX_IMAGES_PER_CALL') == '8'
    # clamp((vram_gb - 3) / card_gb, 0.2, 0.9): 17 GB on a 48 GB card
    assert env_value(stack, 'VLM_GPU_MEMORY_UTILIZATION') == '0.29'
    assert stat.S_IMODE((stack / '.env').stat().st_mode) == 0o600
    assert sorted(p.name for p in stack.glob('.env*')) == ['.env']  # no backup left behind

    calls = compose_calls(shimmed)
    assert [c for c in calls if 'up -d' in c] == ['up -d vlm']
    assert calls == ['exec pause-create', 'up -d vlm', 'exec pause-remove']
    urls = http_calls(shimmed)
    probe = [i for i, u in enumerate(urls) if '/vlm/endpoints/env/probe' in u]
    clear = [i for i, u in enumerate(urls) if '/vlm/local/select' in u]
    assert probe
    assert clear
    assert probe[0] < clear[0]  # the request is dropped only after the new identity was recorded
    assert not (shimmed.state / 'pause_sentinel').exists()
    assert 'warning: Multi-box regions' in result.stdout  # the probe's pairing warnings


def test_the_first_use_migrates_to_the_stable_alias_and_recreates_the_running_services(
    shimmed: Shimmed, stack: Path
) -> None:
    (shimmed.state / 'running_services').write_text(
        'api-py\ncuration-detection-worker\nsegmenter\n'
    )
    result = use(shimmed, stack)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'this one time the API and workers are recreated too' in result.stdout + result.stderr
    assert env_value(stack, 'VLM_SERVED_MODEL_NAME') == 'local-vlm'
    assert env_value(stack, 'OP_VLM_MODEL') == 'local-vlm'
    ups = [c for c in compose_calls(shimmed) if 'up -d' in c]
    assert ups == ['up -d vlm api-py curation-detection-worker']  # never the segmenter


def test_once_on_the_alias_only_the_vlm_container_is_recreated(
    shimmed: Shimmed, stack: Path
) -> None:
    set_env(stack, VLM_SERVED_MODEL_NAME='local-vlm', OP_VLM_MODEL='local-vlm')
    (shimmed.state / 'running_services').write_text('api-py\ncurie\n')
    assert use(shimmed, stack).returncode == 0
    assert [c for c in compose_calls(shimmed) if 'up -d' in c] == ['up -d vlm']


def test_a_pause_someone_else_made_is_left_in_place(shimmed: Shimmed, stack: Path) -> None:
    (shimmed.state / 'pause_sentinel').write_text('')
    assert use(shimmed, stack).returncode == 0
    assert (shimmed.state / 'pause_sentinel').exists()
    assert 'exec pause-remove' not in compose_calls(shimmed)


# ---- refusals before anything changes -----------------------------------------


def _untouched(shimmed: Shimmed, stack: Path, before: str) -> None:
    assert (stack / '.env').read_text() == before
    assert [c for c in compose_calls(shimmed) if 'up -d' in c] == []
    assert not (shimmed.state / 'pause_sentinel').exists()


def test_an_unknown_id_is_refused(shimmed: Shimmed, stack: Path) -> None:
    before = (stack / '.env').read_text()
    result = cli(shimmed, stack, 'vlm', 'use', 'not-a-model', '--yes')
    assert result.returncode == 1
    assert 'not in the catalog' in result.stdout + result.stderr
    _untouched(shimmed, stack, before)


def test_a_model_that_does_not_fit_is_refused_unless_forced(shimmed: Shimmed, stack: Path) -> None:
    shimmed.gpus(GPU_12)
    before = (stack / '.env').read_text()
    refused = use(shimmed, stack)
    assert refused.returncode == 1
    assert 'GPU 0 has 12.0 GB' in refused.stdout + refused.stderr  # the card, not just free memory
    _untouched(shimmed, stack, before)
    forced = use(shimmed, stack, '--force')
    assert forced.returncode == 0, forced.stdout + forced.stderr
    assert env_value(stack, 'VLM_CATALOG_ID') == QWEN


def test_a_card_with_too_little_free_memory_is_refused(shimmed: Shimmed, stack: Path) -> None:
    shimmed.gpus('0, NVIDIA RTX A6000, 49140, 40000, 8.6\n')
    before = (stack / '.env').read_text()
    result = use(shimmed, stack)
    assert result.returncode == 1
    assert 'free' in result.stdout + result.stderr
    _untouched(shimmed, stack, before)


def _running_vlm_holds(shimmed: Shimmed, mib: int) -> None:
    shimmed.flag('vlm_container')
    shimmed.flag('own_pids', '111\n')
    shimmed.flag('gpu_uuids.csv', '0, GPU-aaa\n')
    shimmed.flag('compute_apps.csv', f'111, GPU-aaa, {mib}\n999, GPU-aaa, 1000\n')


def test_the_running_vlms_own_memory_is_credited_back_when_planning_the_switch(
    shimmed: Shimmed, stack: Path
) -> None:
    # 9 GB free now, but 21 GB of the 40 GB used is the vlm this switch replaces
    shimmed.gpus('0, NVIDIA RTX A6000, 49140, 40000, 8.6\n')
    _running_vlm_holds(shimmed, 21000)
    result = use(shimmed, stack)  # no --force
    assert result.returncode == 0, result.stdout + result.stderr
    assert env_value(stack, 'VLM_CATALOG_ID') == QWEN


def test_credit_is_only_the_vlms_own_memory_other_consumers_still_refuse(
    shimmed: Shimmed, stack: Path
) -> None:
    shimmed.gpus('0, NVIDIA RTX A6000, 49140, 40000, 8.6\n')
    _running_vlm_holds(shimmed, 3000)  # 9 + 3 GB < 17 GB needed
    before = (stack / '.env').read_text()
    result = use(shimmed, stack)
    assert result.returncode == 1
    assert 'free' in result.stdout + result.stderr
    _untouched(shimmed, stack, before)


def test_a_running_training_job_blocks_the_switch(shimmed: Shimmed, stack: Path) -> None:
    (shimmed.state / 'training_lock').write_text('')
    before = (stack / '.env').read_text()
    result = use(shimmed, stack)
    assert result.returncode == 1
    assert 'training' in result.stdout + result.stderr
    _untouched(shimmed, stack, before)


def test_a_stack_without_the_in_compose_vlm_is_refused(shimmed: Shimmed, stack: Path) -> None:
    set_env(stack, OP_LOCAL_VLM_ENDPOINT='')
    result = use(shimmed, stack)
    assert result.returncode == 1
    assert 'OP_LOCAL_VLM_ENDPOINT' in result.stdout + result.stderr


@pytest.mark.parametrize('sub', [('use', QWEN, '--yes'), ('probe',)])
def test_no_endpoint_message_says_how_to_enable_the_vlm(
    shimmed: Shimmed, stack: Path, sub: tuple[str, ...]
) -> None:
    set_env(stack, OP_LOCAL_VLM_ENDPOINT='')
    result = cli(shimmed, stack, 'vlm', *sub, SHIM_VLM_ROOT=QWEN_REPO, **WAIT)
    out = result.stdout + result.stderr
    assert result.returncode == 1
    assert 'OP_LOCAL_VLM_ENDPOINT is not set' in out
    assert '--tiers <your tiers>,vlm' in out
    assert 'OP_LOCAL_VLM_ENDPOINT=env' in out
    assert 'docker compose --profile vlm up -d vlm' in out


def test_an_unreachable_api_container_aborts_before_touching_env(
    shimmed: Shimmed, stack: Path
) -> None:
    (shimmed.state / 'allow_mutations').unlink()  # exec is refused, like a stopped stack
    before = (stack / '.env').read_text()
    result = use(shimmed, stack)
    assert result.returncode == 1
    assert 'cannot reach the api-py container' in result.stdout + result.stderr
    assert (stack / '.env').read_text() == before


def test_a_gated_model_needs_a_working_token_and_it_never_reaches_an_argv(
    shimmed: Shimmed, stack: Path
) -> None:
    catalog = stack / 'examples' / 'vlm' / 'catalog.tsv'
    rows = catalog.read_text().splitlines()
    header = rows[0].split('\t')
    gated = header.index('gated')
    edited = []
    for row in rows:
        cols = row.split('\t')
        if cols[0] == QWEN:
            cols[gated] = 'true'
        edited.append('\t'.join(cols))
    catalog.write_text('\n'.join(edited) + '\n')

    before = (stack / '.env').read_text()
    no_token = use(shimmed, stack)
    assert no_token.returncode == 1
    assert 'HF_TOKEN' in no_token.stdout + no_token.stderr
    _untouched(shimmed, stack, before)

    set_env(stack, HF_TOKEN='hf_secret_token_value')
    before = (stack / '.env').read_text()
    (shimmed.state / 'hf_code').write_text('403')
    denied = use(shimmed, stack)
    assert denied.returncode == 1
    assert '403' in denied.stdout + denied.stderr
    _untouched(shimmed, stack, before)

    (shimmed.state / 'hf_code').write_text('200')
    assert use(shimmed, stack).returncode == 0
    log = shimmed.log.read_text()
    assert 'hf_secret_token_value' not in log
    assert '-H @' in log  # through a header file


# ---- failure after the change: everything is put back ----------------------------


def _restored(shimmed: Shimmed, stack: Path, before: str) -> None:
    assert (stack / '.env').read_text() == before
    assert stat.S_IMODE((stack / '.env').stat().st_mode) == 0o600
    assert sorted(p.name for p in stack.glob('.env*')) == ['.env']
    ups = [c for c in compose_calls(shimmed) if 'up -d' in c]
    assert ups == ['up -d vlm', 'up -d vlm']  # the new values, then the old ones
    assert not (shimmed.state / 'pause_sentinel').exists()


def test_a_model_that_never_comes_up_restores_env_and_unpauses(
    shimmed: Shimmed, stack: Path
) -> None:
    before = (stack / '.env').read_text()
    result = use(shimmed, stack, root='some/other-model')  # the server keeps serving another root
    assert result.returncode == 1
    assert 'did not serve' in result.stdout + result.stderr
    _restored(shimmed, stack, before)
    assert not [u for u in http_calls(shimmed) if '/vlm/endpoints/env/probe' in u]


def test_a_failed_probe_restores_env_and_leaves_the_request_in_place(
    shimmed: Shimmed, stack: Path
) -> None:
    (shimmed.state / 'probe_fail').write_text('')
    before = (stack / '.env').read_text()
    result = use(shimmed, stack)
    assert result.returncode == 1
    assert 'probing' in result.stdout + result.stderr
    _restored(shimmed, stack, before)
    assert not [u for u in http_calls(shimmed) if '/vlm/local/select' in u]


def test_a_pause_that_was_not_ours_survives_a_failed_switch(shimmed: Shimmed, stack: Path) -> None:
    (shimmed.state / 'pause_sentinel').write_text('')
    result = use(shimmed, stack, root='some/other-model')
    assert result.returncode == 1
    assert (shimmed.state / 'pause_sentinel').exists()


# ---- apply, status, probe ------------------------------------------------------------


def test_apply_uses_the_model_the_api_recorded(shimmed: Shimmed, stack: Path) -> None:
    (shimmed.state / 'vlm_local.json').write_text(
        '{"configured":true,"desired":{"catalog_id":"qwen3-vl-4b","requested_at":"t"}}'
    )
    result = cli(shimmed, stack, 'vlm', 'apply', '--yes', SHIM_VLM_ROOT=QWEN_REPO, **WAIT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert env_value(stack, 'VLM_CATALOG_ID') == QWEN


def test_apply_with_nothing_requested_changes_nothing(shimmed: Shimmed, stack: Path) -> None:
    (shimmed.state / 'vlm_local.json').write_text('{"configured":true,"desired":null}')
    before = (stack / '.env').read_text()
    result = cli(shimmed, stack, 'vlm', 'apply')
    assert result.returncode == 0
    assert 'nothing to apply' in result.stdout + result.stderr
    _untouched(shimmed, stack, before)


def test_probe_sends_the_api_key_from_a_header_file_never_argv(
    shimmed: Shimmed, stack: Path
) -> None:
    """With sign-in on, every /curation route answers 401 without the person's key; the CLI sends
    OP_API_KEY like the other scripts (INSTALLATION.md, "Scripts and your API key")."""
    key = TEST_API_KEY
    (shimmed.state / 'api_key_required').write_text(key)

    denied = cli(shimmed, stack, 'vlm', 'probe')
    assert denied.returncode != 0
    assert 'OP_API_KEY' in denied.stdout + denied.stderr

    allowed = cli(shimmed, stack, 'vlm', 'probe', OP_API_KEY=key)
    assert allowed.returncode == 0, allowed.stdout + allowed.stderr
    assert key not in '\n'.join(shimmed.log_lines('curl'))
    assert key not in allowed.stdout + allowed.stderr


def test_the_key_is_not_sent_in_clear_to_another_machine(shimmed: Shimmed, stack: Path) -> None:
    set_env(stack, OP_BIND_ADDRESS='192.168.1.20')
    result = cli(shimmed, stack, 'vlm', 'probe', OP_API_KEY=TEST_API_KEY)
    assert result.returncode != 0
    assert 'not sent' in result.stdout + result.stderr
    assert not http_calls(shimmed)


def test_status_reports_what_env_and_the_api_say(shimmed: Shimmed, stack: Path) -> None:
    set_env(stack, VLM_CATALOG_ID='gemma-4-e4b', VLM_MODEL='google/gemma-4-E4B-it')
    (shimmed.state / 'vlm_local.json').write_text(
        '{"served":{"root":"google/gemma-4-E4B-it"},"desired":{"catalog_id":"qwen3-vl-4b"},'
        '"restart_required":true}'
    )
    result = cli(shimmed, stack, 'vlm', 'status')
    assert result.returncode == 0
    out = result.stdout + result.stderr
    assert 'gemma-4-e4b' in out
    assert 'google/gemma-4-E4B-it' in out
    assert 'qwen3-vl-4b' in out
    assert 'openprocessor vlm apply' in out
    assert shimmed.mutating_docker_calls() == []


def test_probe_posts_to_the_local_endpoint_and_prints_pairing_warnings(
    shimmed: Shimmed, stack: Path
) -> None:
    result = cli(shimmed, stack, 'vlm', 'probe')
    assert result.returncode == 0, result.stdout + result.stderr
    assert any('/curation/vlm/endpoints/env/probe' in u for u in http_calls(shimmed))
    assert 'warning: Multi-box regions' in result.stdout


def test_a_failed_probe_command_exits_nonzero(shimmed: Shimmed, stack: Path) -> None:
    (shimmed.state / 'probe_fail').write_text('')
    assert cli(shimmed, stack, 'vlm', 'probe').returncode == 1


# ---- the same ownership rules as every other state-changing command ------------------


@pytest.mark.parametrize('case', HOSTILE)
def test_use_can_never_touch_a_project_it_did_not_create(
    shimmed: Shimmed, stack: Path, case: str
) -> None:
    env = make_hostile(shimmed, stack, case)
    result = cli(shimmed, stack, 'vlm', 'use', QWEN, '--yes', **env)
    assert result.returncode != 0, case
    assert shimmed.mutating_docker_calls() == [], f'{case}: {shimmed.mutating_docker_calls()}'
    assert PROJECT  # the fixture project name is the only one ever used


def test_the_help_lists_every_subcommand(shimmed: Shimmed, stack: Path) -> None:
    result = cli(shimmed, stack, 'help')
    text = result.stdout + result.stderr
    assert 'vlm list|status|use <id> [--force] [--yes]|apply|probe|key set <slug>' in text


# ---- clients pick up a changed image cap; Ctrl-C undoes the switch -------------


def test_a_changed_image_cap_recreates_the_running_clients(shimmed: Shimmed, stack: Path) -> None:
    set_env(
        stack,
        VLM_SERVED_MODEL_NAME='local-vlm',
        OP_VLM_MODEL='local-vlm',
        OP_VLM_MAX_IMAGES_PER_CALL='4',
    )
    (shimmed.state / 'running_services').write_text('api-py\ncuration-vlm-worker\nsegmenter\n')
    assert use(shimmed, stack).returncode == 0
    assert env_value(stack, 'OP_VLM_MAX_IMAGES_PER_CALL') == '8'
    assert [c for c in compose_calls(shimmed) if 'up -d' in c] == [
        'up -d vlm api-py curation-vlm-worker'
    ]


# A pytest started in the background (nohup, `&`, CI) has SIGINT ignored and the
# child inherits that; bash cannot trap a signal ignored on entry, so reset it first.
RESET_SIGINT_THEN_EXEC = (
    'import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); '
    'os.execv(sys.argv[1], sys.argv[1:])'
)


def test_an_interrupt_removes_the_pause_and_restores_env(shimmed: Shimmed, stack: Path) -> None:
    import os
    import signal
    import subprocess
    import sys
    import time

    (shimmed.state / 'up_hangs').write_text('')
    before = (stack / '.env').read_text()
    proc = subprocess.Popen(
        [
            sys.executable,
            '-c',
            RESET_SIGINT_THEN_EXEC,
            str(stack / 'openprocessor'),
            'vlm',
            'use',
            QWEN,
            '--yes',
        ],
        cwd=str(shimmed.root),
        env=shimmed.env(SHIM_VLM_ROOT=QWEN_REPO, **WAIT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 30
        while not (shimmed.state / 'up_started').exists():
            assert proc.poll() is None, proc.communicate()[0]
            assert time.monotonic() < deadline
            time.sleep(0.1)
        assert (shimmed.state / 'pause_sentinel').exists()
        os.killpg(proc.pid, signal.SIGINT)
        output, _ = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
    assert proc.returncode == 130, output
    assert not (shimmed.state / 'pause_sentinel').exists()
    assert (stack / '.env').read_text() == before
    assert sorted(p.name for p in stack.glob('.env*')) == ['.env']


def test_status_desired_line_is_the_requested_model_not_the_served_one(
    shimmed: Shimmed, stack: Path
) -> None:
    (shimmed.state / 'vlm_local.json').write_text(
        '{"desired":{"catalog_id":"qwen3-vl-4b"},'
        '"served":{"catalog_id":"gemma-4-e4b","root":"google/gemma-4-E4B-it"}}'
    )
    out = cli(shimmed, stack, 'vlm', 'status').stdout
    desired = next(ln for ln in out.splitlines() if ln.startswith('desired:'))
    assert desired.split()[-1] == 'qwen3-vl-4b'


# ---- `models status` lists a precision fallback ---------------------------------


def test_models_status_lists_a_precision_fallback(shimmed: Shimmed, stack: Path) -> None:
    (stack / '.install').mkdir(exist_ok=True)
    (stack / '.install' / 'precision.tsv').write_text(
        'pe_image_encoder\tfp32_fallback\tFP16 build failed: IEinsumLayer mismatch\n'
    )
    # The shim serves no Triton index, so the command exits 1 after the
    # ledger section: it must print even with Triton down.
    result = cli(shimmed, stack, 'models', 'status')
    assert 'Degraded precision' in result.stdout
    assert 'pe_image_encoder' in result.stdout
    assert 'IEinsumLayer mismatch' in result.stdout


def test_models_status_is_quiet_when_every_engine_is_fp16(shimmed: Shimmed, stack: Path) -> None:
    (stack / '.install').mkdir(exist_ok=True)
    (stack / '.install' / 'precision.tsv').write_text('pe_image_encoder\tfp16\t\n')
    result = cli(shimmed, stack, 'models', 'status')
    assert 'Degraded precision' not in result.stdout


def test_models_status_prints_the_engine_build_stamp(shimmed: Shimmed, stack: Path) -> None:
    (stack / '.install').mkdir(exist_ok=True)
    sha = 'ab12cd34ef56' + '0' * 52
    (stack / '.install' / 'precision.tsv').write_text(
        f'pe_image_encoder\tfp16\t\tv110100\t8.6\t{sha}\tflags\n'
    )
    result = cli(shimmed, stack, 'models', 'status')
    assert 'Engine build stamps' in result.stdout
    assert (
        'pe_image_encoder: fp16, TensorRT v110100, compute capability 8.6, ONNX ab12cd34ef56'
        in (result.stdout)
    )
    assert 'Degraded precision' not in result.stdout
