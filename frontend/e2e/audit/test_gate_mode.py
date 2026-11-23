"""Gate mode of the live tiers (`OP_E2E_GATE=1`): a skip or an unreachable stack is a RED, never a
quiet green. The helper is `scripts/dev/gate_pytest.py`; the live conftest and the data-dependent live
tests go through it."""

from __future__ import annotations

import http.server
import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from _pytest.outcomes import Failed, Skipped


FRONTEND = Path(__file__).resolve().parents[2]
REPO = FRONTEND.parent
_spec = importlib.util.spec_from_file_location(
    'gate_pytest', REPO / 'scripts' / 'dev' / 'gate_pytest.py'
)
assert _spec is not None
assert _spec.loader is not None
gate_pytest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate_pytest)


@pytest.fixture
def skip_list(tmp_path, monkeypatch):
    path = tmp_path / 'skips.txt'
    path.write_text('test_listed\tthe harness serves no map\n')
    monkeypatch.setattr(gate_pytest.gate_verdict, 'DEFAULT_SKIPS', path)
    monkeypatch.setattr(gate_pytest, '_current_test', lambda: 'e2e/live/test_x.py::test_listed')


def test_without_the_gate_flag_a_missing_data_skip_is_a_skip(skip_list, monkeypatch):
    monkeypatch.delenv('OP_E2E_GATE', raising=False)
    with pytest.raises(Skipped):
        gate_pytest.skip_unless_seeded('no clusters yet')
    with pytest.raises(Skipped):
        gate_pytest.skip_or_fail('no stack')


def test_under_the_gate_a_skip_that_is_not_on_the_list_is_a_red(skip_list, monkeypatch):
    monkeypatch.setenv('OP_E2E_GATE', '1')
    monkeypatch.setattr(gate_pytest, '_current_test', lambda: 'e2e/live/test_x.py::test_other')
    with pytest.raises(Failed, match=r'not on scripts/dev/gate_skips\.txt'):
        gate_pytest.skip_unless_seeded('no clusters yet')


def test_under_the_gate_a_listed_skip_is_still_a_skip(skip_list, monkeypatch):
    monkeypatch.setenv('OP_E2E_GATE', '1')
    with pytest.raises(Skipped):
        gate_pytest.skip_unless_seeded('the harness serves no map')


def test_under_the_gate_a_tier_wide_precondition_is_always_a_red(skip_list, monkeypatch):
    monkeypatch.setenv('OP_E2E_GATE', '1')
    with pytest.raises(Failed, match='cannot run'):
        gate_pytest.skip_or_fail('no stack')


def live_run(**env: str) -> subprocess.CompletedProcess[str]:
    """One live test against whatever the environment names, in a pytest of its own."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith(('OP_CROPWRIGHT', 'OP_E2E'))}
    return subprocess.run(
        [
            sys.executable,
            '-m',
            'pytest',
            'e2e/live/test_map_renders.py',
            '-q',
            '-p',
            'no:cacheprovider',
            '-p',
            'no:xdist',
            '-rs',
        ],
        cwd=FRONTEND,
        env={**clean, **env},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def test_a_live_tier_with_no_url_skips_normally_and_fails_under_the_gate():
    quiet = live_run()
    assert quiet.returncode == 0, quiet.stdout
    assert 'skipped' in quiet.stdout
    gated = live_run(OP_E2E_GATE='1')
    assert gated.returncode != 0
    assert 'cannot run' in gated.stdout


def test_a_live_tier_whose_stack_is_down_skips_normally_and_fails_under_the_gate():
    down = {'OP_CROPWRIGHT_LIVE_URL': 'http://127.0.0.1:9'}
    assert live_run(**down).returncode == 0
    gated = live_run(**down, OP_E2E_GATE='1')
    assert gated.returncode != 0
    assert 'preflight GET' in gated.stdout


# ---- failure evidence and the steady-stack preflight in the live tier


def load_live_conftest():
    path = FRONTEND / 'e2e' / 'live' / 'conftest.py'
    sys.path.insert(0, str(FRONTEND / 'e2e'))
    spec = importlib.util.spec_from_file_location('live_conftest_under_test', path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_live_tier_turns_tracing_and_screenshots_on_unless_the_run_chose():
    live = load_live_conftest()
    option = type('Option', (), {'tracing': 'off', 'screenshot': 'off'})()
    live.apply_failure_evidence(option)
    assert (option.tracing, option.screenshot) == ('retain-on-failure', 'only-on-failure')
    chosen = type('Option', (), {'tracing': 'on', 'screenshot': 'on'})()
    live.apply_failure_evidence(chosen)
    assert (chosen.tracing, chosen.screenshot) == ('on', 'on')


def test_the_runner_asks_for_traces_on_failure_in_the_live_tier():
    runner = (FRONTEND / 'scripts' / 'run-e2e.mjs').read_text()
    assert "'--tracing=retain-on-failure'" in runner


def test_under_the_gate_a_flapping_stack_is_a_red_before_any_browser_runs():
    answers = [200, 503, 200]  # the preflight takes the first; the steady window sees the 503

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def _answer(self) -> None:
            status = answers.pop(0) if len(answers) > 1 else answers[0]
            self.send_response(status)
            self.end_headers()
            self.wfile.write(b'{}')

    for verb in ('do_GET',):  # the handler's own method name
        setattr(Handler, verb, Handler._answer)
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = live_run(
            OP_CROPWRIGHT_LIVE_URL=f'http://127.0.0.1:{server.server_port}', OP_E2E_GATE='1'
        )
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert result.returncode != 0
    assert 'not steady' in result.stdout
