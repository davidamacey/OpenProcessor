"""Strict mode of the live tiers (`OP_GATE_STRICT=1`): an unreachable stack or a test that skips for want of
data is a RED, never a quiet green. The policy is the repository's one plugin, `scripts/dev/gate_pytest.py`,
loaded by `frontend/e2e/conftest.py`; its own tests are `tests/dev/test_gate_strict.py`. These run the live
tier as a person would, in a pytest of its own."""

from __future__ import annotations

import http.server
import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path


FRONTEND = Path(__file__).resolve().parents[2]


def live_run(**env: str) -> subprocess.CompletedProcess[str]:
    """One live test against whatever the environment names, in a pytest of its own."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith(('OP_CROPWRIGHT', 'OP_GATE'))}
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
            # it empties the folder of failed pictures at every start, the outer run's included
            '-p',
            'no:playwright_visual_snapshot',
            '-rs',
        ],
        cwd=FRONTEND,
        env={**clean, **env},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def test_a_live_tier_with_no_url_skips_normally_and_fails_under_strict_mode():
    quiet = live_run()
    assert quiet.returncode == 0, quiet.stdout
    assert 'skipped' in quiet.stdout
    gated = live_run(OP_GATE_STRICT='1')
    assert gated.returncode != 0
    assert 'unlisted skip' in gated.stdout
    assert 'OP_CROPWRIGHT_LIVE_URL' in gated.stdout


def test_a_live_tier_whose_stack_is_down_skips_normally_and_fails_under_strict_mode():
    down = {'OP_CROPWRIGHT_LIVE_URL': 'http://127.0.0.1:9'}
    assert live_run(**down).returncode == 0
    gated = live_run(**down, OP_GATE_STRICT='1')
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


def test_under_strict_mode_a_flapping_stack_is_a_red_before_any_browser_runs():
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
            OP_CROPWRIGHT_LIVE_URL=f'http://127.0.0.1:{server.server_port}', OP_GATE_STRICT='1'
        )
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert result.returncode != 0
    assert 'not steady' in result.stdout


def test_the_steady_check_asks_for_health_signed_in(monkeypatch):
    """`/curation/health` needs a signed-in caller: asked without the login it answered 401 three times, the
    stack read as not steady and every test of the live tiers went red before a page opened."""
    seen: list[str | None] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path.endswith('/health'):
                seen.append(self.headers.get('Authorization'))
            signed_in = self.headers.get('Authorization') == 'Bearer op_k'
            self.send_response(200 if signed_in or not self.path.endswith('/health') else 401)
            self.end_headers()
            self.wfile.write(b'{}')

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv('OP_API_KEY', 'op_k')
    monkeypatch.delenv('OP_LIVE_STEADY_PROJECT', raising=False)
    try:
        problems = load_live_conftest().steady_problems(f'http://127.0.0.1:{server.server_port}')
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert seen
    assert set(seen) == {'Bearer op_k'}
    assert not [p for p in problems if 'health answered' in p], problems
