"""Session fixtures: the headless browser launch args and the app under test
(a production build served by `vite preview`)."""

from __future__ import annotations

import contextlib
import fcntl
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from typing import TYPE_CHECKING, Any

import pytest
from harness.constants import ROOT


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@pytest.fixture(scope='session')
def browser_type_launch_args(browser_type_launch_args: dict[str, Any]) -> dict[str, Any]:
    """Headless Chromium with WebGL2 for the map (MapLibre needs it): ANGLE on EGL (D-20).

    SwiftShader gave no WebGL2 on this host (wf-1d). `DISPLAY` is dropped so a stale X display
    cannot break GPU-process init.
    """
    env = {k: v for k, v in os.environ.items() if k != 'DISPLAY'}
    return {
        **browser_type_launch_args,
        'args': ['--use-gl=angle', '--use-angle=gl-egl'],
        'env': env,
    }


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _stop_group(proc: subprocess.Popen[str]) -> None:
    """SIGTERM the server's whole process group, SIGKILL it after a grace."""
    import os
    import signal

    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=15)


def _wait_for_server(base_url: str, proc: subprocess.Popen[str], timeout: float = 90) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ''
            raise RuntimeError(f'vite preview exited early (code {proc.returncode}):\n{out}')
        try:
            urllib.request.urlopen(base_url, timeout=1)
            break
        except urllib.error.URLError:
            time.sleep(0.5)
    else:
        _stop_group(proc)
        raise RuntimeError(f'vite preview did not come up within {timeout}s at {base_url}')

    # Warm-up request: the port accepting connections doesn't guarantee the
    # static handler's own first-request bookkeeping (route table build,
    # first disk reads into the OS page cache) is done — under host
    # contention that first real page load can be meaningfully slower than
    # every one after it. A single throwaway fetch here, outside any test's
    # own timeout budget, absorbs that cost once instead of it landing on
    # whichever test happens to run first.
    # A failure here is ignored: the real per-test navigation will surface it.
    with contextlib.suppress(urllib.error.URLError):
        urllib.request.urlopen(base_url, timeout=max(timeout, 10))


_BUILD_OK = 'ok'


def build_once(shared_dir: Path, build: Callable[[], None]) -> None:
    """Run `build` once for every worker that shares `shared_dir`; the others wait for it.

    `npm run build` rewrites `.svelte-kit/` and `build/` in place, so two xdist workers building
    at once clobber each other's files. A lock file serialises the workers; the first one in
    builds and leaves a marker, the rest see it and skip. A failed build is recorded too, so the
    waiting workers fail at once with its output instead of each repeating a 10-minute build.
    This is the pytest-xdist pattern "Making session-scoped fixtures execute only once"
    (https://pytest-xdist.readthedocs.io/en/stable/how-to.html), with `fcntl.flock` in place of
    the `filelock` package, which the e2e venv does not carry. The lock is released when the
    file closes, also if the holder dies.
    """
    marker = shared_dir / 'app-build.result'
    with (shared_dir / 'app-build.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not marker.is_file():
            try:
                build()
            except RuntimeError as exc:
                marker.write_text(str(exc))
                raise
            marker.write_text(_BUILD_OK)
            return
    result = marker.read_text()
    if result != _BUILD_OK:
        raise RuntimeError(result)


def _npm_build() -> None:
    build = subprocess.run(
        ['npm', 'run', 'build'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if build.returncode != 0:
        raise RuntimeError(f'npm run build failed:\n{build.stdout}\n{build.stderr}')


@pytest.fixture(scope='session')
def app_url(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Any:
    """Build the app once per session, serve it via `vite preview`, tear down at session end.

    Under xdist every worker runs this fixture; `build_once` makes only one of them build, in a
    folder all workers of the session share, and each worker then serves the same build on its
    own port.

    Machine is heavily loaded (see CLAUDE.md) — build gets a generous timeout
    and preview startup is polled, never a fixed sleep.

    Set `E2E_APP_URL` to point at an already-running `vite preview` (or any
    static server of a build you built yourself) and skip both the build
    and the server lifecycle — a fast inner loop for local iteration; not
    used in CI.
    """
    import os

    preset = os.environ.get('E2E_APP_URL')
    if preset:
        yield preset.rstrip('/')
        return

    # Each xdist worker's basetemp is `popen-gwN` inside one folder per session; a plain run
    # (worker_id "master") has that folder as its own basetemp.
    base = tmp_path_factory.getbasetemp()
    build_once(base if worker_id == 'master' else base.parent, _npm_build)

    port = _free_port()
    proc = subprocess.Popen(
        # Every xdist worker serves the build on its own port; Vite's command lock (`cacheDir/lock`)
        # refuses a second `preview` of one project root, so each worker opts out of it
        # (https://vite.dev/guide/cli: `--bypass-lock`).
        ['npx', 'vite', 'preview', '--port', str(port), '--strictPort', '--bypass-lock'],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        # Own process group so the whole tree (npx wrapper + real server)
        # can be stopped; terminating the wrapper alone orphans the server.
        start_new_session=True,
    )
    base_url = f'http://localhost:{port}'
    try:
        _wait_for_server(base_url, proc)
        yield base_url
    finally:
        _stop_group(proc)
