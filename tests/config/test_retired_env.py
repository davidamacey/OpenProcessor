"""``src/config/retired_env.py`` — startup guard for retired env-var names.

A clean break, no aliases. A
retired name being *set* must fail loudly at startup, naming its
replacement, rather than being silently ignored (which would look like
a working config that quietly does nothing -- e.g. a stale
``OP_TRITON_PRELOAD`` that no longer loads anything).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from src.config.retired_env import EX_CONFIG, RETIRED_ENV, main, reject_retired_env


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_the_table_holds_only_names_that_v070_still_accepted() -> None:
    assert RETIRED_ENV['OP_TRITON_PRELOAD'] == 'OP_MODEL_PRELOAD'
    assert RETIRED_ENV['OP_TRITON_HTTP_URL'].startswith('removed:')


@pytest.mark.parametrize('old_name', sorted(RETIRED_ENV))
def test_each_retired_name_raises_naming_its_replacement(
    old_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(old_name, 'x')
    with pytest.raises(RuntimeError, match=re.escape(RETIRED_ENV[old_name])):
        reject_retired_env()


def test_no_retired_names_set_is_a_noop(  # smoke: the check returns when no retired name is set
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in RETIRED_ENV:
        monkeypatch.delenv(name, raising=False)
    reject_retired_env()  # must not raise


def test_error_names_both_old_and_new(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TRITON_PRELOAD', 'yolo')
    with pytest.raises(RuntimeError) as exc_info:
        reject_retired_env()
    msg = str(exc_info.value)
    assert 'OP_TRITON_PRELOAD was renamed to OP_MODEL_PRELOAD' in msg


def test_multiple_retired_names_set_reports_all(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TRITON_PRELOAD', 'x')
    monkeypatch.setenv('TRITON_URL', 'y')
    with pytest.raises(RuntimeError) as exc_info:
        reject_retired_env()
    msg = str(exc_info.value)
    assert 'OP_TRITON_PRELOAD' in msg
    assert 'TRITON_URL' in msg


def test_a_removed_name_says_what_to_use_and_is_not_called_a_rename(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_TRT_BUILD_TARGET', 'sm_86')
    with pytest.raises(RuntimeError) as exc_info:
        reject_retired_env()
    msg = str(exc_info.value)
    assert 'OP_TRT_BUILD_TARGET was removed' in msg
    assert 'converted natively' in msg
    assert 'renamed' not in msg


def test_a_worker_entry_point_rejects_retired_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import sys

    from scripts.curation.bakeoff import bakeoff_runner

    monkeypatch.setenv('OP_TRITON_PRELOAD', '7')
    monkeypatch.setattr(sys, 'argv', ['bakeoff_runner', '--job', str(tmp_path / 'none.json')])
    with pytest.raises(RuntimeError, match='OP_TRITON_PRELOAD'):
        bakeoff_runner.main()


def test_the_settings_check_exits_78_and_names_the_variable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The s6 oneshot of the combined container (docker/app/s6-rc.d/settings-check) runs this."""
    monkeypatch.setenv('OP_TRITON_PRELOAD', 'yolo')
    assert main() == EX_CONFIG == 78
    assert 'OP_TRITON_PRELOAD was renamed to OP_MODEL_PRELOAD' in capsys.readouterr().err


def test_the_settings_check_exits_0_when_no_retired_name_is_set(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in RETIRED_ENV:
        monkeypatch.delenv(name, raising=False)
    assert main() == 0
    assert capsys.readouterr().err == ''


def test_the_module_runs_as_the_oneshot_command_does() -> None:
    """``python -m src.config.retired_env``: the exit status and the message are what the oneshot's
    failure shows in the container log."""
    base = {'PATH': os.environ['PATH'], 'PYTHONPATH': str(REPO_ROOT)}
    run = [sys.executable, '-m', 'src.config.retired_env']
    refused = subprocess.run(
        run,
        env={**base, 'TRITON_URL': 'http://x'},
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
        check=False,
    )
    assert refused.returncode == 78
    assert 'TRITON_URL' in refused.stderr
    clean = subprocess.run(
        run, env=base, capture_output=True, text=True, cwd=REPO_ROOT, timeout=60, check=False
    )
    assert clean.returncode == 0, clean.stderr


def test_a_region_detection_field_is_refused_by_the_prefix_naming_the_profile_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_REGION_DETECTION_TEXT_FORMAT', '[A-Z]')
    with pytest.raises(RuntimeError, match='OP_REGION_DETECTION_TEXT_FORMAT was removed') as caught:
        reject_retired_env()
    assert 'Region profiles' in str(caught.value)


def test_the_exact_name_message_wins_over_the_prefix_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_REGION_DETECTION_IDENTITY_TEXT', 'true')
    with pytest.raises(RuntimeError) as caught:
        reject_retired_env()
    message = str(caught.value)
    assert message.count('OP_REGION_DETECTION_IDENTITY_TEXT was') == 1
    assert 'plate_text field of the region profile' in message
    assert 'renamed to' not in message


def test_a_name_that_only_looks_like_the_prefix_is_not_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_REGION_DETECTIONX', '1')
    reject_retired_env()  # raises when the prefix matched
    assert os.environ['OP_REGION_DETECTIONX'] == '1'
