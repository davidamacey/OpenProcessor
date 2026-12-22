"""The wait for the API to be READY (`scripts/lib/api_ready.sh`), shared by `./openprocessor start`
and the installer.

The container healthcheck only says the process is alive (`/live`); "the served models are still
loading" is a readiness state the CLI waits for, bounded, with progress. Every case here stubs the
two seams of the library (`_api_ready_fetch`, `_api_ready_sleep`), so no clock and no network run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT, run_bash
from test_cli_project import cli, inst


if TYPE_CHECKING:
    import subprocess
    from pathlib import Path

    from installer_harness import Shimmed

__all__ = ['inst']

LIB = REPO_ROOT / 'scripts' / 'lib' / 'api_ready.sh'


def _body(
    entries: list[tuple[str, str, str]], required: int = 7, loadable: tuple[str, ...] = ()
) -> str:
    """The body of a 503 `/ready`, in the shape `src/routers/health.py` writes it."""
    rows = ','.join(f'{{"name":"{n}","state":"{s}","reason":"{r}"}}' for n, s, r in entries)
    names = ','.join(f'"{n}"' for n in loadable)
    return (
        '{"status":"not_ready","version":"x","api_version":"v1","services":{'
        '"database":{"ok":true,"detail":"ok"},"frame_engine":{"ok":true,"detail":"ok","url":"t:8001"},'
        f'"models":{{"ok":false,"detail":"d","not_ready":[{rows}],"required":{required},"loadable":[{names}]}}}}}}'
    )


def _wait(tmp_path: Path, answers: list[tuple[str, str]], seconds: int = 60, **env: str):
    """Run api_ready_wait with these fetch answers in order; the last one repeats."""
    (tmp_path / 'answers').write_text('\n'.join(f'{code}\t{body}' for code, body in answers) + '\n')
    script = f"""
source scripts/lib/colors.sh
source {LIB}
echo 0 > "{tmp_path}/count"
_api_ready_fetch() {{
    local n total line
    n=$(( $(cat "{tmp_path}/count") + 1 ))
    echo $n > "{tmp_path}/count"
    total=$(wc -l < "{tmp_path}/answers")
    (( n > total )) && n=$total
    line="$(sed -n "${{n}}p" "{tmp_path}/answers")"
    printf '%s\\n%s\\n' "${{line%%$'\\t'*}}" "${{line#*$'\\t'}}"
}}
_api_ready_sleep() {{ :; }}
api_ready_wait http://api.test {seconds}
rc=$?
echo "fetches=$(cat "{tmp_path}/count") rc=$rc"
exit $rc
"""
    return run_bash(script, env={'PATH': '/usr/bin:/bin', 'HOME': str(tmp_path), **env})


def test_a_ready_api_returns_at_once(tmp_path: Path) -> None:
    done = _wait(tmp_path, [('200', '{"status":"ready"}')])
    assert done.returncode == 0, done.stderr
    assert 'fetches=1 rc=0' in done.stdout


def test_models_still_loading_are_waited_for_with_progress(tmp_path: Path) -> None:
    few = _body([('a', 'LOADING', ''), ('b', 'UNAVAILABLE', 'unloaded'), ('c', 'UNKNOWN', '')])
    one = _body([('c', 'LOADING', '')])
    done = _wait(tmp_path, [('503', few), ('503', one), ('200', '{"status":"ready"}')])
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'models READY 4 of 7' in done.stdout
    assert 'models READY 6 of 7' in done.stdout
    assert 'a (LOADING)' in done.stdout
    assert 'fetches=3' in done.stdout


def test_models_that_load_on_demand_are_not_counted_among_those_to_wait_for(tmp_path: Path) -> None:
    """Loadable models are never READY while idle; counting them would show 3 of 7 for ever."""
    body = _body([('a', 'LOADING', '')], required=7, loadable=('x', 'y', 'z'))
    done = _wait(tmp_path, [('503', body), ('200', '{"status":"ready"}')])
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'models READY 3 of 4' in done.stdout


def test_an_api_that_does_not_answer_yet_is_waited_for(tmp_path: Path) -> None:
    done = _wait(tmp_path, [('000', ''), ('000', ''), ('200', '{}')])
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'fetches=3' in done.stdout


def test_a_load_slower_than_the_bound_ends_in_still_loading_not_unhealthy(tmp_path: Path) -> None:
    loading = _body([('a', 'LOADING', '')])
    done = _wait(tmp_path, [('503', loading)], seconds=20)
    assert done.returncode == 2, done.stdout + done.stderr
    out = done.stdout + done.stderr
    assert 'still loading' in out
    assert 'openprocessor status' in out
    assert 'OP_READY_TIMEOUT' in out
    assert 'unhealthy' not in out


def test_an_engine_that_never_answers_ends_at_the_bound_naming_its_log(tmp_path: Path) -> None:
    down = '{"status":"not_ready","services":{"frame_engine":{"ok":false}}}'
    done = _wait(tmp_path, [('503', down)], seconds=20)
    assert done.returncode == 2, done.stdout + done.stderr
    out = done.stdout + done.stderr
    assert 'the frame engine does not answer' in out
    assert './openprocessor logs frame-engine' in out
    assert 'still loading' not in out


def test_models_that_cannot_load_fail_at_once_and_say_why(tmp_path: Path) -> None:
    broken = _body(
        [
            ('pe_image_encoder', 'MISSING', 'not in the model repository'),
            ('yolo', 'UNAVAILABLE', 'load failed: no model.plan'),
        ]
    )
    done = _wait(tmp_path, [('503', broken)], seconds=600)
    assert done.returncode == 1, done.stdout + done.stderr
    out = done.stdout + done.stderr
    assert 'fetches=1 ' in out
    assert 'pe_image_encoder' in out
    assert 'no model.plan' in out
    assert './openprocessor models repair' in out


def test_one_model_still_loading_keeps_the_wait_going_past_a_broken_one(tmp_path: Path) -> None:
    mixed = _body([('a', 'MISSING', 'not in the model repository'), ('b', 'LOADING', '')])
    done = _wait(tmp_path, [('503', mixed)], seconds=10)
    assert done.returncode == 2, done.stdout + done.stderr


def test_the_installers_health_cap_also_bounds_this_wait(tmp_path: Path) -> None:
    loading = _body([('a', 'LOADING', '')])
    done = _wait(tmp_path, [('503', loading)], seconds=3600, OP_HEALTH_TIMEOUT='10')
    assert done.returncode == 2
    assert int(done.stdout.rsplit('fetches=', 1)[1].split()[0]) < 10


def test_a_body_without_a_model_list_keeps_waiting(tmp_path: Path) -> None:
    done = _wait(
        tmp_path, [('503', '{"status":"not_ready","services":{"frame_engine":{"ok":false}}}')], 10
    )
    assert done.returncode == 2, done.stdout + done.stderr
    assert 'waiting for the frame engine' in done.stdout


def test_a_model_that_failed_to_load_ends_the_wait_naming_it_and_the_repair(tmp_path: Path) -> None:
    broken = _body([('pe_crop_encoder', 'UNAVAILABLE', 'load failed: out of memory')])
    done = _wait(tmp_path, [('503', broken)], seconds=3600)
    assert done.returncode == 1, done.stdout + done.stderr
    out = done.stdout + done.stderr
    assert 'fetches=1 ' in out
    assert 'pe_crop_encoder (UNAVAILABLE): load failed: out of memory' in out
    assert './openprocessor models repair' in out


def _fetches(done) -> int:
    return int(done.stdout.rsplit('fetches=', 1)[1].split()[0])


# A model the engine holds unloaded and no call asks for: nothing says it failed, and nothing moves.
_STUCK = _body([('a', 'UNAVAILABLE', '')])


def test_a_wait_that_cannot_move_ends_at_the_stall_bound(tmp_path: Path) -> None:
    done = _wait(tmp_path, [('503', _STUCK)], seconds=3600)
    assert done.returncode == 1, done.stdout + done.stderr
    out = done.stdout + done.stderr
    assert 'no model is loading and nothing changed for 600 s' in out
    assert 'a (UNAVAILABLE): no reason given' in out
    assert './openprocessor models repair' in out
    assert 100 < _fetches(done) < 200  # 600 s of 5 s steps, not the 3600 s bound


def test_the_stall_bound_is_a_setting(tmp_path: Path) -> None:
    done = _wait(tmp_path, [('503', _STUCK)], seconds=3600, OP_READY_STALL_S='30')
    assert done.returncode == 1, done.stdout + done.stderr
    assert 'nothing changed for 30 s' in done.stdout + done.stderr
    assert _fetches(done) < 12


def test_a_stall_bound_that_is_no_number_is_named_and_the_default_used(tmp_path: Path) -> None:
    done = _wait(tmp_path, [('503', _STUCK)], seconds=3600, OP_READY_STALL_S='10m')
    assert done.returncode == 1, done.stdout + done.stderr
    out = done.stdout + done.stderr
    assert 'OP_READY_STALL_S=10m is not a whole number of seconds: using 600' in out
    assert 'nothing changed for 600 s' in out


@pytest.mark.parametrize(
    'body',
    [
        _body([('a', 'LOADING', '')]),
        # the engine loads its start list before it listens: no model list, and no stall
        '{"status":"not_ready","services":{"frame_engine":{"ok":false}}}',
        _body([('a', 'UNKNOWN', 'repository index timeout after 2.0s')]),
    ],
    ids=['loading', 'engine-not-answering', 'index-unreadable'],
)
def test_a_wait_that_may_still_move_is_never_called_stalled(tmp_path: Path, body: str) -> None:
    done = _wait(tmp_path, [('503', body)], seconds=1200, OP_READY_STALL_S='30')
    assert done.returncode == 2, done.stdout + done.stderr
    assert 'nothing changed' not in done.stdout + done.stderr


def test_any_change_restarts_the_stall_clock(tmp_path: Path) -> None:
    other = _body([('b', 'UNAVAILABLE', '')])
    answers = [('503', _STUCK)] * 5 + [('503', other)] * 5 + [('200', '{}')]
    done = _wait(tmp_path, answers, seconds=3600, OP_READY_STALL_S='30')
    assert done.returncode == 0, done.stdout + done.stderr


# --- ./openprocessor start ---------------------------------------------------


def _start(shimmed: Shimmed, inst: Path, **env: str) -> subprocess.CompletedProcess:
    shimmed.flag('allow_mutations')
    return cli(shimmed, inst, 'start', **env)


def test_start_returns_once_the_api_is_ready(shimmed: Shimmed, inst: Path) -> None:
    done = _start(shimmed, inst)
    assert done.returncode == 0, done.stderr
    assert any('/ready' in ln for ln in shimmed.log_lines('curl'))


def test_start_while_models_load_says_still_loading_and_exits_2(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('api_not_ready')
    shimmed.flag('ready_503_body', _body([('a', 'LOADING', '')]))
    done = _start(shimmed, inst, OP_READY_TIMEOUT='1')
    assert done.returncode == 2, done.stdout + done.stderr
    out = done.stdout + done.stderr
    assert 'still loading' in out
    assert 'unhealthy' not in out


def test_start_with_models_that_were_never_built_exits_1_and_names_the_fix(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('api_not_ready')
    shimmed.flag('ready_503_body', _body([('yolo', 'MISSING', 'not in the model repository')]))
    done = _start(shimmed, inst, OP_READY_TIMEOUT='600')
    assert done.returncode == 1, done.stdout + done.stderr
    assert './openprocessor models repair' in done.stdout + done.stderr


def test_status_shows_how_far_the_models_are_while_the_api_is_not_ready(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('api_not_ready')
    shimmed.flag('ready_503_body', _body([('a', 'LOADING', '')]))
    done = cli(shimmed, inst, 'status')
    assert done.returncode == 0, done.stderr
    assert 'models READY 6 of 7: waiting for a (LOADING)' in done.stdout


def test_status_adds_no_model_line_once_the_api_is_ready(shimmed: Shimmed, inst: Path) -> None:
    done = cli(shimmed, inst, 'status')
    assert done.returncode == 0, done.stderr
    assert 'Models:' not in done.stdout


@pytest.mark.parametrize('text', ['OP_READY_TIMEOUT'])
def test_the_help_names_the_bound(shimmed: Shimmed, inst: Path, text: str) -> None:
    done = cli(shimmed, inst, 'help')
    assert text in done.stdout
