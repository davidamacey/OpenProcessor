"""Where an install's time went: one row per `=== step ===`, one per model step and per engine."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from installer_harness import PROJECT, RELEASE, REPO_ROOT, SCRIPT, install, run_bash


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed
    from installer_snapshots import Restore

MODEL_SETUP = REPO_ROOT / 'scripts' / 'lib' / 'model_setup.sh'
TABLE_ROW = re.compile(r'^ +(\d+\.\d)s  (ok|failed)  (.+)$')
UTC = re.compile(r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$')


def _headings(out: str) -> list[str]:
    return re.findall(r'^=== (.+) ===$', out, flags=re.MULTILINE)


def _table(out: str) -> list[tuple[float, str, str]]:
    after = out[out.index('Step timings') :]
    rows = [TABLE_ROW.match(line) for line in after.splitlines()]
    return [(float(m[1]), m[2], m[3]) for m in rows if m]


def _timings_file(shimmed: Shimmed) -> tuple[Path, list[list[str]]]:
    files = sorted((shimmed.root / 'inst' / '.install').glob('timings-*.tsv'))
    assert len(files) == 1, files
    return files[0], [line.split('\t') for line in files[0].read_text().splitlines()]


def test_a_dry_run_prints_one_timing_row_per_step_heading(shimmed: Shimmed) -> None:
    done = shimmed.run(
        ['--dry-run', '--unattended', '--dir', 'inst', '--project', PROJECT, '--version', RELEASE]
    )
    assert done.returncode == 0, done.stderr[-3000:]
    table = _table(done.stdout)
    assert sorted(name for _, _, name in table) == sorted(_headings(done.stdout))
    assert [s for s, _, _ in table] == sorted((s for s, _, _ in table), reverse=True)


def test_an_install_writes_its_step_timings_to_a_private_file(shimmed: Shimmed) -> None:
    done = install(shimmed)
    assert done.returncode == 0, done.stderr[-3000:]
    path, rows = _timings_file(shimmed)
    assert path.stat().st_mode & 0o777 == 0o600
    assert all(len(row) == 4 for row in rows), rows
    assert all(UTC.match(row[1]) and re.match(r'^\d+\.\d$', row[2]) for row in rows), rows
    names = [row[0] for row in rows]
    assert set(_headings(done.stdout)) <= set(names)
    assert 'yolo_weights' in names
    assert {row[3] for row in rows} == {'ok'}


def test_the_step_an_install_died_in_is_recorded_as_failed(shimmed: Shimmed) -> None:
    shimmed.flag('up_fail')
    done = install(shimmed)
    assert done.returncode != 0
    _, rows = _timings_file(shimmed)
    assert rows[-1][0] == 'Start'
    assert rows[-1][3] == 'failed'


def test_step_timing_works_without_epochrealtime(tmp_path: Path) -> None:
    script = (
        f'OP_SOURCE_ONLY=1; source "{SCRIPT}"; unset EPOCHREALTIME; set -u; '
        f'OP_DIR="{tmp_path}"; mkdir -p "{tmp_path}/.install"; '
        'date() { echo $((1000 + SECONDS)); }; '
        'log_step one; SECONDS=$((SECONDS + 7)); log_step two'
    )
    done = run_bash(script)
    assert done.returncode == 0, done.stderr
    (path,) = (tmp_path / '.install').glob('timings-*.tsv')
    name, _, seconds, result = path.read_text().splitlines()[0].split('\t')
    assert (name, result) == ('one', 'ok')
    assert 7.0 <= float(seconds) < 9.0


def _engines(tmp_path: Path, failing: str = '') -> tuple[str, list[str], list[str]]:
    """The engines group with two models' engines listed and the timing hooks of the installer."""
    listed = (
        '{"model": "yolo", "version": 1, "precision": "fp16"}\\n'
        '{"model": "scrfd", "version": 1, "precision": "fp16"}\\n'
    )
    script = (
        f'source "{MODEL_SETUP}"; OP_DIR="{tmp_path}"; mkdir -p "{tmp_path}/.install"; sleep() {{ :; }}; '
        'op_now_us() { printf -v "$1" %s 0; }; '
        f'op_timing_row() {{ echo "$1|$3" >> "{tmp_path}/rows"; }}; '
        f'dc() {{ case "$*" in *engines\\ needed*) printf \'{listed}\';; '
        f'*build_engines*) local got; got="$(cat)"; echo "$got" >> "{tmp_path}/built"; '
        f'[[ -z "{failing}" || "$got" != *\'"{failing or "-"}"\'* ]];; esac; }}; '
        'model_setup_run_groups core engines'
    )
    done = run_bash(script)
    rows = (tmp_path / 'rows').read_text().splitlines()
    built = (tmp_path / 'built').read_text().splitlines()
    return done.stdout + done.stderr, rows, built


def test_each_engine_has_a_timing_row_and_a_progress_line(tmp_path: Path) -> None:
    out, rows, built = _engines(tmp_path)
    assert 'engine 1 of 2: yolo' in out, out
    assert 'engine 2 of 2: scrfd' in out, out
    assert rows == ['engine yolo|ok', 'engine scrfd|ok', 'engines_build|ok']
    assert len(built) == 2


def test_a_failed_engine_does_not_stop_the_next_and_its_timing_says_failed(
    tmp_path: Path,
) -> None:
    out, rows, _ = _engines(tmp_path, failing='yolo')
    assert 'failed_groups=engines' in out, out
    assert rows[:2] == ['engine yolo|failed', 'engine scrfd|ok']
    assert rows[-1] == 'engines_build|failed'


def test_a_line_that_is_no_engine_request_fails_the_step(tmp_path: Path) -> None:
    script = (
        f'source "{MODEL_SETUP}"; OP_DIR="{tmp_path}"; mkdir -p "{tmp_path}/.install"; sleep() {{ :; }}; '
        'dc() { case "$*" in *engines\\ needed*) echo "Error: no card";; *) echo "$*" >&2; return 0;; esac; }; '
        'model_setup_run_groups core engines'
    )
    done = run_bash(script)
    assert 'failed_groups=engines' in done.stdout, done.stdout + done.stderr


def test_a_dry_run_on_the_install_folder_itself_writes_no_timings(
    shimmed: Shimmed, restore: Restore
) -> None:
    restore('installed', shimmed)
    install_dir = shimmed.root / 'inst' / '.install'
    before = sorted(install_dir.glob('timings-*'))
    done = shimmed.run(['--uninstall', '--dry-run', '--unattended', '--dir', 'inst'])
    assert done.returncode == 0, done.stderr[-3000:]
    assert sorted(install_dir.glob('timings-*')) == before
