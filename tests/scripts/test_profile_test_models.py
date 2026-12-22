"""profile_test_models.sh: the card profile's view of a model repository, and the source left untouched."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/test/profile_test_models.sh'
DETECTOR = 'yolov11_small_trt_end2end'  # the profile's batch is written into its config
FIXED = 'paddleocr_rec_trt_uint8'  # the profile keeps its committed batch
UNLISTED = 'yolo26_small_trt'  # not listed by generate_all_configs: keeps the tracked copy
MODELS = (DETECTOR, FIXED, UNLISTED)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    repo = tmp_path / 'repo'
    for name in MODELS:
        (repo / name / '1').mkdir(parents=True)
        (repo / name / '1' / 'model.safetensors').write_bytes(b'weights of ' + name.encode())
        tracked = (ROOT / 'models' / name / 'config.pbtxt').read_text()
        (repo / name / 'config.pbtxt').write_text('# the source repository\n' + tracked)
    # left by an earlier profile run: a copy onto it through the hard link would change the source
    (repo / DETECTOR / 'config.pbtxt.backup').write_text('an old backup\n')
    return repo


def state(folder: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(folder.rglob('*'))
        if p.is_file()
    }


def run(*args: str, path: str | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if path:
        env['PATH'] = f'{path}:{env["PATH"]}'
    return subprocess.run(
        ['bash', str(SCRIPT), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def view_of(source: Path) -> Path:
    return source.parent / f'{source.name}-small'


def make_view(source: Path) -> subprocess.CompletedProcess[str]:
    return run('--from', str(source), '--to', str(view_of(source)), '--profile', 'small')


def test_the_view_has_the_profiles_configs_and_the_source_is_untouched(source: Path) -> None:
    before = state(source)
    done = make_view(source)
    assert done.returncode == 0, done.stderr
    view = view_of(source)

    assert 'max_batch_size: 16' in (view / DETECTOR / 'config.pbtxt').read_text()
    for name in (FIXED, UNLISTED):
        tracked = (ROOT / 'models' / name / 'config.pbtxt').read_text()
        got = (view / name / 'config.pbtxt').read_text()
        assert [x for x in got.splitlines() if 'batch' in x] == [
            x for x in tracked.splitlines() if 'batch' in x
        ]
        assert '# the source repository' not in got
    assert (view / FIXED / '1/model.safetensors').samefile(source / FIXED / '1/model.safetensors')
    assert not list(view.rglob('*.backup'))
    assert state(source) == before


def test_a_second_run_changes_nothing_and_adds_what_is_missing(source: Path) -> None:
    assert make_view(source).returncode == 0
    view = view_of(source)
    first = state(view)
    assert make_view(source).returncode == 0
    assert state(view) == first

    (source / FIXED / '1' / 'added').write_text('new')
    assert make_view(source).returncode == 0
    assert (view / FIXED / '1' / 'added').read_text() == 'new'


def test_a_view_on_another_filesystem_is_refused(source: Path, tmp_path: Path) -> None:
    fake = tmp_path / 'bin'
    fake.mkdir()
    (fake / 'stat').write_text('#!/bin/sh\ncase "$3" in */repo) echo 1 ;; *) echo 2 ;; esac\n')
    (fake / 'stat').chmod(0o755)
    done = run(
        '--from', str(source), '--to', str(view_of(source)), '--profile', 'small', path=str(fake)
    )
    assert done.returncode != 0
    assert 'must be on the filesystem of the source' in done.stderr
    assert not view_of(source).exists()


def test_diff_names_the_models_whose_config_differs_and_changes_nothing(source: Path) -> None:
    (source / UNLISTED / 'config.pbtxt').write_bytes(
        (ROOT / 'models' / UNLISTED / 'config.pbtxt').read_bytes()
    )
    before = state(source)
    done = run('--from', str(source), '--diff')
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == sorted([DETECTOR, FIXED])
    assert state(source) == before
    assert not view_of(source).exists()
