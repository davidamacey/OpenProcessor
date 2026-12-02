"""``op.periodic.phone_upload_sweep``: an upload nobody has touched for the expiry goes with all its files,
one that is still being sent stays, and one tick is bounded.

Each upload is the files of one tusd id: ``<id>``, ``<id>.info`` and a lock file. The data file's
modification time moves with every chunk; the ``.info`` file is written once at creation, so the
age of an upload is the newest of its files, never one file alone.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import TYPE_CHECKING

import pytest

from src.services.periodic import phone_upload_sweep as sweep
from src.services.periodic.runner import PeriodicTickError


if TYPE_CHECKING:
    from pathlib import Path

HOUR = 3600.0
NOW = time.time()


def _file(root: Path, name: str, age_h: float) -> Path:
    path = root / name
    path.write_bytes(b'x')
    stamp = NOW - age_h * HOUR
    os.utime(path, (stamp, stamp))
    return path


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / 'phone-uploads'
    folder.mkdir()
    monkeypatch.setenv('OP_PHONE_UPLOAD_ROOT', str(folder))
    return folder


def test_an_upload_untouched_past_the_expiry_goes_with_every_one_of_its_files(root: Path) -> None:
    for name in ('12-aaa', '12-aaa.info', '12-aaa.lock'):
        _file(root, name, 73)

    counts = sweep.sweep(root, NOW, 72 * HOUR)

    assert (counts.uploads, counts.files) == (1, 3)
    assert list(root.iterdir()) == []


def test_an_upload_still_being_sent_stays_although_its_info_file_is_old(root: Path) -> None:
    # many uploads, so that the order the folder lists their files in cannot hide a rule that reads one file
    for n in range(40):
        _file(root, f'12-{n:03d}.info', 100)
        _file(root, f'12-{n:03d}', 1)

    counts = sweep.sweep(root, NOW, 72 * HOUR)

    assert counts.uploads == 0
    assert len(list(root.iterdir())) == 80


def test_a_finished_upload_whose_data_was_moved_leaves_only_an_info_file_that_ages_out(
    root: Path,
) -> None:
    _file(root, '12-ccc.info', 80)
    _file(root, '13-ddd.info', 2)

    sweep.sweep(root, NOW, 72 * HOUR)

    assert [p.name for p in root.iterdir()] == ['13-ddd.info']


def test_a_directory_and_a_link_are_left_alone(root: Path, tmp_path: Path) -> None:
    (root / 'subdir').mkdir()
    target = _file(tmp_path, 'elsewhere', 500)
    (root / '12-eee').symlink_to(target)
    os.utime(root / 'subdir', (NOW - 500 * HOUR, NOW - 500 * HOUR))

    sweep.sweep(root, NOW, 72 * HOUR)

    assert sorted(p.name for p in root.iterdir()) == ['12-eee', 'subdir']
    assert target.exists()


def test_one_tick_removes_at_most_its_bound_and_the_rest_wait_for_the_next(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweep, 'MAX_UPLOADS', 3)
    for n in range(5):
        _file(root, f'1-{n:03d}', 90)

    first = sweep.sweep(root, NOW, 72 * HOUR)
    second = sweep.sweep(root, NOW, 72 * HOUR)

    assert (first.uploads, second.uploads) == (3, 2)
    assert list(root.iterdir()) == []


def test_a_tick_reads_at_most_its_bound_of_entries(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweep, 'MAX_ENTRIES', 2)
    for n in range(6):
        _file(root, f'1-{n:03d}', 90)

    counts = sweep.sweep(root, NOW, 72 * HOUR)

    assert counts.uploads == 2
    assert len(list(root.iterdir())) == 4


def test_the_tick_takes_its_expiry_from_the_setting(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _file(root, '1-old', 30)
    monkeypatch.setenv('OP_PHONE_UPLOAD_EXPIRE_H', '24')

    report = asyncio.run(sweep.tick())

    assert report.done == ['phone-uploads']
    assert list(root.iterdir()) == []


def test_the_default_expiry_is_seventy_two_hours(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_PHONE_UPLOAD_EXPIRE_H', raising=False)
    _file(root, '1-fresh', 71)
    _file(root, '1-stale', 73)

    asyncio.run(sweep.tick())

    assert [p.name for p in root.iterdir()] == ['1-fresh']


def test_a_folder_the_worker_cannot_see_fails_the_tick_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PHONE_UPLOAD_ROOT', str(tmp_path / 'missing'))
    with pytest.raises(PeriodicTickError, match='not a folder'):
        asyncio.run(sweep.tick())
