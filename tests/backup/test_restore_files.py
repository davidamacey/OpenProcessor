"""Step 9 of the restore: only the files the store lacks come back, from the newest snapshot that holds them.

Offline: an in-process restic stand-in holds each snapshot as ``{absolute path: bytes}`` and restores with the
documented ``--overwrite never`` meaning (a file already at the target is skipped), so the tests read the real
paths under a temporary folder. The real ``restic restore`` against a repository is the live test's.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.clients.restic import RestoreSummary, Snapshot
from src.services.backup import restore_files


KEY_KEPT = 'store/projects/7/originals/aa/kept'
KEY_LOST = 'store/projects/7/originals/bb/lost'
KEY_NOWHERE = 'store/projects/7/originals/cc/nowhere'


@dataclass
class FakeRestic:
    held: dict[str, dict[str, bytes]]
    times: dict[str, dt.datetime] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def snapshots(
        self, *, timeout_s: float, tags: tuple[str, ...] | list[str] = ()
    ) -> list[Snapshot]:
        self.calls.append({'snapshots': list(tags)})
        return [
            Snapshot(id=s, time=self.times[s], tags=tuple(tags), paths=(), hostname='openprocessor')
            for s in self.held
        ]

    def restore(
        self,
        snapshot: str,
        *,
        target: Path,
        overwrite: str,
        timeout_s: float,
        include_file: Path | None = None,
        **_: Any,
    ) -> RestoreSummary:
        assert include_file is not None
        wanted = include_file.read_text(encoding='utf-8').split()
        self.calls.append({'restore': snapshot, 'overwrite': overwrite, 'wanted': wanted})
        restored = 0
        for path, data in self.held[snapshot].items():
            if not any(path == w or path.startswith(w.rstrip('/') + '/') for w in wanted):
                continue
            out = target / path.lstrip('/')
            if overwrite == 'never' and out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            restored += 1
        return RestoreSummary(restored, restored, 0, 0, 0)


def _store(tmp_path: Path) -> Path:
    store = tmp_path / 'store'
    kept = store / KEY_KEPT.removeprefix('store/')
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b'kept now')
    return store


def test_only_missing_originals_are_listed_and_the_folders_follow(tmp_path: Path) -> None:
    store = tmp_path / 'store'
    want = restore_files.wanted([KEY_LOST], store, [tmp_path / 'state' / 'projects'])
    assert want.paths == (
        str(store / 'projects/7/originals/bb/lost'),
        str(tmp_path / 'state' / 'projects'),
    )
    assert want.missing_keys == (KEY_LOST,)


def test_a_bucket_store_restores_no_original_and_lists_every_missing_one(tmp_path: Path) -> None:
    want = restore_files.wanted([KEY_LOST], None, [tmp_path / 'models' / 'cars'])
    assert want.paths == (str(tmp_path / 'models' / 'cars'),)
    client = FakeRestic(held={'aaaaaaaa': {}})
    lost = restore_files.put_back(client, ['aaaaaaaa'], want, tmp_path)  # type: ignore[arg-type]
    assert lost == [KEY_LOST]


def test_missing_files_come_back_and_existing_ones_are_untouched(tmp_path: Path) -> None:
    store = _store(tmp_path)
    kept = store / KEY_KEPT.removeprefix('store/')
    before = (kept).stat()
    state = tmp_path / 'state' / 'training_runs'
    state.mkdir(parents=True)
    (state / 'best.onnx').write_bytes(b'trained now')
    onnx_before = (state / 'best.onnx').stat()
    lost_path = str(store / KEY_LOST.removeprefix('store/'))
    client = FakeRestic(
        held={
            'bbbbbbbb': {
                str(kept): b'kept then',
                lost_path: b'lost then',
                str(state / 'best.onnx'): b'trained then',
                str(state / 'best.pt'): b'weights then',
            }
        }
    )
    want = restore_files.wanted([KEY_LOST, KEY_NOWHERE], store, [state])
    scratch = tmp_path / 'scratch'
    scratch.mkdir()

    lost = restore_files.put_back(client, ['bbbbbbbb'], want, scratch)  # type: ignore[arg-type]

    assert Path(lost_path).read_bytes() == b'lost then'
    assert (state / 'best.pt').read_bytes() == b'weights then'
    assert kept.read_bytes() == b'kept now'
    after = (kept).stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    onnx_after = (state / 'best.onnx').stat()
    assert (onnx_after.st_ino, onnx_after.st_mtime_ns) == (
        onnx_before.st_ino,
        onnx_before.st_mtime_ns,
    )
    assert lost == [KEY_NOWHERE]
    assert {c['overwrite'] for c in client.calls if 'restore' in c} == {'never'}
    assert str(kept) not in next(c['wanted'] for c in client.calls if 'restore' in c)


def test_the_newest_snapshot_of_the_point_wins(tmp_path: Path) -> None:
    store = tmp_path / 'store'
    lost_path = str(store / KEY_LOST.removeprefix('store/'))
    old, new = 'aaaaaaaa', 'cccccccc'
    client = FakeRestic(
        held={old: {lost_path: b'pass A'}, new: {lost_path: b'pass B'}},
        times={
            old: dt.datetime(2026, 11, 30, 3, 0, tzinfo=dt.UTC),
            new: dt.datetime(2026, 11, 30, 3, 40, tzinfo=dt.UTC),
        },
    )
    order = restore_files.newest_first(client, 'point-run')  # type: ignore[arg-type]
    assert order == [new, old]
    assert client.calls[0] == {'snapshots': ['op', 'run:point-run', 'files']}
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    want = restore_files.wanted([KEY_LOST], store, [])
    assert restore_files.put_back(client, order, want, scratch) == []  # type: ignore[arg-type]
    assert Path(lost_path).read_bytes() == b'pass B'


def test_nothing_to_restore_calls_no_restore(tmp_path: Path) -> None:
    client = FakeRestic(held={'aaaaaaaa': {}})
    want = restore_files.wanted([], tmp_path / 'store', [])
    assert restore_files.put_back(client, ['aaaaaaaa'], want, tmp_path) == []  # type: ignore[arg-type]
    assert client.calls == []
