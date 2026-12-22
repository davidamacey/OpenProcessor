"""Step 9 of the restore: only the files the store lacks come back, from the newest snapshot that holds them.

Offline: an in-process restic stand-in holds each snapshot as ``{absolute path: bytes}`` and restores with the
documented ``--overwrite never`` meaning (a file already at the target is skipped), so the tests read the real
paths under a temporary folder. The real ``restic restore`` against a repository is the live test's.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.clients.restic import ResticClient, RestoreSummary, Snapshot
from src.clients.storage.roots import RootedStore
from src.db.repos.backup_runs import RunRow
from src.domain.maintenance import RestoreJournal
from src.services.backup import restore_files, targets, verify
from tests._fake_args import fake_as


KEY_KEPT = 'store/projects/7/originals/aa/kept'
KEY_LOST = 'store/projects/7/originals/bb/lost'
KEY_NOWHERE = 'store/projects/7/originals/cc/nowhere'


@dataclass
class FakeRestic:
    held: dict[str, dict[str, bytes]]
    times: dict[str, dt.datetime] = field(default_factory=dict)
    paths: dict[str, tuple[str, ...]] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def snapshots(
        self, *, timeout_s: float, tags: tuple[str, ...] | list[str] = ()
    ) -> list[Snapshot]:
        self.calls.append({'snapshots': list(tags)})
        return [
            Snapshot(
                id=s,
                time=self.times[s],
                tags=tuple(tags),
                paths=self.paths.get(s, ()),
                hostname='openprocessor',
            )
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
    lost = restore_files.put_back(fake_as(ResticClient, client), ['aaaaaaaa'], want, tmp_path)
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

    lost = restore_files.put_back(fake_as(ResticClient, client), ['bbbbbbbb'], want, scratch)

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
    order = restore_files.newest_first(fake_as(ResticClient, client), 'point-run')
    assert order == [new, old]
    assert client.calls[0] == {'snapshots': ['op', 'run:point-run', 'files']}
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    want = restore_files.wanted([KEY_LOST], store, [])
    assert restore_files.put_back(fake_as(ResticClient, client), order, want, scratch) == []
    assert Path(lost_path).read_bytes() == b'pass B'


def test_the_last_pass_comes_first_when_the_clock_stepped_back(tmp_path: Path) -> None:
    first, last = 'aaaaaaaa', 'cccccccc'
    client = FakeRestic(
        held={first: {}, last: {}},
        times={
            first: dt.datetime(2026, 11, 30, 3, 40, tzinfo=dt.UTC),
            last: dt.datetime(2026, 11, 30, 3, 0, tzinfo=dt.UTC),
        },
        paths={last: ('/scratch/jobs/0b2c0000-0000-4000-8000-000000000000/manifest',)},
    )
    assert restore_files.newest_first(fake_as(ResticClient, client), 'point-run') == [last, first]


def test_nothing_to_restore_calls_no_restore(tmp_path: Path) -> None:
    client = FakeRestic(held={'aaaaaaaa': {}})
    want = restore_files.wanted([], tmp_path / 'store', [])
    assert restore_files.put_back(fake_as(ResticClient, client), ['aaaaaaaa'], want, tmp_path) == []
    assert client.calls == []


def test_the_store_answers_whether_each_original_is_there_without_the_front(tmp_path: Path) -> None:
    import asyncio

    rooted = RootedStore({'store': _store(tmp_path)})
    present = restore_files.store_presence(rooted)

    async def ask() -> list[bool]:
        return [a is True for a in await present(7, [KEY_KEPT, KEY_LOST])]

    assert asyncio.run(ask()) == [True, False]


def test_step_nine_asks_the_store_not_the_front_so_the_offline_restore_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The offline restore stops the front (``api``) before it swaps the database; step 9 used to ask the front's
    photo-path service whether the originals were there and died on ``ConnectError`` (chapter 11 gate, C11-4)."""
    import asyncio

    store = _store(tmp_path)
    lost_path = str(store / KEY_LOST.removeprefix('store/'))
    client = FakeRestic(
        held={'bbbbbbbb': {lost_path: b'lost then'}},
        times={'bbbbbbbb': dt.datetime(2026, 11, 30, 3, 0, tzinfo=dt.UTC)},
    )

    def front_is_down() -> Any:
        raise ConnectionError(
            'photo-path originals_present: ConnectError [Errno -2] Name or service not known'
        )

    async def originals_presence(_server: Any, _database: str, present: Any = None) -> Any:
        ask = present or front_is_down().originals_present
        keys = [KEY_KEPT, KEY_LOST, KEY_NOWHERE]
        answers = await ask(7, keys)
        missing = tuple(k for k, a in zip(keys, answers, strict=True) if a is not True)
        return verify.SampleResult(
            sampled=len(keys), matched=len(keys) - len(missing), missing=missing
        )

    recorded: list[dict[str, Any]] = []

    async def add_restore_detail(_session: Any, _run_id: Any, detail: dict[str, Any]) -> None:
        recorded.append(detail)

    async def point_and_client(_journal: Any) -> Any:
        return 'point-run', client

    async def no_models() -> list[Any]:
        return []

    @contextlib.asynccontextmanager
    async def session_scope(*_a: Any, **_k: Any) -> Any:
        yield object()

    @contextlib.contextmanager
    def scratch_folder(_name: str) -> Any:
        folder = tmp_path / 'scratch'
        folder.mkdir()
        yield SimpleNamespace(path=folder)

    monkeypatch.setattr(restore_files, '_point_and_client', point_and_client)
    monkeypatch.setattr(
        restore_files,
        'DatabaseSettings',
        SimpleNamespace(from_env=lambda: SimpleNamespace(name='op')),
    )
    monkeypatch.setattr(restore_files.dump_restore, 'Server', lambda *_a, **_k: object())
    monkeypatch.setattr(restore_files.verify, 'originals_presence', originals_presence)
    monkeypatch.setattr(
        restore_files, 'build_rooted_store', lambda _paths: RootedStore({'store': store})
    )
    monkeypatch.setattr(restore_files, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(restore_files, '_local_store', lambda: store)
    monkeypatch.setattr(restore_files, '_folders', lambda _promoted: [])
    monkeypatch.setattr(restore_files.model_registry, 'all_live', no_models)
    monkeypatch.setattr(restore_files, 'ScratchFolder', scratch_folder)
    monkeypatch.setattr(restore_files, 'async_session_factory', lambda: session_scope)
    monkeypatch.setattr(restore_files, 'deployment_tx', session_scope)
    monkeypatch.setattr(restore_files.runs_repo, 'add_restore_detail', add_restore_detail)

    journal = SimpleNamespace(run_id='11111111-1111-4111-8111-111111111111')
    asyncio.run(restore_files._restore_files(fake_as(RestoreJournal, journal)))

    assert Path(lost_path).read_bytes() == b'lost then'
    [detail] = recorded
    assert detail['originals_put_back'] == 1
    assert detail['originals_not_in_copy_keys'] == [KEY_NOWHERE]


# --- what a restore row says ------------------------------------------------------------------------------


def _restore_run(detail: dict[str, Any] | None, **over: Any) -> RunRow:
    at = dt.datetime(2026, 12, 1, 3, 0, tzinfo=dt.UTC)
    values: dict[str, Any] = dict.fromkeys(RunRow.__dataclass_fields__)
    values |= {
        'run_key': 1,
        'run_id': uuid.UUID('5d0f3c1a-7e2b-4a69-9c84-1b6e2d7f0a35'),
        'target_key': 1,
        'target_id': uuid.UUID('9a4c2e71-3b8d-4f06-8e15-c7d0b2a6f394'),
        'kind': 'restore',
        'status': 'succeeded',
        'started_at': at,
        'finished_at': at,
        'files_snapshots': [],
        'detail': detail,
    }
    return RunRow(**(values | over))


def test_a_restore_that_could_not_put_every_original_back_says_so() -> None:
    message = targets.run_wire(
        _restore_run(
            {
                'originals_not_in_copy': 7,
                'originals_not_in_copy_keys': [
                    f'store/projects/7/originals/aa/photo{n}.jpg' for n in range(7)
                ],
            }
        )
    ).message
    assert message.startswith('Restore finished.')
    assert '7 original files could not be put back' in message
    assert 'photo0.jpg' in message
    assert 'and 2 more' in message
    assert 'store/projects' not in message


def test_one_missing_original_is_said_in_the_singular() -> None:
    message = targets.run_wire(
        _restore_run(
            {'originals_not_in_copy': 1, 'originals_not_in_copy_keys': ['store/a/one.jpg']}
        )
    ).message
    assert '1 original file could not be put back' in message


@pytest.mark.parametrize('detail', [None, {}, {'originals_not_in_copy': 0}])
def test_a_restore_that_put_everything_back_just_says_it_finished(
    detail: dict[str, Any] | None,
) -> None:
    assert targets.run_wire(_restore_run(detail)).message == 'Restore finished.'
