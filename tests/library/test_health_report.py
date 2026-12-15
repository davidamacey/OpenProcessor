"""The health report: what the nightly check reports and the scan's findings step (chapter 9, lane L-HR).

The first half is offline (fakes for the front, the store and the statements). The second half needs
PostgreSQL and is pending the wave run: ``-m db``. The checks the gate reads are a planted unknown file, a
removed original and a flipped byte, each reported once; the run's time limit; and that nothing is written,
moved or deleted.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from db._library_people_seed import PeopleWorld, new_people_world

from src.clients.photo_path_errors import PhotoPathError
from src.core.exceptions import RequestRejectedError
from src.db.models.library_complete import HEALTH_KINDS
from src.db.repos import library_health as repo
from src.domain import health_words
from src.domain.content_ref import ContentRef
from src.schemas.curation.library_running import HealthFinding
from src.services.curation.bulk_ingest.folder_scan import SETTLE_S
from src.services.library import health_report as hr
from tests._fake_args import fake_job_context, fake_photo_path_client


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

PROJECT = uuid.UUID('3b1f0c52-7a4e-4f3b-9d0a-2c6e8a1b5d44')


# --- the words ---------------------------------------------------------------------------------------


def test_every_kind_has_a_title_and_a_sentence_and_the_wire_model_serves_them() -> None:
    assert set(health_words.KIND_LABELS) == set(HEALTH_KINDS)
    for kind in HEALTH_KINDS:
        sentence = health_words.sentence_of(kind, 'source/photos/Trips/IMG_1.JPG', {})
        assert sentence.endswith('.')
        assert 'IMG_1.JPG' in sentence or kind == 'orphan_derived'
    assert 'library store' in health_words.sentence_of(
        'missing_original', 'store/x', {'where': 'store'}
    )
    assert HealthFinding.model_fields['kind_label'].is_required()


def test_the_report_sentence_counts_what_needs_a_look() -> None:
    assert health_words.report_sentence(0, capped=False, ever_run=False) == health_words.NOT_RUN_YET
    assert health_words.report_sentence(0, capped=False, ever_run=True) == health_words.NOTHING_OPEN
    assert health_words.report_sentence(1, capped=False, ever_run=True) == '1 problem needs a look.'
    assert health_words.report_sentence(10_000, capped=True, ever_run=True) == (
        '10,000+ problems need a look.'
    )


def test_a_finding_id_is_an_opaque_token_that_round_trips_and_refuses_a_stranger() -> None:
    token = hr.finding_id(42)
    assert '42' not in token
    assert hr.finding_key_of(token) == 42
    for bad in ('', 'not-a-token', hr.finding_id(1)[:-3] + 'zzz'):
        with pytest.raises(RequestRejectedError) as raised:
            hr.finding_key_of(bad)
        assert raised.value.status_code == 404


def test_the_check_never_repairs_or_deletes() -> None:
    source = inspect.getsource(hr)
    for word in (
        'forget_originals',
        'forget_derived',
        'unlink',
        'rmtree',
        'delete_prefix',
        'write_atomic',
    ):
        assert word not in source


# --- the fakes -----------------------------------------------------------------------------------------


class Ctx:
    """The job's context: the sessions are placeholders, every statement is replaced by a recorder."""

    def __init__(self, *, cancelled: bool = False) -> None:
        self.job_id: uuid.UUID | None = None
        self._cancelled = cancelled
        self.progress_calls = 0

    def cancelled(self) -> bool:
        return self._cancelled

    async def progress(self, *_: Any, **__: Any) -> None:
        self.progress_calls += 1

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        yield object()


class Recorder:
    """Stands in for ``library_health`` and the photo statements the service imports."""

    def __init__(
        self, photos: list[repo.CheckPhoto], uploaded: list[repo.UploadedPhoto] | None = None
    ):
        self.photos = photos
        self.uploaded = uploaded or []
        self.checked: list[int] = []
        self.upserts: list[repo.NewFinding] = []
        self.resolved_for: list[tuple[tuple[str, ...], list[int]]] = []
        self.unseen: list[tuple[str, str]] = []
        self.paths: list[tuple[str, list[str]]] = []
        self.requeue_runs = 0
        self.outdated_runs: list[Any] = []
        self.reopen_runs: list[Any] = []
        self.storyboard_runs: list[Any] = []
        self.motion_starts: list[Any] = []
        self.known: set[str] = set()
        self.held: set[str] = set()
        self.expected: list[dict[int, bytes | None]] = []
        self.by_sha: dict[bytes, tuple[int, str]] = {}
        self.names: dict[int, tuple[str | None, str]] = {}

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def count(*_: Any) -> int:
            return len(self.photos)

        async def next_to_check(
            _s: Any, _p: Any, skip: Any, limit: int, *, away: Any = ()
        ) -> list[repo.CheckPhoto]:
            rest = [
                p
                for p in self.photos
                if p.photo_key not in self.checked
                and p.photo_key not in skip
                and not p.storage_key.startswith(tuple(away))
            ]
            return rest[:limit]

        async def upsert(_s: Any, _p: Any, _job: Any, findings: Any) -> int:
            self.upserts += list(findings)
            return len(findings)

        async def upsert_current(_s: Any, _p: Any, _job: Any, findings: Any, expected: Any) -> int:
            self.expected.append(dict(expected))
            self.upserts += [f for f in findings if f.photo_key in expected]
            return len(findings)

        async def mark_current(_s: Any, _p: Any, expected: Any) -> int:
            self.checked += list(expected)
            return len(expected)

        async def sha_holders(_s: Any, _p: Any, shas: Any) -> dict[bytes, tuple[int, str]]:
            return {s: self.by_sha[s] for s in shas if s in self.by_sha}

        async def photo_names(_s: Any, _p: Any, keys: Any) -> dict[int, tuple[str | None, str]]:
            return {k: self.names[k] for k in keys if k in self.names}

        async def resolve_for(_s: Any, _p: Any, kinds: Any, keys: Any) -> int:
            self.resolved_for.append((tuple(kinds), list(keys)))
            return 0

        async def unseen(_s: Any, _p: Any, kind: str, prefix: str, _job: Any) -> int:
            self.unseen.append((kind, prefix))
            return 0

        async def resolve_paths(_s: Any, _p: Any, kind: str, paths: Any) -> int:
            self.paths.append((kind, list(paths)))
            return 0

        async def uploaded_page(
            _s: Any, _p: Any, after: int, limit: int
        ) -> list[repo.UploadedPhoto]:
            return [u for u in self.uploaded if u.photo_key > after][:limit]

        async def since(*_: Any) -> int:
            return len(self.checked)

        async def ingest_known(_s: Any, _source: str, keys: Any) -> set[str]:
            return {k for k in keys if k in self.known}

        async def still_held(_s: Any, _p: Any, keys: Any) -> set[str]:
            return {k for k in keys if k in self.held}

        async def no_orphans(*_: Any) -> dict[str, int]:
            return {}

        for name, fn in {
            'photo_count': count, 'next_to_check': next_to_check,
            'upsert_findings': upsert, 'upsert_findings_if_current': upsert_current,
            'mark_checked_if_current': mark_current, 'resolve_for_photos': resolve_for, 'resolve_unseen': unseen,
            'resolve_paths': resolve_paths, 'uploaded_page': uploaded_page, 'checked_since': since,
            'ingest_known': ingest_known,
        }.items():  # fmt: skip
            monkeypatch.setattr(repo, name, fn)
        monkeypatch.setattr(hr, 'keys_still_held', still_held)
        monkeypatch.setattr(hr, 'photos_by_sha256', sha_holders)
        monkeypatch.setattr(hr, 'photo_names', photo_names)
        monkeypatch.setattr(hr, 'photo_keys_by_image_id', no_orphans)

        async def requeue(_ctx: Any, _project: Any, *, should_stop: Any) -> int:
            self.requeue_runs += 1
            return 0

        async def outdated(_ctx: Any, project: Any, *, should_stop: Any) -> int:
            self.outdated_runs.append(project)
            return 0

        async def reopen(_ctx: Any, project: Any, *, should_stop: Any) -> int:
            self.reopen_runs.append(project)
            return 0

        async def motion(_ctx: Any, project: Any) -> bool:
            self.motion_starts.append(project)
            return True

        async def storyboards(_ctx: Any, project: Any, *, should_stop: Any) -> int:
            self.storyboard_runs.append(project)
            return 0

        monkeypatch.setattr(hr, 'requeue_refusable', requeue)
        monkeypatch.setattr(hr, 'requeue_outdated', outdated)
        monkeypatch.setattr(hr, 'reopen_choice_refusals', reopen)
        monkeypatch.setattr(hr, 'start_outdated_storyboards', storyboards)
        monkeypatch.setattr(hr, 'start_motion_read', motion)


class Front:
    """The fake front: hashes what its table says, counts the calls, and can move a clock."""

    def __init__(self, content: dict[str, bytes], clock: Clock | None = None) -> None:
        self.asked: list[str] = []
        self.content = content
        self.clock = clock
        self.calls = 0
        self.present: dict[str, bool] = {}

    async def fingerprint(self, keys: list[str]) -> list[Any]:
        self.calls += 1
        self.asked += keys
        if self.clock:
            self.clock.now += 60.0
        return [
            ContentRef(len(self.content[k]), '0' * 32, hashlib.sha256(self.content[k]).hexdigest())
            if k in self.content
            else PhotoPathError(k, 'not_found', '')
            for k in keys
        ]

    async def originals_present(self, _project_key: int, keys: list[str]) -> list[Any]:
        return [self.present.get(k, True) for k in keys]


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Store:
    def __init__(self, folders: dict[str, list[str]] | None = None) -> None:
        self.folders = folders or {}

    def list_folders(self, prefix: str) -> list[str]:
        return self.folders.get(prefix, [])


def _photo(n: int, content: bytes | None, key: str | None = None) -> repo.CheckPhoto:
    sha = None if content is None else hashlib.sha256(content).digest()
    return repo.CheckPhoto(n, key or f'source/photos/{n}.jpg', sha, None)


async def _run(
    front: Front,
    store: Store,
    *,
    minutes: int = 60,
    share: float = 1.0,
    clock: Any = None,
    unmounted: tuple[str, ...] = (),
) -> Any:
    return await hr.check_library(
        fake_job_context(Ctx()),
        fake_photo_path_client(front),
        store,
        PROJECT,
        project_key=7,
        minutes=minutes,
        share=share,
        clock=clock or Clock(),
        unmounted=unmounted,
    )


# --- the nightly job --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_flipped_byte_a_missing_file_and_a_sound_file_are_told_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder([_photo(1, b'one'), _photo(2, b'two'), _photo(3, b'three')])
    rec.install(monkeypatch)
    front = Front(
        {'source/photos/1.jpg': b'ONE', 'source/photos/2.jpg': b'two'}
    )  # 1 flipped, 3 gone

    result = await _run(front, Store())

    kinds = {f.photo_key: f.kind for f in rec.upserts}
    assert kinds == {1: 'checksum_mismatch', 3: 'missing_original'}
    changed = next(f for f in rec.upserts if f.kind == 'checksum_mismatch')
    assert changed.detail['expected'] == hashlib.sha256(b'one').hexdigest()[:12]
    assert rec.resolved_for == [(('missing_original', 'checksum_mismatch'), [2])]
    assert sorted(rec.checked) == [1, 2, 3]
    assert result.result['checked'] == 3
    assert (result.result['changed'], result.result['missing']) == (1, 1)
    assert result.result['stopped_at_limit'] is False


@pytest.mark.asyncio
async def test_the_findings_and_the_check_stamp_are_conditional_on_the_hash_the_batch_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refresh that commits between the read and the write must not be undone by a stale finding: the batch
    hands the conditional statements the hash each photo had when it was read, a photo with none included."""
    rec = Recorder([_photo(1, b'one'), _photo(2, None)])
    rec.install(monkeypatch)

    await _run(Front({'source/photos/1.jpg': b'ONE', 'source/photos/2.jpg': b'two'}), Store())

    assert rec.expected == [{1: hashlib.sha256(b'one').digest(), 2: None}]
    assert [f.photo_key for f in rec.upserts] == [1]


@pytest.mark.asyncio
async def test_a_file_that_now_holds_another_photos_bytes_names_that_photo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A conflict (plan section 7): nothing is merged or trashed, the finding says which photo has the picture."""
    rec = Recorder([_photo(1, b'one'), _photo(2, b'two')])
    other = hashlib.sha256(b'two').digest()
    rec.by_sha = {other: (2, 'b' * 32)}
    rec.names = {2: ('IMG_2.JPG', 'source/photos/2.jpg')}
    rec.install(monkeypatch)

    await _run(Front({'source/photos/1.jpg': b'two', 'source/photos/2.jpg': b'two'}), Store())

    (finding,) = rec.upserts
    assert (finding.kind, finding.photo_key) == ('checksum_mismatch', 1)
    assert finding.detail[health_words.DETAIL_SAME_AS] == 'IMG_2.JPG'
    sentence = health_words.sentence_of(finding.kind, finding.path, finding.detail)
    assert 'IMG_2.JPG' in sentence
    assert 'Nothing was merged or deleted' in sentence


@pytest.mark.asyncio
async def test_bytes_no_other_photo_holds_are_an_ordinary_changed_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder([_photo(1, b'one')])
    rec.by_sha = {
        hashlib.sha256(b'one').digest(): (1, 'a' * 32)
    }  # its own old bytes: not "elsewhere"
    rec.install(monkeypatch)

    await _run(Front({'source/photos/1.jpg': b'ONE'}), Store())

    (finding,) = rec.upserts
    assert health_words.DETAIL_SAME_AS not in finding.detail
    assert health_words.sentence_of(finding.kind, finding.path, finding.detail).endswith(
        'changed since it was added.'
    )


@pytest.mark.asyncio
async def test_the_photos_of_an_unmounted_folder_make_no_missing_finding_and_wait_unchecked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One finding is the folder's (the scan writes it); the nightly check leaves the folder's files alone
    and checks them once the folder is back."""
    nas = [_photo(n, b'x', f'source/archive/Trips/{n}.jpg') for n in range(1, 6)]
    rec = Recorder([*nas, _photo(9, b'y', 'source/photos/9.jpg')])
    rec.install(monkeypatch)
    front = Front({'source/photos/9.jpg': b'y'})

    away = await _run(front, Store(), unmounted=('source/archive/Trips/',))
    assert [f for f in rec.upserts if f.kind == 'missing_original'] == []
    assert rec.checked == [9]
    assert front.asked == ['source/photos/9.jpg']
    assert away.result['missing'] == 0

    back = Front({p.storage_key: b'x' for p in nas})
    await _run(back, Store())
    assert sorted(rec.checked) == [1, 2, 3, 4, 5, 9]
    assert [f for f in rec.upserts if f.kind == 'missing_original'] == []


@pytest.mark.asyncio
async def test_the_unmounted_prefixes_are_the_folders_of_the_open_root_unmounted_findings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    async def open_paths(_s: Any, _p: Any, kind: str) -> list[str]:
        assert kind == 'root_unmounted'
        return ['Archive']

    async def sources() -> list[Any]:
        return [
            SimpleNamespace(name='Archive', backend='folder', path='/mnt/archive/Trips'),
            SimpleNamespace(name='Local', backend='folder', path='/mnt/local'),
            SimpleNamespace(name='Archive', backend='s3', path=''),
        ]

    def key_of(path: str) -> str:
        return f'source/{path.removeprefix("/mnt/").replace("/x", "/x")}'

    monkeypatch.setattr(repo, 'open_paths', open_paths)
    monkeypatch.setattr(hr, 'list_sources', sources)
    monkeypatch.setattr(hr, 'file_key', key_of)
    assert await hr._unmounted_prefixes(fake_job_context(Ctx()), PROJECT) == [
        'source/archive/Trips/'
    ]


@pytest.mark.asyncio
async def test_a_file_the_front_cannot_read_is_not_called_missing_and_is_not_marked_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder([_photo(1, b'one')])
    rec.install(monkeypatch)

    class Unreadable(Front):
        async def fingerprint(self, keys: list[str]) -> list[Any]:
            self.calls += 1
            return [PhotoPathError(k, 'not_readable', 'denied') for k in keys]

    front = Unreadable({})
    result = await _run(front, Store())
    assert rec.upserts == []
    assert rec.checked == []
    assert result.result['unreadable'] == 1
    assert front.calls == 1, 'the same photo is not asked again in this run'


@pytest.mark.asyncio
async def test_a_photo_stored_without_a_hash_is_checked_for_its_file_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder([_photo(1, None)])
    rec.install(monkeypatch)
    await _run(Front({'source/photos/1.jpg': b'x'}), Store())
    assert rec.upserts == []
    assert rec.checked == [1]


@pytest.mark.asyncio
async def test_the_run_takes_only_its_share_of_the_photos(monkeypatch: pytest.MonkeyPatch) -> None:
    photos = [_photo(n, b'x') for n in range(1, 41)]
    rec = Recorder(photos)
    rec.install(monkeypatch)
    front = Front({p.storage_key: b'x' for p in photos})
    result = await _run(front, Store(), share=0.05)
    assert sorted(rec.checked) == [1, 2]
    assert result.result['checked'] == 2
    # the night also puts analysed videos the analysis would refuse back to waiting, opens the videos an older
    # analysis method made again, starts the storyboards analysed videos lack, and starts the read of the motion
    # photos
    assert rec.requeue_runs == 1
    assert rec.outdated_runs == [PROJECT]
    assert rec.reopen_runs == [PROJECT], (
        'the nightly check opens the refused videos whose cause is gone'
    )
    assert rec.storyboard_runs == [PROJECT]
    assert rec.motion_starts == [PROJECT]


@pytest.mark.asyncio
async def test_the_run_stops_at_its_time_limit_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    photos = [_photo(n, b'x') for n in range(1, 200)]
    rec = Recorder(photos)
    rec.install(monkeypatch)
    clock = Clock()
    front = Front({p.storage_key: b'x' for p in photos}, clock)  # each call takes a minute

    result = await _run(front, Store(), minutes=3, share=1.0, clock=clock)

    assert front.calls == 3
    assert len(rec.checked) == 3 * hr.HASH_BATCH
    assert result.result['stopped_at_limit'] is True
    assert result.result['checked'] == 96


@pytest.mark.asyncio
async def test_a_kept_original_the_store_lost_is_a_finding_and_one_it_has_closes_an_old_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    up = [
        repo.UploadedPhoto(1, 'store/projects/7/originals/aa/' + 'a' * 64, 'IMG_1.JPG'),
        repo.UploadedPhoto(2, 'store/projects/7/originals/bb/' + 'b' * 64, None),
    ]
    rec = Recorder([], up)
    rec.install(monkeypatch)
    front = Front({})
    front.present[up[0].storage_key] = False
    await _run(front, Store())
    assert [(f.kind, f.photo_key, f.detail['where']) for f in rec.upserts] == [
        ('missing_original', 1, 'store')
    ]
    assert rec.upserts[0].detail['name'] == 'IMG_1.JPG'
    assert rec.resolved_for[0] == (('missing_original',), [2])


@pytest.mark.asyncio
async def test_stored_thumbnails_with_no_photo_are_findings_and_a_rerun_resolves_what_is_fixed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder([])
    rec.install(monkeypatch)
    held = 'a' * 32
    lost = 'b' * 32

    async def only_held(_s: Any, _p: Any, ids: Any) -> dict[str, int]:
        return {i: 1 for i in ids if i == held}

    monkeypatch.setattr(hr, 'photo_keys_by_image_id', only_held)
    base = 'store/projects/7/derived'
    store = Store({f'{base}/thumbs': [held, lost, 'not-an-image-id'], f'{base}/crops': [lost]})
    await _run(Front({}), store)
    assert [(f.kind, f.path) for f in rec.upserts] == [
        ('orphan_derived', f'thumbs/{lost}'),
        ('orphan_derived', f'crops/{lost}'),
    ]
    assert ('orphan_derived', '') in rec.unseen


# --- the scan's findings step ------------------------------------------------------------------------------


def _root(
    folder: Path, unknown: list[str], missing: list[hr.MissingPhoto] | None = None
) -> hr.RootReading:
    prefix = 'source/photos/'
    return hr.RootReading(
        'photos', prefix, folder, str(uuid.uuid4()), {prefix + u for u in unknown}, missing or []
    )


@pytest.mark.asyncio
async def test_unknown_files_leave_out_what_a_photo_or_the_ingest_or_the_quarantine_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = Recorder([])
    rec.install(monkeypatch)
    names = ['planted.jpg', 'dup.jpg', 'failed.jpg', 'moved.jpg', '.op-quarantine/2026/gone.jpg']
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'x')
    stat = {n: tmp_path / n for n in names}
    rec.known = {f'{stat[n]}\x1f{stat[n].stat().st_mtime_ns}:1' for n in ('dup.jpg', 'failed.jpg')}
    rec.held = {'source/photos/moved.jpg'}  # repointed by the scan

    await hr.record_scan_findings(fake_job_context(Ctx()), PROJECT, [_root(tmp_path, names)], [])

    assert [(f.kind, f.path) for f in rec.upserts] == [
        ('unknown_file', 'source/photos/planted.jpg')
    ]
    assert ('unknown_file', 'source/photos/') in rec.unseen
    assert ('missing_original', 'source/photos/') in rec.unseen
    assert ('root_unmounted', ['photos']) in rec.paths


@pytest.mark.asyncio
async def test_a_file_still_being_copied_in_is_waiting_to_be_imported_not_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder scan leaves a file modified in the last ``SETTLE_S`` seconds for its next pass, so until then
    no ingest record holds it. The report uses the scan's own window and words it as waiting, never as stray."""
    rec = Recorder([])
    rec.install(monkeypatch)
    fresh, settled = tmp_path / 'copying.jpg', tmp_path / 'settled.jpg'
    for path in (fresh, settled):
        path.write_bytes(b'x')
    old = time.time() - SETTLE_S - 60
    os.utime(settled, (old, old))

    await hr.record_scan_findings(
        fake_job_context(Ctx()),
        PROJECT,
        [_root(tmp_path, ['copying.jpg', 'settled.jpg'])],
        [],
    )

    by_name = {f.detail['name']: f for f in rec.upserts}
    assert by_name['copying.jpg'].detail[health_words.DETAIL_WAITING] is True
    assert health_words.DETAIL_WAITING not in by_name['settled.jpg'].detail
    waiting = health_words.sentence_of('unknown_file', None, by_name['copying.jpg'].detail)
    assert 'waiting to be imported' in waiting
    assert 'not in your library' in health_words.sentence_of(
        'unknown_file', None, by_name['settled.jpg'].detail
    )


@pytest.mark.asyncio
async def test_a_photo_the_scan_found_gone_is_a_missing_finding_with_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = Recorder([])
    rec.install(monkeypatch)
    gone = hr.MissingPhoto(9, 'source/photos/Trips/IMG_9.JPG')
    await hr.record_scan_findings(
        fake_job_context(Ctx()), PROJECT, [_root(tmp_path, [], [gone])], []
    )
    (finding,) = rec.upserts
    assert (finding.kind, finding.photo_key, finding.path) == ('missing_original', 9, gone.key)
    assert finding.detail == {'name': 'IMG_9.JPG', 'where': 'folder'}


@pytest.mark.asyncio
async def test_an_unmounted_root_is_one_finding_and_leaves_the_other_findings_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder([])
    rec.install(monkeypatch)
    await hr.record_scan_findings(fake_job_context(Ctx()), PROJECT, [], ['nas'])
    assert [(f.kind, f.path, f.photo_key) for f in rec.upserts] == [('root_unmounted', 'nas', None)]
    assert rec.unseen == []


def test_a_name_and_a_report_are_served_from_the_stored_detail_not_from_a_frontend_list() -> None:
    sentence = health_words.sentence_of(
        'checksum_mismatch', 'source/p/IMG_1.JPG', {'name': 'IMG_1.JPG'}
    )
    assert sentence == 'The file IMG_1.JPG changed since it was added.'


# --- against PostgreSQL: pending the wave run ----------------------------------------------------------------


class DbCtx(Ctx):
    def __init__(self, world: PeopleWorld) -> None:
        super().__init__()
        self.world = world
        self.job_id = (
            uuid.uuid4()
        )  # each run is its own job: a finding is resolved by what a LATER job did not see
        world.sql(
            'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, %s, 'library_health', 'library', 'queued', interval '1 hour', 'test')",
            self.job_id, world.project,
        )  # fmt: skip

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        from src.db.session import async_session_factory, project_tx

        with self.world.bound():
            async with (
                async_session_factory()() as session,
                project_tx(session, self.world.project),
            ):
                yield session


@pytest.fixture
def w(pg: Any, bound_async_engine: Any) -> PeopleWorld:
    return new_people_world(pg)


def _findings(w: PeopleWorld) -> list[tuple[Any, ...]]:
    return w.sql(
        'SELECT kind, photo_key, path, dismissed_at IS NOT NULL, resolved_at IS NOT NULL '
        'FROM library_health_findings WHERE project_id = %s ORDER BY finding_key',
        w.project,
    )


def _db_run(w: PeopleWorld, front: Front, store: Store | None = None, share: float = 1.0) -> Any:
    import asyncio

    async def go() -> Any:
        return await hr.check_library(
            fake_job_context(DbCtx(w)),
            fake_photo_path_client(front),
            store or Store(),
            w.project,
            project_key=7,
            minutes=60,
            share=share,
        )

    return asyncio.run(go())


def _set(w: PeopleWorld, n: int, key: str, content: bytes) -> int:
    photo = w.photo(n)
    w.sql(
        'UPDATE photos SET storage_key = %s, content_sha256 = %s WHERE photo_key = %s',
        key, hashlib.sha256(content).digest(), photo,
    )  # fmt: skip
    return photo


@pytest.mark.db
def test_a_flipped_byte_and_a_missing_original_are_each_reported_once_and_a_rerun_adds_none(
    w: PeopleWorld,
) -> None:
    flipped = _set(w, 1, 'source/photos/a.jpg', b'aaa')
    gone = _set(w, 2, 'source/photos/b.jpg', b'bbb')
    sound = _set(w, 3, 'source/photos/c.jpg', b'ccc')
    front = Front({'source/photos/a.jpg': b'AAA', 'source/photos/c.jpg': b'ccc'})

    _db_run(w, front)
    first = _findings(w)
    assert sorted((k, p) for k, p, *_ in first) == sorted(
        [('checksum_mismatch', flipped), ('missing_original', gone)]
    )
    assert sound not in {p for _k, p, *_ in first}
    _db_run(w, front)
    assert _findings(w) == first, 'a second run adds nothing and changes nothing'


@pytest.mark.db
def test_a_repaired_file_is_resolved_and_a_dismissed_one_stays_dismissed_while_it_lasts(
    w: PeopleWorld,
) -> None:
    flipped = _set(w, 1, 'source/photos/a.jpg', b'aaa')
    gone = _set(w, 2, 'source/photos/b.jpg', b'bbb')
    front = Front({'source/photos/a.jpg': b'AAA'})
    _db_run(w, front)
    w.sql("UPDATE library_health_findings SET dismissed_at = now() WHERE kind = 'missing_original'")
    w.sql('UPDATE photos SET checked_at = NULL WHERE project_id = %s', w.project)

    front.content['source/photos/a.jpg'] = b'aaa'  # repaired
    _db_run(w, front)

    state = {p: (d, r) for _k, p, _path, d, r in _findings(w)}
    assert state[flipped] == (False, True), 'resolved: it leaves the open list'
    assert state[gone] == (True, False), 'still missing and still hidden'
    open_rows = w.sql(
        'SELECT photo_key FROM library_health_findings WHERE project_id = %s '
        'AND dismissed_at IS NULL AND resolved_at IS NULL',
        w.project,
    )
    assert open_rows == []


@pytest.mark.db
def test_a_finding_that_comes_back_after_it_was_resolved_is_open_again(w: PeopleWorld) -> None:
    key = _set(w, 1, 'source/photos/a.jpg', b'aaa')
    front = Front({'source/photos/a.jpg': b'AAA'})
    _db_run(w, front)
    front.content['source/photos/a.jpg'] = b'aaa'
    w.sql('UPDATE photos SET checked_at = NULL WHERE project_id = %s', w.project)
    _db_run(w, front)
    front.content['source/photos/a.jpg'] = b'AAA'
    w.sql('UPDATE photos SET checked_at = NULL WHERE project_id = %s', w.project)
    _db_run(w, front)
    assert [(k, p, d, r) for k, p, _x, d, r in _findings(w)] == [
        ('checksum_mismatch', key, False, False)
    ]


@pytest.mark.db
def test_the_report_serves_open_then_everything_by_keyset_with_the_served_words(
    w: PeopleWorld,
) -> None:
    import asyncio

    from src.db.session import async_session_factory

    for n in range(1, 6):
        _set(w, n, f'source/photos/{n}.jpg', b'x' * n)
    front = Front({f'source/photos/{n}.jpg': b'y' for n in range(1, 6)})
    _db_run(w, front)
    first_key = w.sql(
        'SELECT min(finding_key) FROM library_health_findings WHERE project_id = %s', w.project
    )[0][0]

    async def read(everything: bool, cursor: str | None, limit: int) -> Any:
        with w.bound():
            async with async_session_factory()() as session:
                return await hr.read_report(
                    session, w.project, everything=everything, cursor=cursor, limit=limit
                )

    page = asyncio.run(read(False, None, 2))
    assert (len(page.findings), page.total, page.next_cursor is not None) == (2, 5, True)
    assert page.findings[0].kind_label == health_words.kind_label('checksum_mismatch')
    rest = asyncio.run(read(False, page.next_cursor, 10))
    assert len(rest.findings) == 3
    assert rest.next_cursor is None
    seen = {f.finding_id for f in page.findings} | {f.finding_id for f in rest.findings}
    assert len(seen) == 5

    w.sql(
        'UPDATE library_health_findings SET dismissed_at = now() WHERE finding_key = %s', first_key
    )
    assert len(asyncio.run(read(False, None, 10)).findings) == 4
    everything = asyncio.run(read(True, None, 10))
    assert len(everything.findings) == 5
    assert {f.state for f in everything.findings} == {'open', 'dismissed'}


@pytest.mark.db
def test_the_scan_step_reports_each_kind_once_resolves_the_fixed_and_spares_an_unmounted_root(
    w: PeopleWorld, tmp_path: Path
) -> None:
    import asyncio

    source = w.sql(
        'INSERT INTO ingest_sources (project_id, name, kind, config, schedule) '
        "VALUES (%s, 'photos', 'folder', '{}', '{}') RETURNING id",
        w.project,
    )[0][0]
    for name in ('planted.jpg', 'dup.jpg'):
        (tmp_path / name).write_bytes(b'x')
    dup = tmp_path / 'dup.jpg'
    w.sql(
        "INSERT INTO ingest_source_files (source_id, file_key, status) VALUES (%s, %s, 'done')",
        source, f'{dup}\x1f{dup.stat().st_mtime_ns}:1',
    )  # fmt: skip
    gone = w.photo(1)
    w.sql("UPDATE photos SET storage_key = 'source/photos/lost.jpg' WHERE photo_key = %s", gone)

    def run(unknown: list[str], missing: list[hr.MissingPhoto], unmounted: list[str]) -> None:
        root = hr.RootReading(
            'photos', 'source/photos/', tmp_path, str(source),
            {'source/photos/' + u for u in unknown}, missing,
        )  # fmt: skip
        asyncio.run(
            hr.record_scan_findings(
                fake_job_context(DbCtx(w)), w.project, [] if unmounted else [root], unmounted
            )
        )

    lost = [hr.MissingPhoto(gone, 'source/photos/lost.jpg')]
    run(['planted.jpg', 'dup.jpg'], lost, [])
    run(['planted.jpg', 'dup.jpg'], lost, [])
    rows = sorted((k, p) for k, _ph, p, *_ in _findings(w))
    assert rows == [
        ('missing_original', 'source/photos/lost.jpg'),
        ('unknown_file', 'source/photos/planted.jpg'),
    ]

    run([], [], ['photos'])  # the folder is not connected: its findings are left alone
    assert sorted(k for k, *_ in _findings(w)) == [
        'missing_original',
        'root_unmounted',
        'unknown_file',
    ]
    assert all(not resolved for *_x, resolved in _findings(w))

    run([], [], [])  # connected again, planted file deleted, lost file back
    assert all(resolved for *_x, resolved in _findings(w))
