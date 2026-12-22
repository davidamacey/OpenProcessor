"""The zip of a link's photos (chapter 15, lane L-SL, step 4).

Offline: the zip job runs on the fake front and the folder store of ``tests/library/_zip_world.py`` (the owner's
one zip writer, called with its share settings); the link, the share rule, the job table and the transaction are
recorders. What is proved here is what makes the zip a visitor's: which photos, which choice, no sidecar and no
original file name, the limits, the one-link rule of the file routes and the withdrawal of a zip whose photo is no
longer shared. The statements run for real in ``test_link_flow.py`` (``-m db``).
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from sqlalchemy.orm import Session

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_zip as zip_repo
from src.domain import export_words as words
from src.services.library import zip_export
from src.services.sharing import share_zip
from src.services.sharing.guard import LinkAlbum, LinkPhotos
from tests._fake_args import fake_as, fake_job_context
from tests.library._zip_world import (
    PROJECT_KEY,
    SOURCE_BYTES,
    Ctx,
    build_world,
    manifest_of,
    read_zip,
    res,
)


if TYPE_CHECKING:
    from pathlib import Path

NOW = dt.datetime.now(dt.UTC)
PROJECT = uuid.UUID(int=1)
LINK_ID = uuid.UUID(int=42)
RULE = SimpleNamespace(where_shared=(), where_media=(), params={})
SESSION: Any = object()


@asynccontextmanager
async def _tx(*_a: Any, **_k: Any):
    yield SESSION


# --- the job ------------------------------------------------------------------------------------------


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    w = build_world(
        tmp_path,
        monkeypatch,
        {1: 'C:\\Users\\Bob Smith\\Anna and Bob wedding.JPG', 2: 'IMG_1.heic', 3: '../x/IMG_3.jpg'},
    )
    w.choice = 'strip'
    w.order = [zip_repo.OrderedPhoto(k, w.files[k].size_bytes) for k in (2, 1, 3)]

    @asynccontextmanager
    async def bound(_ctx: Any):
        yield PROJECT

    async def policy(*, fresh: bool = False) -> tuple[str, int]:
        return 'store', 1

    async def job_photos(_ctx: Any, _project: Any, _link: Any) -> tuple[str, list[Any]]:
        return w.choice, w.order

    async def record(_session: Any, _project: Any) -> Any:
        return SimpleNamespace(lock_key=PROJECT_KEY)

    monkeypatch.setattr(share_zip, 'bound_job_project', bound)
    monkeypatch.setattr(share_zip, 'read_location_policy', policy)
    monkeypatch.setattr(share_zip, '_job_photos', job_photos)
    monkeypatch.setattr(share_zip, 'get_by_id', record)
    return w


def _ctx(choice: str) -> Ctx:
    return Ctx({'link_id': str(LINK_ID), 'location': choice, 'n_photos': 3})


@pytest.mark.asyncio
async def test_a_strip_zip_holds_numbered_pictures_no_sidecar_no_file_name_and_counts_only(
    world: SimpleNamespace,
) -> None:
    world.choice = 'strip'
    done = await share_zip.run_share_zip(fake_job_context(_ctx('strip')))
    archive = read_zip(world, done)
    names = sorted(archive.namelist())
    assert names == ['manifest.json', 'photo-1.heic', 'photo-2.jpg', 'photo-3.jpg']
    assert not [n for n in names if n.endswith('.xmp')]
    manifest = manifest_of(archive)
    assert set(manifest) == {'made_at', 'location', 'n_files', 'n_left_out'}
    everything = b' '.join(archive.read(n) for n in names)
    for marker in (b'wedding', b'Bob Smith', b'IMG_1', b'IMG_3'):
        assert marker not in everything
    assert world.front.sidecars_written == 0
    assert all(item.allow_list for item in world.front.asked)
    assert {item.location for item in world.front.asked} == {'strip'}
    for original in SOURCE_BYTES.values():
        assert original not in everything


@pytest.mark.asyncio
async def test_a_keep_zip_holds_the_originals_under_their_names_and_still_no_sidecar(
    world: SimpleNamespace,
) -> None:
    world.choice = 'keep'
    done = await share_zip.run_share_zip(fake_job_context(_ctx('keep')))
    archive = read_zip(world, done)
    assert sorted(archive.namelist()) == sorted(
        ['manifest.json', 'IMG_1.heic', 'IMG_3.jpg', 'Anna and Bob wedding.JPG']
    )
    assert world.front.asked == []
    assert world.front.sidecars_written == 0
    assert set(manifest_of(archive)) == {'made_at', 'location', 'n_files', 'n_left_out'}


@pytest.mark.asyncio
async def test_the_result_keeps_the_photos_asked_for_beside_the_zips_key(
    world: SimpleNamespace,
) -> None:
    done = await share_zip.run_share_zip(fake_job_context(_ctx('strip')))
    result = res(done)
    assert result['photo_keys'] == [2, 1, 3]
    assert result['key'].startswith(f'store/projects/{PROJECT_KEY}/')
    assert result['n_photos'] == 3


@pytest.mark.asyncio
async def test_the_result_names_the_photos_the_zip_holds_not_those_asked_for(
    world: SimpleNamespace,
) -> None:
    world.front.fail = {world.files[1].storage_key}
    result = res(await share_zip.run_share_zip(fake_job_context(_ctx('strip'))))
    assert result['photo_keys'] == [2, 3]
    assert result['n_photos'] == 2


@pytest.mark.asyncio
async def test_a_zip_copy_of_a_photo_that_could_not_be_made_is_never_the_original(
    world: SimpleNamespace,
) -> None:
    world.front.fail = {world.files[1].storage_key}
    done = await share_zip.run_share_zip(fake_job_context(_ctx('strip')))
    archive = read_zip(world, done)
    assert len([n for n in archive.namelist() if n != 'manifest.json']) == 2
    assert SOURCE_BYTES[1] not in b' '.join(archive.read(n) for n in archive.namelist())
    assert done.with_errors is True


@pytest.mark.asyncio
async def test_a_choice_the_policy_no_longer_allows_writes_nothing(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def drop(*, fresh: bool = False) -> tuple[str, int]:
        return 'drop', 1

    monkeypatch.setattr(share_zip, 'read_location_policy', drop)
    world.choice = 'keep'
    with pytest.raises(share_zip.ShareZipRefusedError):
        await share_zip.run_share_zip(fake_job_context(_ctx('keep')))
    assert world.front.asked == []


# --- which photos, at the job's start ----------------------------------------------------------------


class _Links:
    def __init__(self) -> None:
        self.link: Any = SimpleNamespace(
            link_key=9,
            revoked_at=None,
            expires_at=NOW + dt.timedelta(days=1),
            details='strip',
            target='photos',
            share_key=None,
        )
        self.chosen = share_zip.LinkPhotoKeys([5, 6], 20, capped=False)
        self.seen: list[Any] = []


@pytest.fixture
def links(monkeypatch: pytest.MonkeyPatch) -> _Links:
    k = _Links()

    async def rule(_s: Any, _p: Any) -> Any:
        return RULE

    async def by_id(_s: Any, _p: Any, link_id: uuid.UUID) -> Any:
        return k.link

    async def chosen(_s: Any, _p: Any, source: Any, rule_: Any) -> share_zip.LinkPhotoKeys:
        k.seen.append((source, rule_))
        return k.chosen

    async def order(_s: Any, _p: Any, keys: Any) -> list[Any]:
        return [zip_repo.OrderedPhoto(key, 10) for key in reversed(keys)]

    @asynccontextmanager
    async def factory_session():
        yield SESSION

    monkeypatch.setattr(share_zip, 'shared_eligibility', rule)
    monkeypatch.setattr(share_zip.repo, 'link_by_id', by_id)
    monkeypatch.setattr(share_zip, 'link_photos', chosen)
    monkeypatch.setattr(share_zip.zip_repo, 'capture_order', order)
    monkeypatch.setattr(share_zip, 'async_session_factory', lambda: lambda: factory_session())
    return k


class _JobCtx:
    params = {'link_id': str(LINK_ID), 'location': 'strip'}

    @asynccontextmanager
    async def session(self):
        yield SESSION


@pytest.mark.asyncio
async def test_the_photos_are_the_links_under_the_share_rule_at_the_jobs_start(
    links: _Links,
) -> None:
    choice, order = await share_zip._job_photos(fake_job_context(_JobCtx()), PROJECT, LINK_ID)
    assert choice == 'strip'
    assert [o.photo_key for o in order] == [5, 6]  # the link's order, not the capture order
    ((source, rule_),) = links.seen
    assert source == LinkPhotos(9)
    assert rule_ is RULE


@pytest.mark.asyncio
async def test_an_album_link_reads_the_album_of_its_share(links: _Links) -> None:
    links.link.target, links.link.share_key = 'album', 3
    await share_zip._job_photos(fake_job_context(_JobCtx()), PROJECT, LINK_ID)
    assert links.seen[0][0] == LinkAlbum(9, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'change',
    [
        {'revoked_at': NOW},
        {'expires_at': NOW - dt.timedelta(seconds=1)},
        {'details': 'keep'},
    ],
)
async def test_a_link_that_ended_or_changed_its_choice_writes_no_zip(
    links: _Links, change: dict[str, Any]
) -> None:
    for name, value in change.items():
        setattr(links.link, name, value)
    with pytest.raises(share_zip.ShareZipRefusedError):
        await share_zip._job_photos(fake_job_context(_JobCtx()), PROJECT, LINK_ID)


@pytest.mark.asyncio
async def test_photos_over_the_limits_at_the_start_write_no_zip(links: _Links) -> None:
    links.chosen = share_zip.LinkPhotoKeys([1], words.ZIP_MAX_BYTES + 1, capped=False)
    with pytest.raises(share_zip.ShareZipRefusedError):
        await share_zip._job_photos(fake_job_context(_JobCtx()), PROJECT, LINK_ID)


def test_the_limits_are_the_owners_zip_limits() -> None:
    over_photos = share_zip.LinkPhotoKeys(list(range(words.ZIP_MAX_PHOTOS + 1)), 0, capped=False)
    assert over_photos.too_big
    assert share_zip.LinkPhotoKeys([], 0, capped=True).too_big
    assert share_zip.LinkPhotoKeys([1], words.ZIP_MAX_BYTES + 1, capped=False).too_big
    assert not share_zip.LinkPhotoKeys([1], words.ZIP_MAX_BYTES, capped=False).too_big


# --- starting one ---------------------------------------------------------------------------------------


def _scope(**changes: Any) -> Any:
    values: dict[str, Any] = {
        'allow_download': True,
        'details': 'strip',
        'project_id': PROJECT,
        'rule': RULE,
        'source': LinkPhotos(9),
    }
    values.update(changes)
    return SimpleNamespace(**values)


class _Start:
    def __init__(self) -> None:
        self.made = 0
        self.chosen = share_zip.LinkPhotoKeys([5, 6], 20, capped=False)
        self.started: dict[str, Any] = {}


@pytest.fixture
def start(monkeypatch: pytest.MonkeyPatch) -> _Start:
    s = _Start()

    async def zips_made(_s: Any, _p: Any, _link: Any, since: dt.datetime) -> int:
        assert NOW - dt.timedelta(hours=25) < since < NOW
        return s.made

    async def chosen(*_a: Any) -> share_zip.LinkPhotoKeys:
        return s.chosen

    async def start_job(_s: Any, kind: str, project: Any, **kw: Any) -> Any:
        s.started = {'kind': kind, 'project': project, **kw}
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=77)))

    monkeypatch.setattr(share_zip.views, 'share_read', _tx)
    monkeypatch.setattr(share_zip.repo, 'zips_made', zips_made)

    async def nothing_pending(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(share_zip, 'link_photos', chosen)
    monkeypatch.setattr(share_zip.zip_redaction, 'refuse_while_pending', nothing_pending)
    monkeypatch.setattr(share_zip, 'start_job', start_job)
    monkeypatch.setattr(share_zip, 'async_session_factory', lambda: lambda: _tx())
    return s


@pytest.mark.asyncio
async def test_a_zip_is_started_for_the_link_with_wire_ids_and_counts_only(start: _Start) -> None:
    ref = await share_zip.start(_scope(), LINK_ID)
    assert ref.id == str(uuid.UUID(int=77))
    assert start.started['kind'] == 'share_zip'
    assert start.started['params'] == {
        'link_id': str(LINK_ID),
        'location': 'strip',
        'n_photos': 2,
    }
    assert start.started['requested_by'] == 'link'


@pytest.mark.asyncio
async def test_the_sixth_zip_of_a_day_is_refused_with_429(start: _Start) -> None:
    start.made = 5
    with pytest.raises(RequestRejectedError) as refused:
        await share_zip.start(_scope(), LINK_ID)
    assert refused.value.status_code == 429
    assert refused.value.detail['error'] == 'share_zip_limit'
    assert start.started == {}
    start.made = 4
    await share_zip.start(_scope(), LINK_ID)


@pytest.mark.asyncio
async def test_too_many_or_too_large_photos_are_refused_with_422(start: _Start) -> None:
    start.chosen = share_zip.LinkPhotoKeys([1], words.ZIP_MAX_BYTES + 1, capped=False)
    with pytest.raises(RequestRejectedError) as refused:
        await share_zip.start(_scope(), LINK_ID)
    assert refused.value.status_code == 422
    assert refused.value.detail['error'] == 'share_zip_too_big'
    assert start.started == {}


@pytest.mark.asyncio
async def test_a_link_that_allows_no_download_makes_no_zip(start: _Start) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await share_zip.start(_scope(allow_download=False), LINK_ID)
    assert refused.value.status_code == 404
    assert start.started == {}


def test_the_job_kind_is_one_at_a_time_per_link() -> None:
    from src.config.job_kinds import KINDS

    kind = KINDS['share_zip']
    assert (kind.exclusive_group, kind.exclusive_scope) == ('share_zip', 'link_id')
    assert (kind.soft_limit_s, kind.hard_limit_s, kind.max_queue_wait_s) == (1800, 2100, 7200)
    assert kind.queue == 'library'
    assert kind.writes_store is True


# --- reading one ----------------------------------------------------------------------------------------


def _job(**changes: Any) -> Any:
    values: dict[str, Any] = {
        'id': uuid.UUID(int=77),
        'kind': 'share_zip',
        'scope': str(LINK_ID),
        'status': 'completed',
        'params': {'n_photos': 3, 'location': 'strip'},
        'progress': {},
        'result': {
            'key': f'store/projects/{PROJECT_KEY}/derived/exports/library_zip/77.zip',
            'size_bytes': 1234,
            'photo_keys': [1, 2, 3],
        },
        'finished_at': NOW - dt.timedelta(hours=1),
    }
    values.update(changes)
    return SimpleNamespace(**values)


class _Reads:
    def __init__(self) -> None:
        self.job: Any = _job()
        self.still = 3
        self.present = True
        self.asked: list[Any] = []
        self.policy = 'store'


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> _Reads:
    r = _Reads()

    class Session:
        async def run_sync(self, fn: Any) -> Any:
            return r.job

    @asynccontextmanager
    async def share_read(_scope: Any):
        yield Session()

    async def still_shared(_s: Any, project: Any, keys: Any, where: Any, params: Any) -> int:
        r.asked.append(sorted(keys))
        return r.still

    async def policy(_s: Any, _project: Any) -> str:
        return r.policy

    monkeypatch.setattr(share_zip.views, 'share_read', share_read)
    monkeypatch.setattr(share_zip.settings_repo, 'location_policy_in', policy)
    monkeypatch.setattr(share_zip.repo, 'still_shared', still_shared)
    monkeypatch.setattr(share_zip.jobs_repo, 'get', lambda _sync, _id, _project: r.job)
    monkeypatch.setattr(share_zip, '_file_present', lambda _key: r.present)
    return r


@pytest.mark.asyncio
async def test_a_zip_of_this_link_is_served_as_a_stored_file(reads: _Reads) -> None:
    stored = await share_zip.zip_file(_scope(), LINK_ID, str(reads.job.id))
    assert stored.key.endswith('/77.zip')
    assert stored.headers['cache-control'] == 'no-store'
    assert reads.asked == [[1, 2, 3]]
    status = await share_zip.read_zip(_scope(), LINK_ID, str(reads.job.id))
    assert status.state == 'completed'
    assert status.file_url == f'/curation/s/{LINK_ID}/zip/{reads.job.id}/file'
    assert status.size_bytes == 1234


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'job',
    [
        {'scope': str(uuid.UUID(int=43))},  # another link's zip
        {'kind': 'library_zip', 'scope': ''},  # the owner's own zip
    ],
)
async def test_an_export_of_another_link_or_the_owners_own_zips_is_404(
    reads: _Reads, job: dict[str, Any]
) -> None:
    reads.job = _job(**job)
    for call in (share_zip.read_zip, share_zip.zip_file):
        with pytest.raises(RequestRejectedError) as refused:
            await call(_scope(), LINK_ID, str(reads.job.id))
        assert refused.value.status_code == 404
        assert refused.value.detail['error'] == 'share_not_found'
    with pytest.raises(RequestRejectedError) as malformed:
        await share_zip.zip_file(_scope(), LINK_ID, 'not-an-id')
    assert malformed.value.status_code == 404


@pytest.mark.asyncio
async def test_a_zip_whose_photo_is_no_longer_shared_is_withdrawn_with_410(reads: _Reads) -> None:
    reads.still = (
        2  # one of the three was hidden, archived, trashed, erased or covered by a rule since
    )
    for call in (share_zip.read_zip, share_zip.zip_file):
        with pytest.raises(RequestRejectedError) as stale:
            await call(_scope(), LINK_ID, str(reads.job.id))
        assert stale.value.status_code == 410
        assert stale.value.detail['error'] == 'share_zip_stale'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('choice', 'policy'), [('keep', 'store_coarse'), ('keep', 'drop'), ('coarse', 'drop')]
)
@pytest.mark.parametrize('status', ['completed', 'running'])
async def test_a_zip_built_with_more_location_than_the_policy_now_allows_is_withdrawn_with_410(
    reads: _Reads, choice: str, policy: str, status: str
) -> None:
    """Built before the policy was tightened, or still being built across the change: it may hold exact
    positions."""
    reads.policy = policy
    params = {'n_photos': 3, 'location': choice}
    if status == 'running':
        reads.job = _job(params=params, status='running', result=None, finished_at=None)
    else:
        reads.job = _job(params=params)
    for call in (share_zip.read_zip, share_zip.zip_file):
        with pytest.raises(RequestRejectedError) as gone:
            await call(_scope(), LINK_ID, str(reads.job.id))
        assert gone.value.status_code == 410
        assert gone.value.detail['error'] == 'share_zip_stale'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('choice', 'policy'),
    [('keep', 'store'), ('coarse', 'store_coarse'), ('drop', 'drop'), ('strip', 'drop')],
)
async def test_a_zip_within_the_policy_is_still_served(
    reads: _Reads, choice: str, policy: str
) -> None:
    reads.policy = policy
    reads.job = _job(params={'n_photos': 3, 'location': choice})
    assert (await share_zip.zip_file(_scope(), LINK_ID, str(reads.job.id))).key.endswith('/77.zip')


@pytest.mark.asyncio
async def test_the_file_lasts_24_hours(reads: _Reads) -> None:
    # the service reads the clock as the call runs, so the ages are taken from the clock now, not from the
    # module's import time (a long run of the suite put the test minutes past it)
    now = dt.datetime.now(dt.UTC)
    reads.job = _job(finished_at=now - dt.timedelta(hours=24, minutes=1))
    with pytest.raises(RequestRejectedError) as gone:
        await share_zip.zip_file(_scope(), LINK_ID, str(reads.job.id))
    assert gone.value.status_code == 410
    assert gone.value.detail['error'] == 'zip_expired'
    status = await share_zip.read_zip(_scope(), LINK_ID, str(reads.job.id))
    assert (status.state, status.file_url) == ('expired', None)
    reads.job = _job(finished_at=now - dt.timedelta(hours=23, minutes=59))
    await share_zip.zip_file(_scope(), LINK_ID, str(reads.job.id))


@pytest.mark.asyncio
async def test_a_zip_not_written_yet_is_a_404_and_a_removed_file_is_gone(reads: _Reads) -> None:
    reads.job = _job(status='running', result=None, finished_at=None, progress={'done': 1})
    with pytest.raises(RequestRejectedError) as waiting:
        await share_zip.zip_file(_scope(), LINK_ID, str(reads.job.id))
    assert waiting.value.status_code == 404
    running = await share_zip.read_zip(_scope(), LINK_ID, str(reads.job.id))
    assert (running.state, running.progress_photos, running.file_url) == ('running', 1, None)
    reads.job = _job()
    reads.present = False
    with pytest.raises(RequestRejectedError) as gone:
        await share_zip.zip_file(_scope(), LINK_ID, str(reads.job.id))
    assert gone.value.status_code == 410


def test_the_zip_is_written_where_the_owners_zip_is_so_one_expiry_tick_reaches_both() -> None:
    assert zip_export.zip_key(PROJECT_KEY, 'x').endswith('library_zip/x.zip')


# --- files: erasure, the sweep and the restore ------------------------------------------------------------


class _Front:
    def __init__(self) -> None:
        self.forgotten: list[Any] = []
        self.asked: list[Any] = []

    async def forget_derived(self, project_key: int, *, paths: list[str]) -> int:
        self.forgotten.append((project_key, list(paths)))
        return len(paths)


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> _Front:
    f = _Front()
    jobs = [uuid.UUID(int=1), uuid.UUID(int=2)]

    async def share_zip_files(_s: Any, project: Any, *, before: Any) -> list[uuid.UUID]:
        f.asked.append(before)
        return jobs

    monkeypatch.setattr(share_zip.repo, 'share_zip_files', share_zip_files)
    monkeypatch.setattr(share_zip, 'async_session_factory', lambda: lambda: _tx())
    monkeypatch.setattr(share_zip, 'project_tx', _tx)
    monkeypatch.setattr(share_zip, 'get_photo_path_client', lambda: f)
    return f


@pytest.mark.asyncio
async def test_the_files_of_a_librarys_share_zips_are_removed_through_the_front(
    front: _Front,
) -> None:
    removed = await share_zip.delete_files(PROJECT, PROJECT_KEY)
    assert removed == 4
    ((key, paths),) = front.forgotten
    assert key == PROJECT_KEY
    assert paths == [
        f'exports/library_zip/{uuid.UUID(int=1)}.zip',
        f'exports/library_zip/{uuid.UUID(int=1)}.zip.part',
        f'exports/library_zip/{uuid.UUID(int=2)}.zip',
        f'exports/library_zip/{uuid.UUID(int=2)}.zip.part',
    ]
    assert front.asked == [None]


@pytest.mark.asyncio
async def test_the_sweep_takes_the_zips_older_than_24_hours_and_a_library_with_none_asks_nothing(
    front: _Front, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = NOW - dt.timedelta(hours=24)
    await share_zip.delete_files(PROJECT, PROJECT_KEY, before=before)
    assert front.asked == [before]

    async def none(_s: Any, _p: Any, *, before: Any) -> list[uuid.UUID]:
        return []

    monkeypatch.setattr(share_zip.repo, 'share_zip_files', none)
    front.forgotten.clear()
    assert await share_zip.delete_files(PROJECT, PROJECT_KEY) == 0
    assert front.forgotten == []


def test_an_erasure_deletes_the_librarys_share_zips_after_its_photos() -> None:
    import inspect

    from src.services.erasure import runner

    source = inspect.getsource(runner.erase_photos)
    assert source.index('await sweep_renders(') < source.index(
        'await share_zip.delete_files(project.id, project.lock_key)'
    )


def test_a_restore_deletes_every_visitor_session() -> None:
    from src.services.backup import post_restore
    from tests.backup.test_post_restore import KEPT as KEPT_FACTS, RUN_ID, RecordingSession

    session = RecordingSession()
    post_restore.settle(fake_as(Session, session), RUN_ID, KEPT_FACTS)
    deleted = [
        sql for sql, _p in session.statements if sql.startswith('DELETE FROM share_link_sessions')
    ]
    assert len(deleted) == 1
