"""Videos in a share's zip (plan 15 section 4.12): the share zip packs videos under the share rule, sends them
by the download styles and the link's details choice, and never packs a video or a covered photo unburned.

Offline, like ``tests/sharing/test_share_zip.py``: the zip job runs on the fake front and the folder store of
``tests/library/_zip_world.py``; the link, the share rule and the job table are recorders; the copy state is handed to
the job as the sources it would have decided. The decisions themselves are ``tests/library/test_zip_redaction.py``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_zip as zip_repo
from src.db.repos.jobs import JobRow
from src.domain import export_words as words
from src.services.library import zip_redaction
from src.services.library.memories.eligibility import SharedEligibility
from src.services.sharing import share_zip
from src.services.sharing.guard import LinkPhotos, ShareScope
from tests._fake_args import fake_as, fake_job_context
from tests.library._zip_world import PROJECT_KEY, Ctx, build_world, manifest_of, read_zip, res


if TYPE_CHECKING:
    from pathlib import Path

PROJECT = uuid.UUID(int=1)
LINK_ID = uuid.UUID(int=42)
NOW = dt.datetime.now(dt.UTC)
VIDEO = b'the whole video'
COVERED = b'the covered video'
SESSION: Any = object()


class ShareJob:
    """The share zip job over three photos and one video (photo key 4)."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.world = build_world(
            tmp_path,
            monkeypatch,
            {1: 'Anna and Bob wedding.JPG', 2: 'IMG_1.heic', 3: 'IMG_3.jpg'},
        )
        key = f'store/projects/{PROJECT_KEY}/originals/ab/{4:064x}'
        self.world.store.reserve_path(key).write_bytes(VIDEO)
        self.world.files[4] = zip_repo.PhotoFile(
            4, uuid.uuid4(), key, 'Birthday party.mov', len(VIDEO), 'video'
        )
        self.choice = 'strip'
        self.sources: dict[int, Any] = {}
        self.asked: list[tuple[str, dict[str, Any]]] = []

        @asynccontextmanager
        async def bound(_ctx: Any):
            yield PROJECT

        async def policy(*, fresh: bool = False) -> tuple[str, int]:
            return 'store', 1

        async def job_photos(_ctx: Any, _project: Any, _link: Any) -> tuple[str, list[Any]]:
            order = [zip_repo.OrderedPhoto(k, self.world.files[k].size_bytes) for k in (2, 1, 3, 4)]
            return self.choice, order

        async def record(_session: Any, _project: Any) -> Any:
            return SimpleNamespace(lock_key=PROJECT_KEY)

        async def sources(
            _ctx: Any, _project: Any, _key: int, files: Any, sends: str, **kw: Any
        ) -> dict[int, Any]:
            self.asked.append((sends, kw))
            return {k: v for k, v in self.sources.items() if k in files}

        monkeypatch.setattr(share_zip, 'bound_job_project', bound)
        monkeypatch.setattr(share_zip, 'read_location_policy', policy)
        monkeypatch.setattr(share_zip, '_job_photos', job_photos)
        monkeypatch.setattr(share_zip, 'get_by_id', record)
        monkeypatch.setattr(zip_redaction, 'slice_sources', sources)

    def covered(self, key: int, data: bytes, extension: str) -> zip_redaction.Burned:
        stored = f'store/projects/{PROJECT_KEY}/derived/exports/outbound/{key}/{key}/file'
        self.world.store.reserve_path(stored).write_bytes(data)
        return zip_redaction.Burned(stored, extension)

    async def run(self) -> Any:
        ctx = Ctx({'link_id': str(LINK_ID), 'location': self.choice, 'n_photos': 4})
        return await share_zip.run_share_zip(fake_job_context(ctx))


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ShareJob:
    return ShareJob(tmp_path, monkeypatch)


@pytest.mark.asyncio
async def test_a_stripped_share_zip_packs_the_video_as_a_numbered_copy_not_as_the_file(
    job: ShareJob,
) -> None:
    job.sources = {4: job.covered(4, COVERED, '.mp4')}
    archive = read_zip(job.world, await job.run())
    names = sorted(archive.namelist())
    assert names == ['manifest.json', 'photo-1.heic', 'photo-2.jpg', 'photo-3.jpg', 'video-4.mp4']
    assert archive.read('video-4.mp4') == COVERED
    everything = b' '.join(archive.read(n) for n in names)
    assert VIDEO not in everything
    assert b'Birthday' not in everything  # no file name leaves with a share
    assert manifest_of(archive)['n_files'] == 4


@pytest.mark.asyncio
async def test_a_keep_zip_packs_a_video_whose_own_file_is_allowed_under_its_name(
    job: ShareJob,
) -> None:
    job.choice = 'keep'
    job.sources = {4: zip_redaction.OwnVideo()}
    archive = read_zip(job.world, await job.run())
    assert archive.read('Birthday party.mov') == VIDEO


@pytest.mark.asyncio
async def test_the_zip_asks_the_download_styles_and_the_original_only_for_a_keep_link(
    job: ShareJob,
) -> None:
    job.sources = {4: zip_redaction.OwnVideo()}
    await job.run()
    job.choice = 'keep'
    await job.run()
    assert job.asked == [
        ('share_file', {'original_video': False}),
        ('share_file', {'original_video': True}),
    ]


@pytest.mark.asyncio
async def test_a_video_not_ready_at_the_jobs_start_is_left_out_and_counted_in_the_manifest(
    job: ShareJob,
) -> None:
    job.sources = {4: zip_redaction.LeftOut(zip_redaction.VIDEO_PENDING)}
    done = await job.run()
    archive = read_zip(job.world, done)
    assert [n for n in archive.namelist() if n.startswith('video')] == []
    assert VIDEO not in b' '.join(archive.read(n) for n in archive.namelist())
    manifest = manifest_of(archive)
    assert manifest['video_redaction_pending'] == 1
    assert manifest['n_left_out'] == 1
    assert res(done)['video_redaction_pending'] == 1
    assert 4 not in res(done)['photo_keys']
    assert done.with_errors is True


@pytest.mark.asyncio
async def test_a_covered_photo_is_the_burned_jpeg_named_by_its_number(job: ShareJob) -> None:
    job.sources = {
        2: job.covered(2, b'burned', '.jpg'),
        4: zip_redaction.OwnVideo(),
    }
    archive = read_zip(job.world, await job.run())
    assert archive.read('photo-1.jpg') == b'burned'
    assert 'photo-1.heic' not in archive.namelist()
    assert b'second original bytes' not in b' '.join(archive.read(n) for n in archive.namelist())


# --- which items, at the start ------------------------------------------------------------------------


RULE = fake_as(
    SharedEligibility,
    SimpleNamespace(where_shared=('s.media_kind = photo',), where_media=('shown',), params={}),
)


@pytest.mark.asyncio
async def test_the_zip_walks_a_link_under_the_rule_that_serves_videos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []

    async def link_page(_s: Any, _p: Any, _link: Any, where: Any, *_rest: Any) -> list[Any]:
        seen.append(where)
        return [(7, 1), (8, 2)]

    monkeypatch.setattr(share_zip.share_reads, 'link_page', link_page)
    keys, capped = await share_zip._walk_link(SESSION, PROJECT, 9, RULE)
    assert (keys, capped) == ([7, 8], False)
    assert seen == [('shown',)]  # not the photo-only rule


async def _stored_in_full(*_a: Any) -> str:
    return 'store'


@pytest.mark.asyncio
async def test_the_withdrawal_check_reads_the_same_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    async def still(_s: Any, _p: Any, keys: Any, where: Any, _params: Any) -> int:
        seen.append(where)
        return len(set(keys))

    monkeypatch.setattr(share_zip.repo, 'still_shared', still)
    monkeypatch.setattr(share_zip.settings_repo, 'location_policy_in', _stored_in_full)
    row = fake_as(
        JobRow,
        SimpleNamespace(params={'location': 'drop'}, result={'photo_keys': [1, 2, 4]}),
    )
    scope = fake_as(ShareScope, SimpleNamespace(project_id=PROJECT, rule=RULE))
    await share_zip._refuse_if_stale(SESSION, scope, row)
    assert seen == [('shown',)]


class _Started:
    def __init__(self) -> None:
        self.refused: list[Any] = []
        self.jobs: list[str] = []


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> _Started:
    state = _Started()

    @asynccontextmanager
    async def tx(*_a: Any, **_k: Any):
        yield SESSION

    async def zips_made(*_a: Any) -> int:
        return 0

    async def chosen(*_a: Any) -> share_zip.LinkPhotoKeys:
        return share_zip.LinkPhotoKeys([5, 6, 7], 30, capped=False)

    async def refuse(project: Any, keys: Any, sends: str, *, original_video: bool) -> None:
        state.refused.append((project, list(keys), sends, original_video))
        raise RequestRejectedError(
            409,
            {'error': 'zip_redaction_pending'},
            headers={'Retry-After': str(words.ZIP_REDACTION_RETRY_AFTER_S)},
        )

    async def start_job(_s: Any, kind: str, *_a: Any, **_k: Any) -> Any:
        state.jobs.append(kind)
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=77)))

    monkeypatch.setattr(share_zip.views, 'share_read', tx)
    monkeypatch.setattr(share_zip.repo, 'zips_made', zips_made)
    monkeypatch.setattr(share_zip, 'link_photos', chosen)
    monkeypatch.setattr(share_zip.zip_redaction, 'refuse_while_pending', refuse)
    monkeypatch.setattr(share_zip, 'start_job', start_job)
    monkeypatch.setattr(share_zip, 'async_session_factory', lambda: lambda: tx())
    return state


@pytest.mark.asyncio
async def test_a_zip_with_a_video_still_being_prepared_starts_no_job_and_answers_409(
    started: _Started,
) -> None:
    scope = fake_as(
        ShareScope,
        SimpleNamespace(
            allow_download=True, details='keep', project_id=PROJECT, rule=RULE, source=LinkPhotos(9)
        ),
    )
    with pytest.raises(RequestRejectedError) as refused:
        await share_zip.start(scope, LINK_ID)
    assert refused.value.status_code == 409
    assert refused.value.headers == {'Retry-After': str(words.ZIP_REDACTION_RETRY_AFTER_S)}
    assert started.refused == [(PROJECT, [5, 6, 7], 'share_file', True)]
    assert started.jobs == []


@pytest.mark.asyncio
async def test_a_finished_zip_says_how_many_videos_it_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def share_read(_scope: Any):
        yield SimpleNamespace(run_sync=_run_sync)

    row = SimpleNamespace(
        id=uuid.UUID(int=77),
        kind='share_zip',
        scope=str(LINK_ID),
        status='completed_with_errors',
        params={'n_photos': 3, 'location': 'drop'},
        progress={},
        result={
            'key': f'store/projects/{PROJECT_KEY}/derived/exports/library_zip/77.zip',
            'size_bytes': 10,
            'photo_keys': [1],
            'video_redaction_pending': 2,
        },
        finished_at=NOW - dt.timedelta(hours=1),
    )

    async def _run_sync(_fn: Any) -> Any:
        return row

    async def still(*_a: Any) -> int:
        return 1

    monkeypatch.setattr(share_zip.views, 'share_read', share_read)
    monkeypatch.setattr(share_zip.repo, 'still_shared', still)
    monkeypatch.setattr(share_zip.settings_repo, 'location_policy_in', _stored_in_full)
    monkeypatch.setattr(share_zip, '_file_present', lambda _key: True)
    scope = fake_as(ShareScope, SimpleNamespace(project_id=PROJECT, rule=RULE, allow_download=True))
    status = await share_zip.read_zip(scope, LINK_ID, str(row.id))
    assert status.sentence.startswith('2 videos were still being prepared')
    assert status.sentence.endswith('The file is kept for 24 hours.')
