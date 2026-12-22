"""Writers under a tightened ``location_policy``: what a scan, an upload and a print layout store follows the
policy read in their own transaction, the purge reaches a video's own capture, rounding a position opens no
place work, and the place jobs read the policy only after the photo is locked."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.db.repos import graph_entities, library_videos, photo_state, settings as settings_repo
from src.services.curation.bulk_ingest.folder_scan import MediaEntry
from src.services.library import places
from src.services.library.metadata import scan
from src.services.library.prints import edits
from src.services.library.video import objects_job, uploads
from tests._fake_args import fake_job_context, fake_session, present


PROJECT = uuid.UUID(int=7)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


@contextlib.asynccontextmanager
async def _tx(*_a: Any, **_k: Any) -> Any:
    yield


def _policy(monkeypatch: pytest.MonkeyPatch, policy: str, order: list[str] | None = None) -> None:
    async def read(*_a: Any) -> str:
        if order is not None:
            order.append('policy')
        return policy

    monkeypatch.setattr(settings_repo, 'location_policy_in', read)


# --- rounding a position is no move ----------------------------------------------------------------


@pytest.mark.parametrize(('policy', 'rounding_counts'), [('store', True), ('store_coarse', False)])
def test_a_position_that_was_only_rounded_opens_no_place_work(
    monkeypatch: pytest.MonkeyPatch, policy: str, rounding_counts: bool
) -> None:
    """The place job would name the region and country again from the rounded point, which can lie on the
    other side of a border: a rule that hides the region the photo was in would let it back."""
    asked: list[str] = []

    async def nothing(*_a: Any, **_k: Any) -> dict[Any, Any]:
        return {}

    async def inputs(*_a: Any) -> tuple[dict[Any, Any], dict[Any, Any], dict[Any, Any]]:
        return {}, {}, {}

    async def claims(_s: Any, keys: list[int]) -> dict[int, list[Any]]:
        return {k: [] for k in keys}

    async def upsert(*_a: Any, returning: dict[str, str], **_k: Any) -> list[Any]:
        asked.append(returning['moved'])
        return []

    for name in ('lock_photos', 'clocks_of_library', '_insert_timeline', 'store_photo_exclusions'):
        monkeypatch.setattr(photo_state, name, nothing)
    monkeypatch.setattr(photo_state, 'recount_persons_of_photos', nothing)
    monkeypatch.setattr(photo_state, '_inputs', inputs)
    monkeypatch.setattr(photo_state, 'load_photo_claims', claims)
    monkeypatch.setattr(photo_state, 'upsert_returning', upsert)
    _policy(monkeypatch, policy)

    run(photo_state.store_photo_states(fake_session(), PROJECT, [5]))

    assert ('abs(new.lat - old.lat)' not in asked[0]) == rounding_counts


# --- a video's own capture -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('policy', 'wrote'), [('store', None), ('store_coarse', 'round('), ('drop', "'null'::jsonb")]
)
def test_the_purge_limits_the_position_in_a_video_s_capture(policy: str, wrote: str | None) -> None:
    executed: list[tuple[str, Any]] = []

    async def execute(statement: Any, params: Any = None) -> None:
        executed.append((str(statement), params))

    run(
        library_videos.limit_captures(
            fake_session(SimpleNamespace(execute=execute)), [9, 3], policy
        )
    )

    if wrote is None:
        assert executed == []
        return
    ((sql, params),) = executed
    assert 'UPDATE library_videos SET capture' in sql
    assert wrote in sql
    assert params['keys'] == [3, 9]


@pytest.mark.parametrize(
    ('policy', 'wrote'),
    [('store', None), ('store_coarse', 'round('), ('drop', 'centre_lat = NULL')],
)
def test_the_purge_limits_the_centres_of_the_graph_s_places(policy: str, wrote: str | None) -> None:
    """A home or a frequent place keeps a centre worked out from the positions the photos had."""
    executed: list[tuple[str, Any]] = []

    async def execute(statement: Any, params: Any = None) -> None:
        executed.append((str(statement), params))

    session = fake_session(SimpleNamespace(execute=execute))
    run(graph_entities.limit_centres(session, PROJECT, policy))

    if wrote is None:
        assert executed == []
        return
    ((sql, params),) = executed
    assert 'UPDATE place_details SET' in sql
    assert wrote in sql
    assert params['p'] == PROJECT


# --- a scan and an upload read the policy where they write -----------------------------------------


@pytest.mark.parametrize('policy', ['store_coarse', 'drop'])
def test_a_scan_writes_its_videos_under_the_policy_read_in_that_transaction(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    sent: dict[str, Any] = {}

    async def register(_s: Any, _p: Any, _k: int, videos: list[Any], **kw: Any) -> list[Any]:
        sent['register'] = kw['policy']
        sent['capture'] = [v.row.capture for v in videos]
        return []

    async def upsert(_s: Any, _p: Any, videos: list[Any]) -> dict[str, int]:
        return {}

    async def store_files(_s: Any, _p: Any, _files: list[Any], policy: str) -> None:
        sent['tracks'] = policy

    def video_row(_key: str, _size: int, _read: Any, policy: str) -> Any:
        return SimpleNamespace(capture=policy)

    monkeypatch.setattr(scan, 'register_videos', register)
    monkeypatch.setattr(scan, 'upsert_videos', upsert)
    monkeypatch.setattr(scan, 'store_files', store_files)
    monkeypatch.setattr(scan, 'video_row', video_row)
    _policy(monkeypatch, policy)
    entry = MediaEntry(Path('/x/a.mp4'), 1, 1)
    read: Any = SimpleNamespace(capture=None)
    content: Any = None

    run(
        scan._store_videos(
            fake_session(), PROJECT, 7, 'media_scan', [], [((entry, 'source/a.mp4', read), content)],
            scan.ScanCounts(),
        )
    )  # fmt: skip

    assert sent == {'register': policy, 'capture': [policy], 'tracks': policy}


def test_a_scan_stores_a_gpx_file_under_the_policy_read_in_that_transaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sent: list[str] = []
    order: list[str] = []

    async def erased(*_a: Any) -> bool:
        return False

    async def store(*_a: Any, policy: str, **_k: Any) -> list[int]:
        sent.append(policy)
        return []

    @contextlib.asynccontextmanager
    async def session() -> Any:
        order.append('open')
        yield fake_session()

    monkeypatch.setattr(scan, 'parse_gpx', lambda *_a, **_k: ('maker', []))
    monkeypatch.setattr(scan, 'gpx_erased', erased)
    monkeypatch.setattr(scan, 'store_segments', store)
    _policy(monkeypatch, 'store_coarse', order)
    file = tmp_path / 'day.gpx'
    file.write_bytes(b'<gpx/>')

    run(
        scan._scan_gpx(
            fake_job_context(SimpleNamespace(session=session)),
            PROJECT,
            MediaEntry(file, 6, 1),
            scan.ScanCounts(),
        )
    )

    assert sent == ['store_coarse']
    assert order == ['open', 'policy']


def test_an_uploaded_video_is_stored_under_the_policy_read_in_its_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    sent: dict[str, Any] = {}

    async def bound() -> uuid.UUID:
        return PROJECT

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def reads(_client: Any, items: list[Any]) -> list[Any]:
        order.append('read the files')
        return [SimpleNamespace(capture=None, tracks=SimpleNamespace(device=None, segments=()))]

    async def register(_s: Any, _p: Any, _k: int, videos: list[Any], **kw: Any) -> list[Any]:
        sent['register'] = kw['policy']
        sent['capture'] = [v.row.capture for v in videos]
        return [SimpleNamespace(video_key=None, outcome='failed', reason='x', image_id=None)]

    async def store_files(_s: Any, _p: Any, _files: list[Any], policy: str) -> None:
        sent['tracks'] = policy

    @contextlib.asynccontextmanager
    async def opened() -> Any:
        yield fake_session()

    monkeypatch.setattr(uploads, 'is_library', lambda: True)
    monkeypatch.setattr(uploads, 'kept_location', lambda key: key)
    monkeypatch.setattr(uploads, 'bound_project_id', bound)
    monkeypatch.setattr(uploads, 'current_project_key', lambda: 7)
    monkeypatch.setattr(uploads, 'readd', nothing)
    monkeypatch.setattr(uploads, 'get_photo_path_client', lambda: object())
    monkeypatch.setattr(uploads, 'read_videos', reads)
    monkeypatch.setattr(
        uploads, 'video_row', lambda _k, _s, _r, policy: SimpleNamespace(capture=policy)
    )
    monkeypatch.setattr(uploads, 'register_videos', register)
    monkeypatch.setattr(uploads, 'store_files', store_files)
    monkeypatch.setattr(uploads, '_store_requested_choices', nothing)
    monkeypatch.setattr(uploads, 'async_session_factory', lambda: opened)
    monkeypatch.setattr(uploads, 'project_tx', _tx)
    _policy(monkeypatch, 'store_coarse', order)
    video = uploads.LandedVideo(
        'source/a.mp4', None, cast('Any', SimpleNamespace(size=1, sha256='s', imohash='h'))
    )

    run(uploads.register_landed_videos([video], source='upload'))

    assert order == ['read the files', 'policy']
    assert sent == {
        'register': 'store_coarse',
        'capture': ['store_coarse'],
        'tracks': 'store_coarse',
    }


# --- a print layout ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('policy', 'town'), [('store', 'Sintra'), ('store_coarse', None), ('drop', None)]
)
def test_a_print_edit_names_a_town_only_under_store(
    monkeypatch: pytest.MonkeyPatch, policy: str, town: str | None
) -> None:
    async def names(*_a: Any) -> dict[int, Any]:
        return {}

    async def facts(*_a: Any) -> list[Any]:
        return [SimpleNamespace(photo_key=5, taken_local=datetime(2019, 6, 3, tzinfo=UTC))]

    async def towns(*_a: Any) -> dict[int, str]:
        return {5: 'Sintra'}

    monkeypatch.setattr(edits, 'photo_names', names)
    monkeypatch.setattr(edits.reads, 'photo_facts', facts)
    monkeypatch.setattr(edits.library_place_reads, 'photo_towns', towns)
    _policy(monkeypatch, policy)

    said = run(edits._read_said(fake_session(), PROJECT, [5]))

    assert said[5].place == town


# --- the place jobs read the policy after the photo lock --------------------------------------------


def test_the_places_job_reads_the_policy_after_it_has_locked_the_photos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    pages = [[1, 2], []]

    @contextlib.asynccontextmanager
    async def bound(_ctx: Any) -> Any:
        yield PROJECT

    async def versions(_ctx: Any) -> tuple[None, int]:
        return None, 9

    async def pending(*_a: Any, **_k: Any) -> list[int]:
        return pages.pop(0)

    async def lock(_s: Any, keys: list[int]) -> list[int]:
        order.append('lock')
        return keys

    async def batch(*_a: Any, **kw: Any) -> dict[str, int]:
        order.append(f'write under {kw["policy"]}')
        return {'placed': 0, 'cleared': 0}

    async def progress(*_a: Any) -> None:
        return None

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield fake_session()

    monkeypatch.setattr(places, 'bound_job_project', bound)
    monkeypatch.setattr(places, '_versions', versions)
    monkeypatch.setattr(places.repo, 'pending_photos', pending)
    monkeypatch.setattr(places, 'lock_photos', lock)
    monkeypatch.setattr(places, 'place_batch', batch)
    _policy(monkeypatch, 'store_coarse', order)
    ctx = SimpleNamespace(session=session, cancelled=lambda: False, progress=progress)

    run(places.run_places_job(fake_job_context(ctx)))

    assert order == ['lock', 'policy', 'write under store_coarse']


def test_the_video_places_step_reads_the_policy_after_it_has_locked_the_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    async def lock(_s: Any, _keys: Any) -> None:
        order.append('lock')

    async def place_video(*_a: Any, policy: str, **_k: Any) -> int:
        order.append(f'write under {policy}')
        return 1

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield fake_session()

    monkeypatch.setattr(objects_job, 'lock_photos', lock)
    monkeypatch.setattr(objects_job.track_places, 'place_video', place_video)
    _policy(monkeypatch, 'store_coarse', order)
    ctx = SimpleNamespace(session=session, cancelled=lambda: False, paused=lambda: False)
    page: Any = [SimpleNamespace(video_key=1, photo_key=1001)]
    counts = {'videos': 0, 'tracks': 0, 'not_analysed': 0}

    done = run(objects_job._place_page(fake_job_context(ctx), PROJECT, page, 5, counts))

    assert order == ['lock', 'policy', 'write under store_coarse']
    assert present(done) == (1, 1)
