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

from src.db.repos import (
    graph_entities,
    library_events,
    library_places,
    library_videos,
    photo_state,
    settings as settings_repo,
    state,
)
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.services.curation import location_policy_store
from src.services.curation.bulk_ingest.folder_scan import MediaEntry
from src.services.library import places
from src.services.library.metadata import scan, tracks
from src.services.library.prints import edits
from src.services.library.video import objects_job, uploads
from src.services.source_backfill import location_purge
from src.services.source_backfill.capture import capture_row
from tests._fake_args import fake_job_context, fake_session, present


PROJECT = uuid.UUID(int=7)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


@contextlib.asynccontextmanager
async def _tx(*_a: Any, **_k: Any) -> Any:
    yield


def _policy(monkeypatch: pytest.MonkeyPatch, policy: str, order: list[str] | None = None) -> None:
    """The policy a writer reads: the read that holds the policy to the end of its transaction."""

    async def read(*_a: Any) -> str:
        if order is not None:
            order.append('policy')
        return policy

    monkeypatch.setattr(settings_repo, 'location_policy_for_write', read)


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

    async def read(*_a: Any) -> str:
        return policy

    monkeypatch.setattr(settings_repo, 'location_policy_in', read)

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
    monkeypatch.setattr(places, '_job_versions', versions)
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


# --- no write outlives a change of the policy ---------------------------------------------------------


def test_the_read_for_a_write_holds_the_policy_before_it_reads_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    async def execute(statement: Any, params: Any = None) -> None:
        order.append(str(statement))
        assert params == {'project': PROJECT}

    async def read(*_a: Any) -> str:
        order.append('read')
        return 'drop'

    monkeypatch.setattr(settings_repo, 'location_policy_in', read)
    session = fake_session(SimpleNamespace(execute=execute))

    assert run(settings_repo.location_policy_for_write(session, PROJECT)) == 'drop'
    assert 'pg_advisory_xact_lock_shared' in order[0]
    assert order[1] == 'read'


def test_a_change_of_the_policy_waits_for_the_writes_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    async def bound() -> uuid.UUID:
        return PROJECT

    async def lock(*_a: Any) -> None:
        order.append('lock')

    async def put(*_a: Any, **_k: Any) -> Any:
        order.append('write')
        return SimpleNamespace(location_policy='store_coarse', revision=2)

    async def merge(*_a: Any, **_k: Any) -> None:
        return None

    @contextlib.asynccontextmanager
    async def opened() -> Any:
        yield fake_session()

    monkeypatch.setattr(location_policy_store, 'bound_project_id', bound)
    monkeypatch.setattr(location_policy_store, 'async_session_factory', lambda: opened)
    monkeypatch.setattr(location_policy_store, 'project_tx', _tx)
    monkeypatch.setattr(settings_repo, 'lock_location_policy_change', lock)
    monkeypatch.setattr(settings_repo, 'put_settings', put)
    monkeypatch.setattr(settings_repo, 'merge_library_keys', merge)

    run(location_policy_store.write_location_policy('store_coarse', expected_revision=1))

    assert order == ['lock', 'write']


@pytest.mark.parametrize(
    ('policy', 'stored'), [('store_coarse', (38.72, -9.12, 'coarse')), ('drop', (None, None, None))]
)
def test_a_capture_written_after_a_tightening_is_brought_within_it(
    monkeypatch: pytest.MonkeyPatch, policy: str, stored: tuple[Any, ...]
) -> None:
    """An ingest, an import or a combine that read the policy before the change writes through here."""
    written: list[dict[str, Any]] = []

    async def is_library(*_a: Any) -> bool:
        return False

    async def capture(_s: Any, _p: Any, rows: Any) -> list[Any]:
        written.extend(rows)
        return []

    async def context(*_a: Any) -> Any:
        return None

    async def deltas(*_a: Any) -> int:
        return 0

    monkeypatch.setattr(state, 'is_library', is_library)
    monkeypatch.setattr(state, '_store_capture', capture)
    monkeypatch.setattr(state, 'tally_context', context)
    monkeypatch.setattr(state, '_insert_deltas', deltas)
    monkeypatch.setattr(state.tallies, 'tally_deltas', lambda *_a: [])
    _policy(monkeypatch, policy)
    row = capture_row(
        CaptureMetadata(
            exif_status='ok', location=CaptureLocation(latitude=38.7234567, longitude=-9.1234567)
        ),
        'store',
        photo_key=5,
        analyser_id=1,
    )

    run(state.store_states(fake_session(), PROJECT, capture=[row]))

    assert [(r['lat'], r['lon'], r['location_precision']) for r in written] == [stored]


@pytest.mark.parametrize(
    ('policy', 'labelled_under', 'centre', 'label'),
    [('store', 'store', (38.7234567, -9.1234567), 'Sintra'),
     ('store_coarse', 'store_coarse', (38.72, -9.12), 'Sintra'),
     ('store_coarse', 'store', (38.72, -9.12), None),
     ('drop', 'store', (None, None), None)],
)  # fmt: skip
def test_an_event_written_after_a_tightening_keeps_no_finer_centre(
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    labelled_under: str,
    centre: tuple[float | None, float | None],
    label: str | None,
) -> None:
    written: list[dict[str, Any]] = []

    async def upsert(_s: Any, _model: Any, rows: list[dict[str, Any]], **_k: Any) -> int:
        written.extend(rows)
        return len(rows)

    monkeypatch.setattr(library_events, 'upsert_distinct', upsert)
    _policy(monkeypatch, policy)
    row = {
        'entity_key': 1,
        'centre_lat': 38.7234567,
        'centre_lon': -9.1234567,
        'place_label': 'Sintra',
    }

    run(library_events.write_details(fake_session(), PROJECT, [row], labelled_under))

    assert [((r['centre_lat'], r['centre_lon']), r['place_label']) for r in written] == [
        (centre, label)
    ]


@pytest.mark.parametrize(
    ('policy', 'kept'),
    [('store', (38.7234567, -9.1234567, 90.0)), ('store_coarse', (38.72, -9.12, 90.0)),
     ('drop', (None, None, None))],
)  # fmt: skip
def test_a_place_of_the_graph_written_after_a_tightening_keeps_no_finer_centre(
    monkeypatch: pytest.MonkeyPatch, policy: str, kept: tuple[float | None, ...]
) -> None:
    written: list[dict[str, Any]] = []

    async def upsert(_s: Any, _model: Any, rows: list[dict[str, Any]], **_k: Any) -> int:
        written.extend(rows)
        return len(rows)

    monkeypatch.setattr(graph_entities, 'upsert_distinct', upsert)
    _policy(monkeypatch, policy)
    row = {'entity_key': 1, 'centre_lat': 38.7234567, 'centre_lon': -9.1234567, 'radius_m': 90.0}

    run(graph_entities.write_place_details(fake_session(), PROJECT, [row]))

    assert [(r['centre_lat'], r['centre_lon'], r['radius_m']) for r in written] == [kept]


def test_an_uploaded_gpx_file_is_stored_under_the_policy_read_in_its_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    sent: list[str] = []

    @contextlib.asynccontextmanager
    async def tx(*_a: Any) -> Any:
        order.append('open')
        yield

    async def nothing(*_a: Any) -> list[Any]:
        return []

    async def store(*_a: Any, policy: str, **_k: Any) -> list[int]:
        sent.append(policy)
        return []

    monkeypatch.setattr(tracks, 'parse_gpx', lambda *_a, **_k: ('maker', []))
    monkeypatch.setattr(tracks, 'project_tx', tx)
    monkeypatch.setattr(tracks, 'clear_tombstones', nothing)
    monkeypatch.setattr(tracks, 'store_segments', store)
    monkeypatch.setattr(tracks, 'cards_by_keys', nothing)
    _policy(monkeypatch, 'store_coarse', order)

    run(tracks.upload_gpx(fake_session(), PROJECT, [('day.gpx', b'<gpx/>')]))

    assert order == ['open', 'policy']
    assert sent == ['store_coarse']


# --- a new places data set, and a photo still waiting for its place ----------------------------------


def test_a_new_places_data_set_reopens_no_photo_whose_position_was_rounded() -> None:
    """Its country and region stay the ones of the exact point: named again from the rounded one they
    could fall across a border, outside a rule that hides the region."""
    sql = str(library_places._SEED)
    assert 'round(s.lat::numeric, 2)' in sql
    assert 'round(s.lon::numeric, 2)' in sql
    assert 'FROM photo_places pp' in sql


@pytest.mark.parametrize(('policy', 'placed'), [('store_coarse', True), ('drop', False)])
def test_the_purge_places_a_waiting_photo_before_it_rounds_its_position(
    monkeypatch: pytest.MonkeyPatch, policy: str, placed: bool
) -> None:
    order: list[str] = []

    def record(name: str, value: Any = None) -> Any:
        async def call(*_a: Any, **_k: Any) -> Any:
            order.append(name)
            return value

        return call

    async def batch(_s: Any, _p: Any, keys: list[int], **kw: Any) -> None:
        order.append(f'place {keys} under {kw["policy"]}')

    monkeypatch.setattr(location_purge, 'photo_page', record('page', [3, 5, 8]))
    monkeypatch.setattr(location_purge, 'lock_photos', record('lock'))
    monkeypatch.setattr(location_purge, 'located_captures', record('captures', []))
    monkeypatch.setattr(location_purge, 'is_library', record('library', True))
    monkeypatch.setattr(location_purge, 'store_photo_states', record('refold', 0))
    monkeypatch.setattr(location_purge.places_repo, 'pending_photos', record('pending', [5, 8, 11]))
    monkeypatch.setattr(location_purge.places, 'versions', record('versions', ('points', 9)))
    monkeypatch.setattr(location_purge.places, 'place_batch', batch)
    for module, name in (
        (location_purge.places_repo, 'clear_places'),
        (location_purge.places_repo, 'strip_towns'),
        (location_purge.track_places_repo, 'limit_positions'),
        (location_purge.videos_repo, 'limit_captures'),
    ):
        monkeypatch.setattr(module, name, record(name))

    run(location_purge.purge_page(fake_session(), PROJECT, policy, 0))

    done = [o for o in order if o.startswith('place ')]
    assert done == (['place [5, 8] under store_coarse'] if placed else [])
    if placed:
        assert order.index(done[0]) < order.index('refold')


def test_a_change_of_the_policy_waits_longer_than_a_request_waits_for_a_lock() -> None:
    """The role's 2 s ``lock_timeout`` would answer 503 behind any write under way; the wait stays under the
    role's 30 s ``statement_timeout``."""
    sent: list[str] = []

    async def execute(statement: Any, _params: Any = None) -> None:
        sent.append(str(statement))

    run(
        settings_repo.lock_location_policy_change(
            fake_session(SimpleNamespace(execute=execute)), PROJECT
        )
    )

    assert sent[0] == "SET LOCAL lock_timeout = '20s'"
    assert 'pg_advisory_xact_lock(' in sent[1]
