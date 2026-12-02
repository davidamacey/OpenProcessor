"""The trash of videos and GPS tracks: the acts, the readers that hide a trashed row, the list by kind,
the counts of an empty, the operations and their undo (lane L-V4, chapter 4; database tier)."""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from src.config.retention import TRASH_RETENTION_DAYS
from src.db.repos import (
    library_media_trash as repo,
    library_metadata,
    library_track_reads as tracks,
    library_video_reads as videos,
)
from src.db.session import async_session_factory, project_tx
from src.services.erasure import kept
from src.services.library import media_trash, operations, trash


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_media_trash_seed import MediaWorld, media_world


if TYPE_CHECKING:
    from src.schemas.curation.library_trash import MediaTrashResponse


pytestmark = [pytest.mark.db]


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> MediaWorld:
    return media_world(pg, 'mtrash')


def _move(
    world: MediaWorld, kind: str, ids: list[Any], *, trash_it: bool, dry: bool = False
) -> Any:
    async def go() -> MediaTrashResponse:
        async with async_session_factory()() as session:
            return await media_trash.move_media(
                session, world.project, kind, [str(i) for i in ids], trash=trash_it, dry_run=dry
            )

    return asyncio.run(go())


def _read(world: MediaWorld, call: Any) -> Any:
    async def go() -> Any:
        async with async_session_factory()() as session, project_tx(session, world.project):
            return await call(session)

    return asyncio.run(go())


def _age(world: MediaWorld, table: str, key_column: str, key: int, days: int) -> None:
    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        conn.execute(
            f'UPDATE {table} SET trashed_at = now() - make_interval(days => %s) '
            f'WHERE {key_column} = %s',
            (days, key),
        )


def test_trash_restore_and_the_dry_run_of_a_video(world: MediaWorld) -> None:
    vid = world.video_ids
    foreign, garbage = str(world.other_video_id), 'not-a-uuid'
    dry = _move(world, 'video', [vid[0], vid[1]], trash_it=True, dry=True)
    assert (dry.n_changed, dry.dry_run, dry.op_id) == (2, True, None)
    assert not world.trashed('library_videos', 'video_key', world.video_keys[0])
    done = _move(world, 'video', [vid[0], foreign, garbage], trash_it=True)
    assert (done.n_changed, done.dry_run) == (1, False)
    assert done.op_id is not None
    assert world.trashed('library_videos', 'video_key', world.video_keys[0])
    assert not world.trashed('library_videos', 'video_key', world.video_keys[1])
    assert not world.rows(
        'SELECT 1 FROM library_videos WHERE video_id = %s AND trashed_at IS NOT NULL', foreign
    ), "another project's id is skipped"
    assert _move(world, 'video', [vid[0]], trash_it=True).n_changed == 0, 'already in the trash'
    back = _move(world, 'video', [vid[0]], trash_it=False)
    assert back.n_changed == 1
    assert not world.trashed('library_videos', 'video_key', world.video_keys[0])


def test_a_gpx_track_goes_to_the_trash_and_an_embedded_track_is_refused(world: MediaWorld) -> None:
    assert _move(world, 'track', [world.track_ids[0]], trash_it=True).n_changed == 1
    assert world.trashed('media_tracks', 'track_key', world.track_keys[0])
    with pytest.raises(media_trash.EmbeddedTrackError):
        _move(world, 'track', [world.track_ids[1], world.embedded_track_ids[0]], trash_it=True)
    assert not world.trashed('media_tracks', 'track_key', world.track_keys[1]), 'nothing moved'
    assert not world.trashed('media_tracks', 'track_key', world.embedded_track_keys[0])
    assert _move(world, 'track', [world.track_ids[0]], trash_it=False).n_changed == 1
    assert _move(world, 'track', [world.other_track_id], trash_it=True).n_changed == 0, (
        "another project's track is skipped"
    )
    assert not world.rows(
        'SELECT 1 FROM media_tracks WHERE track_id = %s AND trashed_at IS NOT NULL',
        world.other_track_id,
    )


@pytest.mark.asyncio
async def test_the_route_answers_422_embedded_track(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    from src.routers.curation import library_tracks as routes

    async def refuse(*_a: Any, **_k: Any) -> Any:
        raise media_trash.EmbeddedTrackError

    monkeypatch.setattr(routes.media_trash, 'move_media', refuse)
    monkeypatch.setattr(routes, 'current_project_id', uuid.uuid4)
    with pytest.raises(HTTPException) as caught:
        await routes.trash_tracks_route(None, routes.MediaTrashRequest(ids=['x']))  # type: ignore[arg-type]
    assert caught.value.status_code == 422
    assert caught.value.detail['error'] == 'embedded_track'  # type: ignore[index]


def test_a_trashed_video_is_gone_from_every_reader_and_back_when_restored(
    world: MediaWorld,
) -> None:
    video_id = world.video_ids[0]

    def seen() -> Any:
        return _read(world, lambda s: videos.video_by_image_id(s, world.project, video_id))

    assert seen() is not None
    _move(world, 'video', [video_id], trash_it=True)
    assert seen() is None
    listed = _read(world, lambda s: tracks.videos_page(s, world.project, after=None, limit=10))
    assert str(video_id) not in {str(r['video_id']) for r in listed}
    cards = _read(
        world,
        lambda s: tracks.tracks_page(
            s, world.project, time_from=None, time_to=None, after=None, limit=50
        ),
    )
    assert {str(c['track_id']) for c in cards}.isdisjoint(map(str, world.embedded_track_ids)), (
        "an embedded track follows its video's trash"
    )
    assert len(cards) == 2, 'the two GPX tracks stay'
    _move(world, 'video', [video_id], trash_it=False)
    assert seen() is not None


def test_a_trashed_track_is_absent_from_list_detail_covering_and_geotag_span(
    world: MediaWorld,
) -> None:
    track_id = world.track_ids[0]
    inside = dt.datetime(2019, 6, 14, 17, 20, 3, tzinfo=dt.UTC).replace(tzinfo=None)

    def probe() -> tuple[Any, Any, Any, Any]:
        return (
            _read(world, lambda s: tracks.track_by_id(s, world.project, track_id)),
            _read(world, lambda s: library_metadata.track_span(s, world.project, track_id)),
            _read(world, lambda s: library_metadata.covering_track_id(s, world.project, inside)),
            _read(
                world,
                lambda s: tracks.cards_by_keys(s, world.project, [world.track_keys[0]]),
            ),
        )

    detail, span, covering, cards = probe()
    assert detail is not None
    assert span is not None
    assert covering in {str(world.track_ids[0]), str(world.track_ids[1])}
    assert len(cards) == 1
    _move(world, 'track', [track_id, world.track_ids[1]], trash_it=True)
    assert probe() == (None, None, None, [])
    left = _read(
        world,
        lambda s: tracks.tracks_page(
            s, world.project, time_from=None, time_to=None, after=None, limit=50
        ),
    )
    assert {str(c['track_id']) for c in left} == set(map(str, world.embedded_track_ids))
    _move(world, 'track', [track_id, world.track_ids[1]], trash_it=False)
    assert probe()[0] is not None


def test_the_list_is_newest_trashed_first_per_kind_with_days_left_and_pages_by_cursor(
    world: MediaWorld,
) -> None:
    _move(world, 'video', world.video_ids, trash_it=True)
    _move(world, 'track', world.track_ids, trash_it=True)
    _age(world, 'library_videos', 'video_key', world.video_keys[0], 10)
    _age(world, 'library_videos', 'video_key', world.video_keys[1], TRASH_RETENTION_DAYS + 3)
    _age(world, 'media_tracks', 'track_key', world.track_keys[1], 5)

    async def page(kind: str, cursor: str | None = None, limit: int = 100) -> Any:
        async with async_session_factory()() as session:
            return await media_trash.list_trash_by_kind(
                session, world.project, kind, cursor=cursor, limit=limit
            )

    vids = asyncio.run(page('video'))
    # video 2 was trashed just now, then 0 (10 days), then 1 (past the retention)
    assert [t.video_id for t in vids.videos] == [str(world.video_ids[i]) for i in (2, 0, 1)]
    assert [t.days_left for t in vids.videos] == [
        TRASH_RETENTION_DAYS,
        TRASH_RETENTION_DAYS - 10,
        0,
    ]
    assert vids.photos == []
    assert vids.tracks == []
    assert (vids.n_videos, vids.n_tracks, vids.total) == (3, 2, 3)
    assert vids.retention_days == TRASH_RETENTION_DAYS
    trk = asyncio.run(page('track'))
    assert [t.track_id for t in trk.tracks] == [
        str(world.track_ids[0]),
        str(world.track_ids[1]),
    ]
    assert trk.tracks[1].days_left == TRASH_RETENTION_DAYS - 5
    assert trk.tracks[0].n_points == 5
    first = asyncio.run(page('video', limit=2))
    assert first.next_cursor is not None
    second = asyncio.run(page('video', cursor=first.next_cursor, limit=2))
    assert [t.video_id for t in first.videos + second.videos] == [t.video_id for t in vids.videos]
    assert second.next_cursor is None
    photo = asyncio.run(page('photo'))
    assert (photo.photos, photo.videos, photo.tracks) == ([], [], [])
    assert (photo.n_videos, photo.n_tracks) == (3, 2)


def _empty(world: MediaWorld, confirm: int | None, *, dry: bool = False) -> Any:
    return asyncio.run(trash.empty_trash(world.project, dry_run=dry, confirm_count=confirm))


@pytest.fixture
def no_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    async def preview(_project: uuid.UUID, _subject: Any) -> Any:
        return kept.kept_answer({})

    monkeypatch.setattr(trash, 'kept_preview', preview)
    from src.services.jobs import dispatch

    monkeypatch.setattr(dispatch, 'dispatch', lambda _kind, _job_id: None)


@pytest.mark.usefixtures('no_kept')
def test_the_empty_counts_three_kinds_and_a_wrong_confirm_count_is_a_409(world: MediaWorld) -> None:
    from _library_gf_seed import library_photos

    from src.domain.claim_kinds import ClaimKind
    from src.domain.claim_payloads import Empty
    from src.services.record import human

    async def photos() -> None:
        from _library_gf_seed import builder_for

        keys = await library_photos(world.project, 2)
        await human.run_gallery_act(
            world.project,
            kind='trash',
            params={},
            photo_keys=keys,
            build_for=builder_for(ClaimKind.TRASHED, Empty()),
        )

    asyncio.run(photos())
    _move(world, 'video', world.video_ids[:2], trash_it=True)
    _move(world, 'video', [world.video_ids[0]], trash_it=False)
    _move(world, 'track', [world.track_ids[0]], trash_it=True)
    _move(world, 'video', [world.video_ids[0]], trash_it=True)
    dry = _empty(world, None, dry=True)
    # video 0 owns two embedded tracks of 4 points each; the GPX track holds 5
    assert (dry.n_photos, dry.n_videos, dry.n_tracks, dry.n_track_points) == (2, 2, 1, 13)
    with pytest.raises(trash.TrashChangedError) as refused:
        _empty(world, 2)
    assert str(refused.value) == (
        'The trash changed: 2 photos, 2 videos and 1 GPS track are in it now.'
    )
    started = _empty(world, 5)
    assert started.job_id is not None
    assert (started.n_videos, started.n_tracks) == (2, 1)


def test_the_expiry_probe_sees_an_old_video_or_track_and_nothing_younger(world: MediaWorld) -> None:
    cutoff = dt.datetime.now(dt.UTC) - dt.timedelta(days=TRASH_RETENTION_DAYS)

    def due() -> bool:
        return _read(world, lambda s: repo.has_expired_media(s, world.project, cutoff))

    _move(world, 'track', [world.track_ids[0]], trash_it=True)
    _move(world, 'video', [world.video_ids[0]], trash_it=True)
    assert not due()
    _age(world, 'media_tracks', 'track_key', world.track_keys[0], TRASH_RETENTION_DAYS + 1)
    assert due()
    _move(world, 'track', [world.track_ids[0]], trash_it=False)
    assert not due()
    _age(world, 'library_videos', 'video_key', world.video_keys[0], TRASH_RETENTION_DAYS + 1)
    assert due()


def test_a_trash_is_an_operation_in_the_list_and_its_undo_restores(world: MediaWorld) -> None:
    done = _move(world, 'video', world.video_ids[:2], trash_it=True)

    async def listing() -> Any:
        async with async_session_factory()() as session:
            return await operations.list_operations(session, world.project, cursor=None, limit=10)

    row = asyncio.run(listing()).operations[0]
    assert (row.op_id, row.kind, row.n_media) == (done.op_id, 'media_trash', 2)
    assert row.label == 'Moved 2 videos to the trash'
    undone = asyncio.run(operations.undo_operation(world.project, done.op_id))
    assert undone.n_media == 2
    assert not world.trashed('library_videos', 'video_key', world.video_keys[0])
    assert asyncio.run(listing()).operations[0].undone is True
    assert asyncio.run(operations.undo_operation(world.project, done.op_id)).n_media == 0


def test_the_undo_of_a_restore_trashes_again_and_a_track_sentence_is_singular(
    world: MediaWorld,
) -> None:
    _move(world, 'track', [world.track_ids[0]], trash_it=True)
    back = _move(world, 'track', [world.track_ids[0]], trash_it=False)
    assert not world.trashed('media_tracks', 'track_key', world.track_keys[0])
    asyncio.run(operations.undo_operation(world.project, back.op_id))
    assert world.trashed('media_tracks', 'track_key', world.track_keys[0])

    async def label() -> str:
        async with async_session_factory()() as session:
            page = await operations.list_operations(session, world.project, cursor=None, limit=10)
        return next(o.label for o in page.operations if o.op_id == back.op_id)

    assert asyncio.run(label()) == 'Restored 1 GPS track from the trash'
