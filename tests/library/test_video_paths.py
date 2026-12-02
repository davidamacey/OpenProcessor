"""A video through the photo paths: trash, restore, erase, claims, clean-up and statistics (lane L-VI1b, chapter 14).

A video is a ``photos`` row of the video kind (decision D1), so what the lane of chapter 4 built for videos
alone (their own trash, their own erase, a claim with a video subject) is gone and the photo paths do the
work. The offline groups run anywhere; the groups marked ``db`` need PostgreSQL and run at the stage 1 wave.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.config.retention import TRASH_RETENTION_DAYS
from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.routers.curation import library_videos
from src.schemas.curation.library_organise import PhotoTile, TrashQuery
from src.schemas.curation.library_trash import TrashPage, TrashTile
from src.services.library import query, trash


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))


# --- step 1: trash and restore -----------------------------------------------------------------


def test_the_video_trash_routes_are_gone() -> None:
    paths = {getattr(route, 'path', '') for route in library_videos.router.routes}
    assert not {p for p in paths if p.endswith(('/videos/trash', '/videos/restore'))}


def test_the_trash_page_has_no_video_list_and_its_tile_is_a_photo_tile() -> None:
    assert 'videos' not in TrashPage.model_fields
    assert 'n_videos' not in TrashPage.model_fields
    assert issubclass(TrashTile, PhotoTile)
    assert 'media_kind' in TrashTile.model_fields


def test_the_trash_lists_photos_or_tracks_and_refuses_the_kind_video() -> None:
    assert TrashQuery(kind='track').kind == 'track'
    with pytest.raises(ValidationError):
        TrashQuery(kind='video')


# --- step 1, database tier (pending wave run) --------------------------------------------------

db = pytest.mark.db


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> Any:
    from _library_media_trash_seed import media_world

    return media_world(pg, 'vpaths')


def _listed(world: Any, call: Any) -> Any:
    async def go() -> Any:
        async with async_session_factory()() as session:
            return await call(session)

    return asyncio.run(go())


def _timeline_keys(world: Any) -> list[int]:
    async def call(session: Any) -> list[int]:
        async with project_tx(session, world.project):
            scope = await query.library_scope(session, world.project)
            spec = query.ListSpec(LibraryFilterSpec())
            page = await query.page_keys(session, scope, spec, cursor=None, limit=100)
        return page.photo_keys

    return _listed(world, call)


@db
def test_a_trashed_video_is_in_the_photo_trash_out_of_the_timeline_and_restore_returns_it(
    world: Any,
) -> None:
    from _library_media_trash_seed import trash_photos

    video = world.photo_keys[0]
    assert video in _timeline_keys(world)
    trash_photos(world.project, [video])
    assert video not in _timeline_keys(world)
    page = _listed(world, lambda s: trash.list_trash(s, world.project, cursor=None, limit=50))
    assert [t.image_id for t in page.photos] == [world.image_ids[0].hex]
    assert page.photos[0].days_left == TRASH_RETENTION_DAYS
    trash_photos(world.project, [video], trash=False)
    assert video in _timeline_keys(world)
    page = _listed(world, lambda s: trash.list_trash(s, world.project, cursor=None, limit=50))
    assert page.photos == []


# --- step 2: erase -------------------------------------------------------------------------------


def test_the_media_chunks_of_the_erasure_keep_tracks_only() -> None:
    from src.db.repos import library_media_trash as repo
    from src.services.erasure import media

    assert hasattr(media, 'erase_track_chunks')
    assert not hasattr(media, 'erase_media_chunks')
    assert not hasattr(repo, 'lock_videos_for_erase')
    assert not hasattr(repo, 'VIDEO')


def test_a_video_is_no_root_of_the_erasure_catalogue_but_still_goes_with_its_photo() -> None:
    from src.services.erasure import catalogue

    roots = {e.table for e in catalogue.CATALOGUE if e.reach == 'root'}
    assert 'library_videos' not in roots
    assert 'library_videos' in catalogue.cascade_tables()
    assert {'video_frames', 'video_captions', 'video_highlights'} <= catalogue.cascade_tables()


def test_the_vectors_of_a_videos_frames_are_deleted_by_the_frames_read_in_the_statement() -> None:
    from src.services.erasure import catalogue

    assert catalogue.video_frame_vector_delete_statement(12, 'frame_pe') == (
        'DELETE FROM vec.v12_v_frame_pe WHERE subject_key IN '
        '(SELECT video_frame_key FROM video_frames WHERE photo_key = ANY(:keys))'
    )


def test_the_runner_deletes_a_video_frame_space_by_the_chunks_video_keys() -> None:
    from types import SimpleNamespace

    from src.db.repos import library_media_trash as repo
    from src.services.erasure import runner

    project: Any = SimpleNamespace(lock_key=12)
    rows: Any = SimpleNamespace(item_keys=(1,), box_keys=(2,), face_keys=(3,), photo_keys=(4, 5, 6))
    videos = repo.VideosOfChunk((5,), 0)
    statement, keys = runner._vector_delete(project, 'video_frame', 'frame_pe', rows, videos)
    assert 'video_frames' in statement
    assert keys == (5,)
    statement, keys = runner._vector_delete(project, 'frame', 'frame_pe', rows, videos)
    assert 'video_frames' not in statement
    assert keys == (4, 5, 6), 'the photo frame space is by every photo of the chunk'


def test_the_served_counts_of_an_erase_keep_the_videos_apart_from_the_photos() -> None:
    from src.services.erasure import kept, runner

    result = runner.ErasureResult(
        5, 0, 0, 0, kept.kept_answer({}), n_videos=2, n_tracks=1, n_track_points=13
    )
    served = runner.job_result(result)
    assert (served['n_photos'], served['n_videos']) == (3, 2)
