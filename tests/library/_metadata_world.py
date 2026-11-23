"""A small library with capture rows, for the metadata tests of lane L-M2 (database tier).

Photos are inserted through ``insert_photos`` and their capture rows through ``store_states``, the
paths ingest uses, so ``photo_state`` and ``photo_search`` hold what production folds.
"""

from __future__ import annotations

import datetime as dt
import os
import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import psycopg
from _library_gf_seed import library_project

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.db.repos.photos import NewPhoto, insert_photos
from src.db.repos.state import store_states
from src.db.session import async_session_factory, project_tx
from src.domain.capture_metadata import CaptureMetadata
from src.services.source_backfill.capture import capture_analyser, capture_row


if TYPE_CHECKING:
    from contextlib import AbstractContextManager


@dataclass(frozen=True)
class Shot:
    """What one photo's file says."""

    local: str | None = '2019-06-14T18:22:05'
    offset: int | None = 60
    serial: str | None = None
    model: str | None = 'X-T3'
    lat: float | None = None
    lon: float | None = None
    keywords: tuple[str, ...] = ()
    title: str | None = None


@dataclass(frozen=True)
class World:
    project: uuid.UUID
    slug: str
    keys: list[int]
    ids: list[str]

    def bound(self) -> AbstractContextManager[Any]:
        """The project bound the way a request binds it (the policy read follows the binding)."""
        record = replace(new_project_record(self.slug, base_curation_config()), kind='library')
        return bind_project(record)


def _meta(shot: Shot) -> CaptureMetadata:
    from src.domain.capture_metadata import CaptureLocation

    utc = None
    if shot.local is not None and shot.offset is not None:
        utc = (
            dt.datetime.fromisoformat(shot.local) - dt.timedelta(minutes=shot.offset)
        ).isoformat()
    return CaptureMetadata(
        exif_status='ok',
        taken_local=shot.local,
        taken_utc=utc,
        offset_minutes=shot.offset,
        time_source='exif_original' if shot.local else 'none',
        offset_source='exif_offset' if shot.offset is not None else 'none',
        camera_model=shot.model,
        camera_serial=shot.serial,
        title=shot.title,
        keywords_read=shot.keywords,
        location=None if shot.lat is None else CaptureLocation(shot.lat, shot.lon or 0.0),
        has_location=shot.lat is not None,
    )


async def capture_rows(project: uuid.UUID, keys: list[int], shots: list[Shot]) -> None:
    """Store the capture rows of ``keys`` as ingest or a re-read would (the hook refolds them)."""
    async with async_session_factory()() as session, project_tx(session, project):
        analyser = await capture_analyser(session)
        rows = [
            capture_row(_meta(shot), 'store', photo_key=key, analyser_id=analyser)
            for key, shot in zip(keys, shots, strict=True)
        ]
        await store_states(session, project, capture=rows)


async def world(pg: Any, slug: str, shots: list[Shot]) -> World:
    project = library_project(pg, slug)
    new = [
        NewPhoto(
            uuid.uuid4().hex,
            os.urandom(16),
            os.urandom(32),
            f'p/{i}.jpg',
            10,
            4,
            3,
            1,
            'gpu',
            'upload',
        )
        for i, _ in enumerate(shots)
    ]
    async with async_session_factory()() as session, project_tx(session, project):
        stored = await insert_photos(session, project, new)
    ids = [p.image_id for p in new]
    keys = [stored[i] for i in ids]
    await capture_rows(project, keys, shots)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute('SELECT slug FROM projects WHERE id = %s', (project,)).fetchone()
    assert row is not None
    return World(project, row[0], keys, ids)


def state(pg: Any, key: int) -> dict[str, Any]:
    """``photo_state`` of a photo, read as the superuser."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        cur = conn.execute(
            'SELECT taken_local, taken_utc, time_source, lat, lon, location_source, title, caption, '
            'revision FROM photo_state WHERE photo_key = %s',
            (key,),
        )
        row = cur.fetchone()
        assert row is not None
        return dict(zip([c.name for c in cur.description or []], row, strict=True))


def search_doc(pg: Any, key: int) -> str | None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT doc::text FROM photo_search WHERE photo_key = %s', (key,)
        ).fetchone()
        return None if row is None else row[0]
