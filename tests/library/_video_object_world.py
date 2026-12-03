"""A small library of videos with object tracks, a class registry that holds a merged class, and a neighbour
project with a dog of its own (database tier of the video-object tests, lane L-VOB, chapter 14)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import psycopg
from _library_media_trash_seed import MediaWorld, media_world

from src.db.session import async_session_factory, project_tx
from src.services.library import query


if TYPE_CHECKING:
    from src.domain.library_filter import LibraryFilterSpec


# (class_id, registry name, merged_into): ``Canine`` was merged into ``dog``, so it is deprecated
CLASSES = ((0, 'dog', None), (1, 'Canine', 0), (2, 'car', None))
# video index -> its tracks (class name as the registry spells it, start, end)
TRACKS = {
    0: (('dog', 1.0, 4.0), ('dog', 8.0, 12.0), ('dog', 20.0, 20.0), ('car', 5.0, 9.0)),
    1: (('Canine', 2.0, 6.0),),
    2: (('car', 0.0, 3.0), ('car', 10.0, 15.0)),
}


@dataclass(frozen=True)
class ObjectWorld:
    media: MediaWorld

    @property
    def project(self) -> uuid.UUID:
        return self.media.project

    @property
    def videos(self) -> list[int]:
        """The photo keys of the three videos."""
        return self.media.photo_keys

    def sql(self, statement: str, *params: Any) -> list[tuple[Any, ...]]:
        return self.media.rows(statement, *params)


def object_world(pg: Any, slug: str) -> ObjectWorld:
    media = media_world(pg, slug)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for project in (media.project, media.other_project):
            conn.execute(
                'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, %s)',
                (project, len(CLASSES)),
            )
            for class_id, name, merged in CLASSES:
                conn.execute(
                    'INSERT INTO project_classes (project_id, class_id, name, name_key, deprecated, '
                    'merged_into) VALUES (%s, %s, %s, %s, %s, %s)',
                    (
                        project,
                        class_id,
                        name,
                        name.lower().replace('-', '_'),
                        merged is not None,
                        merged,
                    ),
                )
        for video, tracks in TRACKS.items():
            for track_no, (name, start, end) in enumerate(tracks, 1):
                _track(conn, media.project, media.photo_keys[video], track_no, name, start, end)
        _track(conn, media.other_project, media.other_photo_key, 1, 'dog', 0.0, 5.0)
    return ObjectWorld(media)


def _track(
    conn: Any, project: uuid.UUID, photo: int, number: int, name: str, start: float, end: float
) -> None:
    conn.execute(
        'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, '
        "best_t_s, best_box, score, n_frames) VALUES (%s, %s, %s, %s, %s, %s, %s, '{0.1,0.1,0.5,0.6}', "
        '0.9, 30)',
        (project, photo, number, name, start, end, start),
    )


async def listed(world: ObjectWorld, spec: LibraryFilterSpec) -> list[int]:
    """The photo keys the library's list reads for ``spec`` (newest first), as a request reads them."""
    async with async_session_factory()() as session, project_tx(session, world.project):
        scope = await query.library_scope(session, world.project, class_names=spec.class_name or ())
        page = await query.page_keys(session, scope, query.ListSpec(spec), cursor=None, limit=100)
    return page.photo_keys
