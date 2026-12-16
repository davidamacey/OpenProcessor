"""The claims of a photo library at the size lane GF's loaders read them at (chapter 4).

Builds on :mod:`_library_seed` (the library tables of 200,000 photos beside a neighbour) and adds the
claim log the gallery writes: a favourite on every photo with a withdraw on one in twenty, a text claim
on one in ten, a field claim on every entity, an album of 100,000 member claims, and a face claim on one
photo in twenty; the neighbour gets favourites too, so the library is a minority of ``claims``. One
``INSERT ... SELECT`` per kind of row, in claim order, then ``ANALYZE``; no planner option.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any

import _library_seed as seed
from _plan_seed import analyse, library, neighbour, photos_only
from fixtures.seed_cache import Seed


__all__ = [
    'ALBUM_MEMBERS',
    'GALLERY_SEED',
    'GF_ROWS',
    'Gallery',
    'gallery_from_handle',
    'seed_gallery',
]

GF_ROWS = 200_000
ALBUM_MEMBERS = 100_000
ALBUM_OP = uuid.UUID('00000000-0000-4000-8000-00000000ab01')
"""The operation of the album's 100,000 member claims; every block of 1,000 photos has its own
favourite operation, so an operation is a small part of the log, as in a library."""


class Gallery:
    """What the plan tests read from the seeded library."""

    def __init__(
        self, project: uuid.UUID, album: int, photo_keys: list[int], op: uuid.UUID
    ) -> None:
        self.project = project
        self.album = album
        self.photo_keys = photo_keys
        self.op = op
        """A favourite operation of 1,000 photos: the size of a bulk act's chunk."""


def _favourites(conn: Any, project: uuid.UUID, every: int = 1) -> None:
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, photo_key, payload) '
        "SELECT project_id, 'human', 'api', md5(project_id::text || (photo_key / 1000))::uuid, "
        """'favourite_set', 'photo', photo_key, '{"value": true}'::jsonb FROM photos """
        'WHERE project_id = %s AND photo_key %% %s = 0 ORDER BY photo_key',
        (project, every),
    )


def _claims(conn: Any, project: uuid.UUID, album: int) -> None:
    _favourites(conn, project)
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, withdraws_claim_id, payload) '
        "SELECT project_id, 'human', 'api', 'withdraw', 'claim', claim_id, '{}'::jsonb FROM claims "
        "WHERE project_id = %s AND kind = 'favourite_set' AND claim_id %% 20 = 0 ORDER BY claim_id",
        (project,),
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, payload) '
        "SELECT project_id, 'human', 'api', 'text_set', 'media', photo_key, "
        """'{"title": "t", "caption": null}'::jsonb FROM photos WHERE project_id = %s """
        'AND photo_key %% 10 = 0 ORDER BY photo_key',
        (project,),
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, subject_entity_key, payload) '
        "SELECT project_id, 'human', 'api', 'entity_named', 'entity', entity_key, "
        """jsonb_build_object('name', 'n' || entity_key, 'parent_entity_id', null) FROM entities """
        'WHERE project_id = %s ORDER BY entity_key',
        (project,),
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, photo_key, '
        'subject_entity_key, payload) '
        "SELECT p.project_id, 'human', 'api', %s, 'member_added', 'entity', p.photo_key, %s, "
        """jsonb_build_object('subject_kind', 'photo', 'subject_id', replace(p.image_id::text, '-', ''), """
        "'position', null) FROM (SELECT * FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s) p "
        'ORDER BY p.photo_key',
        (ALBUM_OP, album, project, ALBUM_MEMBERS),
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        'subject_face_id, subject_entity_key, payload) '
        "SELECT project_id, 'human', 'api', 'face_confirmed', 'face', photo_key, gen_random_uuid(), %s, "
        "jsonb_build_object('person_entity_id', gen_random_uuid()) FROM photos "
        'WHERE project_id = %s AND photo_key %% 20 = 7 ORDER BY photo_key',
        (album, project),
    )


def seed_gallery(conn: Any) -> Gallery:
    """A library of :data:`GF_ROWS` photos and its claim log, beside a neighbour's photos and claims."""
    from _research_seed import make_project

    with seed.unchecked_loading(conn):
        project = make_project(conn, f'gf-{uuid.uuid4().hex[:8]}')
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
        library(conn, project, GF_ROWS)
        seed.library_state(conn, project, GF_ROWS)
        other = neighbour(conn)
        photos_only(conn, other, seed.NEIGHBOUR_PHOTOS)
        seed.library_state(conn, other, 40_000)
        album = conn.execute(
            "INSERT INTO entities (project_id, kind) VALUES (%s, 'album') RETURNING entity_key",
            (project,),
        ).fetchone()[0]
        _claims(conn, project, album)
        _favourites(conn, other, every=2)
    analyse(conn, 'photos', 'claims', 'entities', 'entity_state', 'photo_state', 'membership_state')
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 1000',
            (project,),
        )
    ]
    op = conn.execute(
        "SELECT op_id FROM claims WHERE project_id = %s AND kind = 'favourite_set' "
        'ORDER BY claim_id LIMIT 1',
        (project,),
    ).fetchone()[0]
    return Gallery(project, album, keys, op)


def gallery_recipe(conn: Any) -> dict[str, Any]:
    """The recipe body of :data:`GALLERY_SEED`: the handle of :func:`seed_gallery`'s result."""
    gallery = seed_gallery(conn)
    return {
        'project': str(gallery.project),
        'album': gallery.album,
        'photo_keys': gallery.photo_keys,
        'op': str(gallery.op),
    }


GALLERY_SEED = Seed(gallery_recipe)
"""The one seed of the gallery library: a module that adds rows of its own declares
``Seed(_extras, on=GALLERY_SEED)``, one that adds none sets ``PG_SEED = GALLERY_SEED``."""


def gallery_from_handle(handle: Mapping[str, Any]) -> Gallery:
    return Gallery(
        uuid.UUID(handle['project']),
        handle['album'],
        list(handle['photo_keys']),
        uuid.UUID(handle['op']),
    )


# --- small libraries the act tests write through the services --------------------------------------


def library_project(pg: Any, slug: str) -> uuid.UUID:
    """A project of kind ``library``, written as the superuser."""
    import psycopg
    from _config_fixtures import make_project

    project = make_project(pg, f'{slug}-{uuid.uuid4().hex[:6]}')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
    return project


async def library_photos(project: uuid.UUID, n: int) -> list[int]:
    """``n`` photos inserted through ``insert_photos``: the hook gives each its ``photo_state`` row."""
    import os

    from src.db.repos.photos import NewPhoto, insert_photos
    from src.db.session import async_session_factory, project_tx

    new = [
        NewPhoto(
            uuid.uuid4().hex,
            os.urandom(16),
            os.urandom(32),
            f'source/p/{i}.jpg',
            10,
            4,
            3,
            1,
            'gpu',
            'upload',
        )
        for i in range(n)
    ]
    async with async_session_factory()() as session, project_tx(session, project):
        stored = await insert_photos(session, project, new)
    return sorted(stored.values())


def photo_draft(kind: Any, photo_key: int, op_id: str, payload: Any) -> Any:
    from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
    from src.domain.claims import ClaimDraft, Subject

    subject_kind = (
        SubjectKind.MEDIA
        if kind in (ClaimKind.CAPTURE_CORRECTED, ClaimKind.TEXT_SET)
        else SubjectKind.PHOTO
    )
    return ClaimDraft(
        ActorKind.HUMAN, 'api', op_id, kind, Subject(subject_kind, photo_key=photo_key), payload
    )


def builder_for(kind: Any, payload: Any) -> Any:
    """A ``GalleryBuilderFor`` that makes one claim of ``kind`` per photo the act sees."""

    async def make(_session: Any, op_id: str) -> Any:
        return lambda seen: [photo_draft(kind, k, op_id, payload) for k in sorted(seen.photos)]

    return make


TIMELINE_NOW = (
    'SELECT bucket, vis, sum(n)::bigint FROM sum_timeline_now WHERE project_id = %s '
    'GROUP BY bucket, vis HAVING sum(n) <> 0 ORDER BY bucket, vis'
)


def timeline_of_rows(conn: Any, project: uuid.UUID) -> list[tuple[Any, ...]]:
    """The month counts recomputed from ``photo_state`` itself, with the one visibility rule."""
    from src.domain.library_visibility import VISIBILITY_SQL

    return conn.execute(
        "SELECT COALESCE(date_trunc('month', taken_local)::date, DATE '0001-01-01') AS bucket, "
        f'{VISIBILITY_SQL} AS vis, count(*)::bigint FROM photo_state WHERE project_id = %s '
        'GROUP BY 1, 2 ORDER BY 1, 2',
        (project,),
    ).fetchall()
