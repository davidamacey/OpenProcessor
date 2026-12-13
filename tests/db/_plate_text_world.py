"""Shared setup of the database tests of plate text: a project whose active region profile marks
its regions as such text, a policy writer, a one-item photo, and a library that holds a marker in every
sink the purge reaches, and a whole-photo copy-text line on a plate box that it must leave. Synthetic data only."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, NamedTuple

import psycopg
import pytest
from _storage_seed import analyser, detection, item, photo
from sqlalchemy import text

from src.db.repos import config as config_repo
from src.db.repos.claims import append_claims
from src.db.repos.privacy_policies import put_policy, read_policy
from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import BoxCreated, BoxMoved, BoxTextSet
from src.domain.claims import ClaimDraft, Subject
from src.domain.privacy_display import PrivacyValues
from src.domain.region_text import lookalike_key
from src.services.record.apply import apply
from src.services.record.context import fold_context


class Marks(NamedTuple):
    """The markers of one world, all starting with its stem: a scan for the stem finds every one."""

    stem: str
    read: str
    drawn: str
    typed: str
    line: str
    undone: str
    voted: str
    routed: str
    failed: str
    searched: str


def marks(project: uuid.UUID) -> Marks:
    """The markers of the project's world. The stem is ``ZZ`` and six hex digits of the project id, so
    no other test's rows (the database is shared, and a scan reads every project) ever hold it; a
    marker stays within the reading profile's charset and length (``[A-Z0-9]``, at most 10)."""
    stem = f'ZZ{project.hex[:6].upper()}'
    return Marks(stem, *(f'{stem}{n}' for n in '123456789'))


ITEM_BOX = (0.1, 0.1, 0.9, 0.9)
MACHINE = (0.2, 0.2, 0.4, 0.4)
DRAWN_AT = (0.6, 0.6, 0.8, 0.8)
DRAWN_MOVED = (0.5, 0.5, 0.7, 0.7)
TYPED_AT = (0.6, 0.1, 0.8, 0.3)
LINE_BOX = [0.22, 0.22, 0.38, 0.30]


@pytest.fixture
def marked_profile(world: uuid.UUID) -> None:
    async def activate() -> None:
        async with async_session_factory()() as session, project_tx(session, world):
            doc = await config_repo.save_config(
                session,
                project_id=world,
                kind='region_profile',
                name='marked',
                body={
                    'plate_text': True,
                    'text_reader': 'ocr',
                    'text_uppercase': True,
                    'text_charset': '[A-Z0-9]',
                    'text_len_min': 2,
                    'text_len_max': 10,
                },
                expected_revision=None,
            )
            await config_repo.activate(
                session,
                project_id=world,
                axis='detection_profile',
                config_id=doc.id,
                revision=doc.revision,
                expected_active=None,
            )

    asyncio.run(activate())


def seed_item(pg_env: Any, world: uuid.UUID) -> tuple[uuid.UUID, int, int, int, int]:
    """``(project, item_key, detector, reader, photo_key)`` of one photo with one detected item."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        det = analyser(conn, name='primary')
        reader = analyser(conn, kind='text_reader', name='ocr')
        photo_key = photo(conn, world, 'p0')
        item_key = item(conn, world, photo_key, 'i0')
        detection(conn, world, photo_key, item_key, det)
    return world, item_key, det, reader, photo_key


async def set_mode(project: uuid.UUID, mode: str) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await put_policy(
            session,
            project,
            plate_mode=mode,
            raw_retention_days=None,
            actions=PrivacyValues(),
            expected_revision=0,
            by='test',
        )


async def to_off(project: uuid.UUID) -> None:
    """``raw`` (revision 1, from :func:`set_mode`) to ``off``: what a purge follows."""
    async with async_session_factory()() as session, project_tx(session, project):
        await put_policy(
            session,
            project,
            plate_mode='off',
            raw_retention_days=None,
            actions=PrivacyValues(),
            expected_revision=1,
            by='test',
        )


async def switch_mode(project: uuid.UUID, mode: str) -> None:
    """Set the library's mode from whatever its policy row is now."""
    async with async_session_factory()() as session, project_tx(session, project):
        row = await read_policy(session, project)
        await put_policy(
            session,
            project,
            plate_mode=mode,
            raw_retention_days=None,
            actions=PrivacyValues(),
            expected_revision=0 if row is None else row.revision,
            by='test',
        )


def claim(
    kind: ClaimKind,
    photo_key: int,
    crop: str,
    box_id: str,
    box: Any,
    payload: Any,
    op: str | None = None,
) -> Any:
    subject = Subject(
        SubjectKind.BOX, photo_key=photo_key, crop_id=crop, box_id=box_id, bbox=box, frame=1
    )
    return ClaimDraft(ActorKind.HUMAN, 'person', op, kind, subject, payload)


async def plant_undone_typing(project: uuid.UUID, photo_key: int, item_key: int, crop: str) -> None:
    """A person types a reading on the drawn box (an operation of its own) and steps back over it:
    the typed claim and its withdraw both stay in the log, and the withdraw must survive a purge.
    The item is folded afterwards, as every write of a claim is: ``region_revision`` counts the claims
    of the box layer, so a stale fold would make the purge's refold look like it raised it."""
    typed = BoxTextSet(item_bbox=ITEM_BOX, text=marks(project).undone, region_seq=1)
    async with async_session_factory()() as session, project_tx(session, project):
        [typed_id] = await append_claims(
            session,
            project,
            [
                claim(
                    ClaimKind.BOX_TEXT_SET,
                    photo_key,
                    crop,
                    'b8',
                    DRAWN_MOVED,
                    typed,
                    str(uuid.uuid4()),
                )
            ],
        )
        await append_claims(session, project, [withdraw_claim(typed_id, op_id=str(uuid.uuid4()))])
        await apply(
            session, project, item_keys=[item_key], context=await fold_context(session, project)
        )


async def plant(
    project: uuid.UUID, photo_key: int, item_key: int, det: int, reader: int, crop: str
) -> None:
    """In ``raw``: a worker's reading of a machine box, a drawn box with text that is moved afterwards,
    and a typed reading of a drawn box."""
    own = marks(project)
    texts = [{'reader': 'ocr', 'analyser_id': reader, 'text': own.read, 'confidence': 0.9}]
    created = BoxCreated(
        item_bbox=ITEM_BOX, bbox=DRAWN_AT, state='accepted', text=own.drawn, region_seq=1
    )
    blank = BoxCreated(item_bbox=ITEM_BOX, bbox=TYPED_AT, state='accepted', region_seq=1)
    typed = BoxTextSet(item_bbox=ITEM_BOX, text=own.typed, region_seq=1)
    moved = BoxMoved(item_bbox=ITEM_BOX, bbox=DRAWN_MOVED, region_seq=1)
    async with async_session_factory()() as session, project_tx(session, project):
        prepared = await prepare_region_write(
            session, [RegionItemResult(item_key, det, [NewBox(MACHINE, 'accepted', texts=texts)])]
        )
        await apply(
            session,
            project,
            results=prepared.writes,
            item_keys=prepared.item_keys,
            context=await fold_context(session, project),
        )
        await append_claims(
            session,
            project,
            [
                claim(ClaimKind.BOX_CREATED, photo_key, crop, 'b8', DRAWN_AT, created),
                claim(ClaimKind.BOX_CREATED, photo_key, crop, 'b7', TYPED_AT, blank),
                claim(ClaimKind.BOX_TEXT_SET, photo_key, crop, 'b7', TYPED_AT, typed),
                claim(ClaimKind.BOX_MOVED, photo_key, crop, 'b8', DRAWN_AT, moved),
            ],
        )
        await apply(
            session, project, item_keys=[item_key], context=await fold_context(session, project)
        )


@pytest.fixture
def planted(pg_env: Any, world: uuid.UUID) -> tuple[uuid.UUID, int, uuid.UUID]:
    """A library with a marker in every sink, its mode at ``off``: ``(project, photo_key, the row of
    a running ``plate_text`` erasure job, which is the guard a purge chunk sets)``."""
    project, item_key, det, reader, photo_key = seed_item(pg_env, world)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        crop = conn.execute('SELECT crop_id FROM items WHERE item_key = %s', (item_key,)).fetchone()
        assert crop is not None
        conn.execute(
            'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
            'VALUES (%s, %s, %s, 0, %s, %s::real[])',
            (project, photo_key, reader, marks(project).line, LINE_BOX),
        )
        conn.execute(
            'INSERT INTO photo_search (photo_key, project_id, doc) '
            "VALUES (%s, %s, to_tsvector('simple', %s))",
            (photo_key, project, f'{marks(project).line} {marks(project).read}'),
        )
        row = conn.execute(
            'INSERT INTO erasure_jobs (project_id, subject_kind, state) '
            "VALUES (%s, 'plate_text', 'running') RETURNING id",
            (project,),
        ).fetchone()
        assert row is not None
    asyncio.run(set_mode(project, 'raw'))
    asyncio.run(plant(project, photo_key, item_key, det, reader, crop[0].hex))
    asyncio.run(plant_undone_typing(project, photo_key, item_key, crop[0].hex))
    asyncio.run(to_off(project))
    return project, photo_key, row[0]


SINKS = {
    'box_texts': "SELECT count(*) FROM box_texts WHERE text LIKE '%' || :m || '%'",
    'box_state': "SELECT count(*) FROM box_state WHERE text LIKE '%' || :m || '%' "
    "OR text_fold LIKE '%' || :m || '%'",
    'claims': "SELECT count(*) FROM claims WHERE payload::text LIKE '%' || :m || '%'",
    'photo_search': "SELECT count(*) FROM photo_search WHERE doc::text ~* (:m || '[1235-9]')",
    'search_copy': 'SELECT count(*) FROM txt.fragment_items(:k, 10)',
}
"""The sinks the purge reaches, each as a count of the rows that hold a plate marker of the stem (as the
application role sees them: the copy is read through its function, by the look-alike key the copy holds). The
copy-text line's own marker, the
fourth, is not plate text and is in :data:`COPY_TEXT`."""

COPY_TEXT = {
    'text_lines': "SELECT count(*) FROM text_lines WHERE text LIKE '%' || :m || '%'",
    'photo_search': "SELECT count(*) FROM photo_search WHERE doc::text ~* (:m || '4')",
}
"""Where the copy-text line (marker ``line``) lives: the whole-photo line and the word-search document. A
purge leaves both."""


async def _counts(project: uuid.UUID, queries: dict[str, str], marker: str) -> dict[str, int]:
    async with async_session_factory()() as session, project_tx(session, project):
        return {
            name: int(
                (
                    await session.execute(text(q), {'m': marker, 'k': lookalike_key(marker)})
                ).scalar_one()
            )
            for name, q in queries.items()
        }


async def holders(project: uuid.UUID) -> dict[str, int]:
    return await _counts(project, SINKS, marks(project).stem)


async def copy_text_held(project: uuid.UUID) -> dict[str, int]:
    """How many rows hold the copy-text line's marker, per place (:data:`COPY_TEXT`)."""
    return await _counts(project, COPY_TEXT, marks(project).stem)
