"""Stored memories written straight into the eight-photo library of ``_exclusion_worlds`` (database tier), for
the tests of the daily pick and the today card: a memory is an entity, its state, its details with the terms of
its score, its member photos and the folded membership the eligibility probe reads. The build is not run, so a
test says exactly which kind, period, photos and score each memory has."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg


# the library tier's worlds live in tests/library
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'library'))

from _exclusion_worlds import _analyser  # path set on the line above

from src.schemas.curation.memories_profile import MemoriesProfileBody, Surfacing
from src.services.library.memories import builder


if TYPE_CHECKING:
    import datetime as dt

    import pytest

TERMS = {
    'size': 2.0,
    'people': 0.0,
    'novelty': 0.0,
    'occasion': 0.0,
    'quality': 0.5,
    'anniversary': 0.0,
    'recently_shown': 0.0,
    'show_less': 0.0,
}


def pick_profile(monkeypatch: pytest.MonkeyPatch, max_overlap: float = 1.0) -> None:
    """The default profile with the overlap rule set aside (eight photos are all every memory can share)."""
    body = MemoriesProfileBody(surfacing=Surfacing(max_overlap=max_overlap))

    async def load(*_a: Any, **_k: Any) -> MemoriesProfileBody:
        return body

    monkeypatch.setattr(builder, 'load_profile', load)


def seed_memory(
    world: dict[str, Any],
    kind: str,
    start: dt.date,
    end: dt.date,
    photos: list[int],
    *,
    terms: dict[str, float] | None = None,
    state: str = 'suggested',
    stage: str = 'ready',
    built_at: str = '2020-01-01T03:00:00+00:00',
    subject: str | None = None,
    added: list[int] | None = None,
) -> tuple[int, str]:
    """One stored memory with these member ``photos`` (photo keys) and these ``added`` ones (members the
    person added, source ``human``); its entity key and wire id (hex)."""
    pg, project = world['pg'], world['project']
    analyser = _analyser(pg, 'face_grouping')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key, entity_id = conn.execute(
            "INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, 'memory', %s) "
            'RETURNING entity_key, entity_id',
            (project, analyser),
        ).fetchall()[0]
        conn.execute(
            'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
            "VALUES (%s, %s, 'memory', %s, %s, 0, now())",
            (key, project, f'{kind} {start}', state),
        )
        reasons = {'subject': subject or f'{kind}:{key}', 'items': []}
        conn.execute(
            'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
            'title_source, reasons, generator_version, analyser_id, stage, built_at, score_terms) '
            "VALUES (%s, %s, %s, %s, %s, 1.0, 'template', %s, 'memories/1', %s, %s, %s, %s)",
            (
                key,
                project,
                kind,
                start,
                end,
                json.dumps(reasons),
                analyser,
                stage,
                built_at,
                json.dumps(terms or TERMS),
            ),
        )
        for i, photo in enumerate(photos):
            conn.execute(
                'INSERT INTO memory_member_details (entity_key, project_id, photo_key, chapter_idx, '
                "position, role, reasons) VALUES (%s, %s, %s, 0, %s, 'member', '[]')",
                (key, project, photo, i),
            )
            conn.execute(
                'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
                "VALUES (%s, %s, 'photo', %s, 'machine')",
                (key, project, photo),
            )
        for photo in added or []:
            conn.execute(
                'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
                "VALUES (%s, %s, 'photo', %s, 'human')",
                (key, project, photo),
            )
    return int(key), entity_id.hex


def surfaced_rows(world: dict[str, Any]) -> list[tuple[dt.date, int, int, str, int | None]]:
    """``(day, entity_key, slot, reason, years)`` of every row of ``memory_surfaced``, by day then slot."""
    with psycopg.connect(world['pg'].conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            'SELECT surfaced_on, entity_key, slot, reason, years FROM memory_surfaced '
            'WHERE project_id = %s ORDER BY surfaced_on, slot',
            (world['project'],),
        ).fetchall()
