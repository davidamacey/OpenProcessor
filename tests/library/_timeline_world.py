"""A library with one machine memory for the timeline route tests (database tier; the memory entities
are the memories lane's, so this seeds them with SQL).

The memory holds the given photos in two chapters, the first two photos "Arrival" and the rest "Beach",
every photo with a ``photo_state`` row and search words (so an exclusion text rule can cover it).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from _exclusion_worlds import _shown

from src.db.session import async_session_factory
from src.schemas.curation.library_curate import ExclusionRuleCreate
from src.services.library import exclusions


if TYPE_CHECKING:
    from db._library_people_seed import PeopleWorld

FIRST_CHAPTER = 2


def wire_id(w: PeopleWorld, photo: int) -> str:
    return str(
        w.sql("SELECT encode(uuid_send(image_id), 'hex') FROM photos WHERE photo_key = %s", photo)[
            0
        ][0]
    )


def make_memory(w: PeopleWorld, photos: list[int], *, name: str = 'Summer in June') -> str:
    """The wire id of a new memory holding ``photos`` in order."""
    w.sql(
        'INSERT INTO analysers (kind, name, version, config_sha256) '
        "VALUES ('memories', 'timeline-test', '1', repeat('a', 64)) ON CONFLICT DO NOTHING"
    )
    analyser = w.sql("SELECT analyser_id FROM analysers WHERE name = 'timeline-test'")[0][0]
    entity, memory_id = w.sql(
        "INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, 'memory', %s) "
        'RETURNING entity_key, entity_id',
        w.project, analyser,
    )[0]  # fmt: skip
    w.sql(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'memory', %s, 'suggested', 1, now())",
        entity, w.project, name,
    )  # fmt: skip
    w.sql(
        'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
        "title_source, subtitle, reasons, generator_version, analyser_id) VALUES (%s, %s, 'period', "
        "'2019-06-01', '2019-06-08', 1.0, 'template', '8 days', '[]', 'test', %s)",
        entity, w.project, analyser,
    )  # fmt: skip
    for idx, title in enumerate(('Arrival', 'Beach')):
        w.sql(
            'INSERT INTO memory_chapters (entity_key, project_id, idx, title) VALUES (%s, %s, %s, %s)',
            entity, w.project, idx, title,
        )  # fmt: skip
    for position, photo in enumerate(photos):
        _shown(w, photo, f'holiday photo{photo}')
        w.sql(
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
            "VALUES (%s, %s, 'photo', %s, 'machine')",
            entity, w.project, photo,
        )  # fmt: skip
        w.sql(
            'INSERT INTO memory_member_details (entity_key, project_id, photo_key, chapter_idx, '
            "position, role, reasons) VALUES (%s, %s, %s, %s, %s, 'member', '[]')",
            entity, w.project, photo, 0 if position < FIRST_CHAPTER else 1, position,
        )  # fmt: skip
    # A memory may hold a photo that is dated and whose faces are detected and grouped.
    w.sql(
        "UPDATE photo_state SET taken_local = TIMESTAMP '2019-06-01 12:00' + photo_key * "
        "INTERVAL '1 minute' WHERE photo_key = ANY(%s)",
        photos,
    )
    for kind in ('face_detector', 'face_grouping'):
        w.sql(
            'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
            "SELECT photo_key, project_id, %s, %s, 'done' FROM photos WHERE photo_key = ANY(%s) "
            "ON CONFLICT DO NOTHING",
            kind, analyser, photos,
        )  # fmt: skip
        w.sql(
            "UPDATE analysis_ledger SET state = 'done' WHERE photo_key = ANY(%s) AND kind = %s",
            photos, kind,
        )  # fmt: skip
    return str(memory_id)


def hide_words(w: PeopleWorld, words: str) -> None:
    """A hide-level text rule: every photo whose search words hold ``words`` leaves created outputs."""
    request = ExclusionRuleCreate.model_validate(
        {'subject_kind': 'text', 'subject': {'text': words}, 'level': 'hide'}
    )

    async def create() -> Any:
        async with async_session_factory()() as session:
            return await exclusions.create_rule(session, w.project, request)

    with w.bound():
        asyncio.run(create())
