"""``GET {L}/memories`` and ``GET {L}/memories/{memory_id}``: the memories list and one memory.

Nothing a memory shows is trusted from the build. Every read applies the eligibility rules as they stand
now (:func:`~src.services.library.memories.eligibility.eligibility`) to the memory's photos, in the
statement that reads them, so a rule added after the build, a photo trashed or hidden since, or a person
excluded since leaves a memory at once; a memory left with no eligible photo is not listed and answers
404. The count, the cover and every photo come from those eligible photos, and ``total`` counts only the
memories that have one (a count never reveals a memory the list does not show). The list sets ``seen_at`` on
the memories it serves (``is_new`` is what it was before); ``meanings`` of one memory are what its first
photos match, ``[]`` while meanings are off.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

from src.config.project_context import project_api_base
from src.db.repos import (
    entity_words as words,
    library_memory_reads as eligible_reads,
    library_memory_views as views,
    library_memory_writes as writes,
    photo_reads,
)
from src.db.session import project_tx
from src.domain.memory_stage import READY
from src.schemas.curation.library_create import (
    Memories,
    MemoriesQuery,
    Memory,
    MemoryCard,
    MemoryChapter,
    MemoryKindCount,
    MemoryPhoto,
    ReasonItem,
)
from src.services.curation.image_facts import thumbnail_url
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import query, settings as library_settings
from src.services.library.meanings import answers as meaning_answers
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.facts import period_facts
from src.services.library.tiles import keyed_tiles_for
from src.services.rejections import rejection


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

SORT_ID = 'memories'
MAX_DETAIL_PHOTOS = 500
"""The photos one memory answer holds: the generator's choice is at most 200, and a person adds a few."""


def _after(cursor: str | None) -> tuple[dt.date, int] | None:
    if cursor is None:
        return None
    start, key = decode_cursor(cursor, sort_id=SORT_ID)
    try:
        return dt.date.fromisoformat(str(start)), int(key)
    except (TypeError, ValueError) as exc:
        msg = 'cursor is not one this route served'
        raise CursorError(msg) from exc


def _items(raw: Any) -> list[ReasonItem]:
    items = raw.get('items', []) if isinstance(raw, dict) else []
    return [ReasonItem(label=str(i['label']), value=str(i['value'])) for i in items]


def memory_card(
    row: views.MemoryRow, n: int, cover_image_id: str, surfaced: ReasonItem | None = None
) -> MemoryCard:
    """The card of a memory with its eligible photo count and cover; ``surfaced`` is why it is shown today."""
    return MemoryCard.model_validate(
        {
            'memory_id': str(row.entity_id),
            'kind': row.kind,
            'title': row.name or '',
            'subtitle': row.description or row.subtitle,
            'cover_url': thumbnail_url(project_api_base(), cover_image_id),
            'period_start': row.period_start.isoformat(),
            'period_end': row.period_end.isoformat(),
            'photo_count': n,
            'state': row.state,
            'is_new': row.seen_at is None,
            'mood': row.mood,
            'stage': row.stage,
            'n_new_photos': row.n_new_photos,
            'surfaced': None if surfaced is None else surfaced.model_dump(),
        }
    )


KIND_LABELS: dict[str, dict[str, str]] = {
    'en': {
        'calendar': 'Calendar',
        'birthday': 'Birthdays',
        'holiday': 'Holidays',
        'trip': 'Trips',
        'event': 'Events',
        'on_this_day': 'On this day',
        'person': 'People',
        'theme': 'Themes',
        'period': 'Months and years',
        'prompt': 'Your own',
        'rediscover': 'Rediscovered',
        'tradition': 'Traditions',
    },
}
"""The served label of each memory kind in the library's language (the languages of
``settings.TITLE_LANGUAGES``)."""


def kinds_of(counts: dict[str, int], language: str) -> list[MemoryKindCount]:
    """The kinds the person has, in the order of :data:`KIND_LABELS`, each with its label and count."""
    labels = KIND_LABELS[language]
    return [
        MemoryKindCount.model_validate({'kind': kind, 'label': label, 'count': counts[kind]})
        for kind, label in labels.items()
        if counts.get(kind)
    ]


async def list_memories(session: AsyncSession, project: uuid.UUID, q: MemoriesQuery) -> Memories:
    """One page of memories, newest period first, each with the count and cover of its eligible photos.

    Raises:
        CursorError: a foreign or malformed cursor (400).
    """
    after = _after(q.cursor)
    stage = q.stage or READY
    e = await eligibility(session, project)
    async with project_tx(session, project):
        rows = await views.list_page(
            session,
            project,
            state=q.state,
            kind=q.kind,
            stage=stage,
            after=after,
            limit=q.limit + 1,
        )
        page = rows[: q.limit]
        keys = [r.entity_key for r in page]
        counts = await eligible_reads.eligible_counts(session, project, keys, e.where, e.params)
        covers = await views.eligible_covers(session, project, keys, e.where, e.params)
        ids = await photo_reads.pin_image_ids(session, list(covers.values()))
        total, capped = await views.total(
            session,
            project,
            state=q.state,
            kind=q.kind,
            stage=stage,
            where=e.where,
            params=e.params,
        )
        by_kind = await views.kind_counts(
            session, project, state=q.state, stage=stage, where=e.where, params=e.params
        )
        language = (await library_settings.read_values(session, project)).language
        shown = [r for r in page if counts.get(r.entity_key) and covers.get(r.entity_key) in ids]
        cards = [memory_card(r, counts[r.entity_key], ids[covers[r.entity_key]]) for r in shown]
        await writes.mark_seen(
            session, project, [r.entity_key for r in shown], dt.datetime.now(dt.UTC)
        )
    last = page[-1] if len(rows) > q.limit and page else None
    return Memories(
        memories=cards,
        next_cursor=(
            None
            if last is None
            else encode_cursor(SORT_ID, [last.period_start.isoformat(), last.entity_key])
        ),
        total=total,
        total_capped=capped,
        kinds=kinds_of(by_kind, language),
    )


def not_found(memory_id: str) -> Exception:
    """The 404 of a memory that is unknown, another library's or has no photo to show."""
    return rejection(404, 'not_found', f'no memory {memory_id} with photos to show in this library')


async def get_memory(session: AsyncSession, project: uuid.UUID, memory_id: str) -> Memory:
    """One memory with its chapters and photos.

    Raises:
        RequestRejectedError: 404 ``not_found`` for an unknown id, another library's, or a memory with
            no eligible photo left.
    """
    try:
        wanted = uuid.UUID(memory_id)
    except ValueError as exc:
        raise not_found(memory_id) from exc
    e = await eligibility(session, project)
    async with project_tx(session, project):
        row = await views.memory_row(session, project, wanted)
        if row is None:
            raise not_found(memory_id)
        members = await views.member_page(
            session, project, row.entity_key, e.where, e.params, MAX_DETAIL_PHOTOS
        )
        if not members:
            raise not_found(memory_id)
        stored = await views.chapters(session, row.entity_key)
        scope = await query.library_scope(session, project, positions=False)
        tiles = dict(await keyed_tiles_for(session, scope, [m.photo_key for m in members]))
        counts = await eligible_reads.eligible_counts(
            session, project, [row.entity_key], e.where, e.params
        )
        covers = await views.eligible_covers(session, project, [row.entity_key], e.where, e.params)
        cover_ids = await photo_reads.pin_image_ids(session, list(covers.values()))
        note = (await words.notes_of(session, [row.entity_key]))[row.entity_key].note
        facts = await period_facts(session, project, row.kind, row.period_start, row.period_end, e)
    meanings = await meaning_answers.of_photos(session, project, [m.photo_key for m in members])
    by_chapter: dict[int, list[MemoryPhoto]] = {c.idx: [] for c in stored}
    last = max(by_chapter, default=0)
    for m in members:
        tile = tiles.get(m.photo_key)
        if tile is None:
            continue
        idx = m.chapter_idx if m.chapter_idx in by_chapter else last
        by_chapter.setdefault(idx, []).append(
            MemoryPhoto(
                **tile.model_dump(),
                role=m.role or 'member',
                caption=m.caption,
                reasons=_items({'items': m.reasons or []}),
            )
        )
    titles = {c.idx: c for c in stored}
    chapters = [
        MemoryChapter(
            idx=idx,
            title=titles[idx].title if idx in titles else '',
            caption=titles[idx].caption if idx in titles else None,
            photos=photos,
        )
        for idx, photos in sorted(by_chapter.items())
        if photos
    ]
    card = memory_card(row, counts[row.entity_key], cover_ids[covers[row.entity_key]])
    return Memory.model_validate(
        {
            **card.model_dump(),
            'chapters': [c.model_dump() for c in chapters],
            'title_source': row.title_source,
            'reasons': [i.model_dump() for i in _items(row.reasons)],
            'meanings': [m.model_dump() for m in meanings],
            'revision': row.revision,
            'note': note,
            'facts': [f.model_dump() for f in facts],
            'score_terms': row.score_terms,
        }
    )
