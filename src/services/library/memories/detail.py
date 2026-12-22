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
    memory_surfaced,
    phone_hints as drafts,
    photo_reads,
)
from src.db.session import project_tx
from src.domain.calendar_words import UTILITY_MARK
from src.domain.library_filter import LibraryFilterSpec
from src.domain.memory_stage import READY
from src.domain.memory_titles import load_templates, why_lines
from src.domain.memory_words import SURFACED_LABEL, reason_sentence
from src.domain.title_words import title_prefix_query
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_create import (
    Memories,
    MemoriesQuery,
    Memory,
    MemoryCard,
    MemoryChapter,
    MemoryKindCount,
    MemoryPhoto,
    ReasonItem,
    TitleDraftView,
)
from src.schemas.curation.library_today import MemoryCandidate, MemoryCandidates
from src.services.curation.image_facts import picture_thumbnail_url
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import event_places, query, settings as library_settings
from src.services.library.meanings import answers as meaning_answers
from src.services.library.memories.candidate_types import RECURRING_KINDS, midnight
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.facts import period_facts
from src.services.library.memories.served_about import about_facts
from src.services.library.memories.shown_titles import ShownTitles, shown_titles
from src.services.library.tiles import keyed_tiles_for
from src.services.library.video import list_moments, moments
from src.services.privacy.cover_redaction import covers_by_key, served
from src.services.rejections import rejection


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.photo_reads import PictureRef
    from src.services.privacy.redact_boxes import PhotoRedaction


SORT_ID = 'memories'
CANDIDATES_SORT_ID = 'memory_candidates'
PERIOD_POOL_KINDS = frozenset({'trip', 'event', 'calendar', 'holiday', 'birthday', 'period'})
"""The memory kinds whose photos are those taken in their own period."""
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


def memory_reasons(raw: Any, shown: int) -> list[ReasonItem]:
    """The reasons stored at the build, then the one count the memory holds now (the card's own): the
    build's count of photos it chose is not stored, as a photo taken out or hidden since would make it
    disagree with the tiles."""
    return [*_items(raw), ReasonItem(label='Photos in this memory', value=str(shown))]


def memory_card(
    row: views.MemoryRow,
    titles: ShownTitles,
    n: int,
    cover: PictureRef,
    redaction: PhotoRedaction,
    surfaced: ReasonItem | None = None,
) -> MemoryCard:
    """The card of a memory with its title as ``titles`` serves it, its eligible photo count and cover
    (``redaction``: what is drawn over it); ``surfaced`` is why it is shown today."""
    title = titles.title(row)
    return MemoryCard.model_validate(
        {
            'memory_id': str(row.entity_id),
            'kind': row.kind,
            'title': title,
            'subtitle': row.description or row.subtitle,
            'cover_url': picture_thumbnail_url(project_api_base(), cover),
            'period_start': row.period_start.isoformat(),
            'period_end': row.period_end.isoformat(),
            'photo_count': n,
            'state': row.state,
            'is_new': row.seen_at is None,
            'mood': row.mood,
            'stage': row.stage,
            'n_new_photos': row.n_new_photos,
            'recurring': row.kind in RECURRING_KINDS,
            'title_is_date': str(row.period_start.year) in title,
            'surfaced': None if surfaced is None else surfaced.model_dump(),
            **served(redaction),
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
        'group': 'Groups',
        'last_seen': 'Last time together',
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
    title_q = title_prefix_query(q.q)
    e = await eligibility(session, project)
    async with project_tx(session, project):
        titles = await shown_titles(session, project)
        rows = await views.list_page(
            session,
            project,
            state=q.state,
            kind=q.kind,
            stage=stage,
            after=after,
            limit=q.limit + 1,
            excluded=e.excluded_persons,
            title_q=title_q,
            typed_titles_only=not titles.as_stored,
        )
        page = rows[: q.limit]
        keys = [r.entity_key for r in page]
        counts = await eligible_reads.eligible_counts(
            session, project, keys, e.member_where, e.params
        )
        covers = await views.eligible_covers(session, project, keys, e.member_where, e.params)
        ids = await photo_reads.pin_pictures(session, list(covers.values()))
        redactions = await covers_by_key(session, project, list(covers.values()))
        total, capped = await views.total(
            session,
            project,
            state=q.state,
            kind=q.kind,
            stage=stage,
            where=e.member_where,
            params=e.params,
            excluded=e.excluded_persons,
            title_q=title_q,
            typed_titles_only=not titles.as_stored,
        )
        by_kind = await views.kind_counts(
            session,
            project,
            state=q.state,
            stage=stage,
            where=e.member_where,
            params=e.params,
            excluded=e.excluded_persons,
        )
        values = await library_settings.read_values(session, project)
        language = values.language
        shown = [r for r in page if counts.get(r.entity_key) and covers.get(r.entity_key) in ids]
        today = await memory_surfaced.picks_of_days(
            session, project, [library_settings.day_of(values)]
        )
        kinds = {r.entity_key: r.kind for r in shown}
        reasons = {
            p.entity_key: ReasonItem(
                label=SURFACED_LABEL[language],
                value=reason_sentence(language, p.reason, kinds[p.entity_key], p.years),
            )
            for p in today
            if p.entity_key in kinds
        }
        cards = [
            memory_card(
                r,
                titles,
                counts[r.entity_key],
                ids[covers[r.entity_key]],
                redactions[covers[r.entity_key]],
                reasons.get(r.entity_key),
            )
            for r in shown
        ]
        if q.mark_seen:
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
    wanted = parse_dashed(memory_id)
    if wanted is None:
        raise not_found(memory_id)
    e = await eligibility(session, project)
    async with project_tx(session, project):
        row = await views.memory_row(session, project, wanted, e.excluded_persons)
        if row is None:
            raise not_found(memory_id)
        members = await views.member_page(
            session, project, row.entity_key, e.member_where, e.params, MAX_DETAIL_PHOTOS
        )
        if not members:
            raise not_found(memory_id)
        stored = await views.chapters(session, row.entity_key)
        titles = await shown_titles(session, project)
        scope = await query.library_scope(session, project)
        tiles = dict(await keyed_tiles_for(session, scope, [m.photo_key for m in members]))
        picked = await list_moments.highlights(
            session, project, list_moments.video_keys_of(list(tiles.items()))
        )
        counts = await eligible_reads.eligible_counts(
            session, project, [row.entity_key], e.member_where, e.params
        )
        covers = await views.eligible_covers(
            session, project, [row.entity_key], e.member_where, e.params
        )
        cover_ids = await photo_reads.pin_pictures(session, list(covers.values()))
        redactions = await covers_by_key(session, project, list(covers.values()))
        note = (await words.notes_of(session, [row.entity_key]))[row.entity_key].note
        facts = await period_facts(session, project, row.kind, row.period_start, row.period_end, e)
        n_added = await views.added_count(session, project, row.entity_key, e.added_where, e.params)
        title_draft = await draft_view(session, project, row.entity_key, row.revision)
        language = (await library_settings.read_values(session, project)).language
        templates = load_templates(language)
        about = await about_facts(session, project, row.entity_key, language, templates)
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
                moment=moments.wire(picked[m.photo_key], tile.image_id)
                if m.photo_key in picked
                else None,
                role=m.role or 'member',
                caption=m.caption,
                reasons=_items({'items': m.reasons or []}),
            )
        )
    by_idx = {c.idx: c for c in stored}
    chapters = [
        MemoryChapter(
            idx=idx,
            title=titles.chapter(row, by_idx[idx].title, only=len(stored) == 1)
            if idx in by_idx
            else '',
            caption=by_idx[idx].caption if idx in by_idx else None,
            photos=photos,
        )
        for idx, photos in sorted(by_chapter.items())
        if photos
    ]
    card = memory_card(
        row,
        titles,
        counts[row.entity_key],
        cover_ids[covers[row.entity_key]],
        redactions[covers[row.entity_key]],
    )
    return Memory.model_validate(
        {
            **card.model_dump(),
            'chapters': [c.model_dump() for c in chapters],
            'title_source': row.title_source,
            'reasons': [i.model_dump() for i in memory_reasons(row.reasons, card.photo_count)],
            'meanings': [m.model_dump() for m in meanings],
            'revision': row.revision,
            'note': note,
            'facts': [f.model_dump() for f in facts],
            'n_added': n_added,
            'score_terms': row.score_terms,
            'title_draft': None if title_draft is None else title_draft.model_dump(),
            'about': [a.model_dump() for a in about],
            'why': why_lines(row.kind, _terms(row.reasons), templates),
        }
    )


def _terms(raw: Any) -> dict[str, float]:
    """The graph terms the build stored with the memory's reasons (none for a memory built before the graph)."""
    found = raw.get('terms') if isinstance(raw, dict) else None
    return found if isinstance(found, dict) else {}


async def readable_draft(
    session: AsyncSession, project: uuid.UUID, memory_key: int
) -> drafts.Draft | None:
    """The stored draft of a memory, ``None`` too while the policy was tightened and the titles not yet cut
    under it: a draft written before may name a town (the session is inside ``project_tx``)."""
    if not (await event_places.names_now(session, project)).stored_titles:
        return None
    return await drafts.draft_of(session, memory_key)


async def draft_view(
    session: AsyncSession, project: uuid.UUID, memory_key: int, revision: int
) -> TitleDraftView | None:
    """The draft the memory's detail serves: an offered draft only while it is of the memory's revision
    (the session is inside the project's ``project_tx``)."""
    found = await readable_draft(session, project, memory_key)
    if found is None or (found.state == 'offered' and found.facts_revision != revision):
        return None
    names = await drafts.device_names(
        session, [] if found.device_key is None else [found.device_key]
    )
    return TitleDraftView.model_validate(
        {
            'text': found.draft,
            'device': None if found.device_key is None else names.get(found.device_key),
            'state': found.state,
        }
    )


def _candidate_after(cursor: str | None) -> tuple[dt.datetime, int] | None:
    if cursor is None:
        return None
    taken, key = decode_cursor(cursor, sort_id=CANDIDATES_SORT_ID)
    try:
        return dt.datetime.fromisoformat(str(taken)), int(key)
    except (TypeError, ValueError) as exc:
        msg = 'cursor is not one this route served'
        raise CursorError(msg) from exc


async def _candidate_ranges(
    session: AsyncSession, project: uuid.UUID, row: views.MemoryRow
) -> list[tuple[dt.datetime, dt.datetime]]:
    """Where a memory's candidates are read: its own period when its photos are the ones of its period, else
    the days its members were taken on (a memory of this day, of a tradition or of rediscovered photos has no
    one period)."""
    if row.kind in PERIOD_POOL_KINDS:
        return [(midnight(row.period_start), midnight(row.period_end + dt.timedelta(days=1)))]
    return [
        (midnight(day), midnight(day + dt.timedelta(days=1)))
        for day in await views.member_days(session, project, row.entity_key)
    ]


async def candidates(
    session: AsyncSession, project: uuid.UUID, memory_id: str, cursor: str | None, limit: int
) -> MemoryCandidates:
    """One page of the photos a person could add to a memory: those of its own period (or of the days of its
    members, for a memory with no one period) that it does not hold and that pass the rule of an added photo
    (``Eligibility.where_added``), newest first. A utility photo is listed, with the served mark: a person
    may choose it. The library's views (the hide rules) come from the one list builder, like every photo list.

    Raises:
        RequestRejectedError: 404 ``not_found`` for an unknown id or another library's memory.
        CursorError: a cursor this list did not serve (400).
    """
    after = _candidate_after(cursor)
    wanted = parse_dashed(memory_id)
    if wanted is None:
        raise not_found(memory_id)
    e = await eligibility(session, project)
    async with project_tx(session, project):
        scope = await query.library_scope(session, project)
        built = query.build(scope, query.ListSpec(LibraryFilterSpec()), prefix='mc')
        row = await views.memory_row(session, project, wanted, e.excluded_persons)
        if row is None:
            raise not_found(memory_id)
        ranges = await _candidate_ranges(session, project, row)
        found = await views.candidate_page(
            session,
            project,
            row.entity_key,
            ranges,
            where=(*built.where, *e.where_added),
            utility=e.utility,
            params={**built.params, **e.params},
            after=after,
            limit=limit + 1,
        )
        page = found[:limit]
        tiles = await keyed_tiles_for(session, scope, [c.photo_key for c in page])
    marks = {c.photo_key: c.utility for c in page}
    last = page[-1] if len(found) > limit else None
    return MemoryCandidates(
        memory_id=str(wanted),
        photos=[
            MemoryCandidate(**tile.model_dump(), mark=UTILITY_MARK if marks[key] else None)
            for key, tile in tiles
        ],
        next_cursor=(
            None
            if last is None
            else encode_cursor(
                CANDIDATES_SORT_ID,
                [last.taken_local.isoformat(timespec='microseconds'), last.photo_key],
            )
        ),
    )
