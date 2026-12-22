"""The collections a typed search names: the events, trips, albums and memories whose title, description or note
match the words, each with its cover and what is drawn over that cover (the in-app display action of faces and
plates). Split out of :mod:`src.services.library.search` (the photo ranking and the suggestions)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.db.repos import (
    entity_words,
    library_event_reads,
    library_memory_reads as eligible_reads,
    library_memory_views as memory_views,
)
from src.db.repos.photo_reads import pin_pictures
from src.db.session import project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.domain.title_words import title_matches, without_excluded
from src.schemas.curation.library_today import CollectionHit
from src.services.curation.image_facts import picture_thumbnail_url
from src.services.library import event_lists, query, settings, timeline
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.shown_titles import shown_titles
from src.services.privacy.cover_redaction import cover_of, covers_by_key, served
from src.services.privacy.redact_boxes import PhotoRedaction


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

KIND_LABELS = {
    'en': {'event': 'Event', 'trip': 'Trip', 'album': 'Album', 'memory': 'Memory'},
}
"""The kind of a collection hit in the library's language (the languages of ``settings.TITLE_LANGUAGES``)."""


@dataclass(frozen=True)
class _Shown:
    """What a person may see of a collection: its title, how many photos and the cover."""

    title: str
    photo_count: int
    cover_url: str | None
    redaction: PhotoRedaction
    """What is drawn over the cover (the in-app display action of faces and plates)."""


async def _album_shown(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[entity_words.CollectionRow]
) -> dict[int, _Shown]:
    """The albums among ``rows`` that hold a photo the library's view keeps, with that count and the
    first photo by time as the cover (one statement by keys: the grid's own filter)."""
    if not rows:
        return {}
    f = LibraryFilterSpec()
    built = query.build(await timeline.scope_for(session, project_id, f), query.ListSpec(f))
    summaries = await library_event_reads.member_summaries(
        session, [r.entity_key for r in rows], built.where, built.params
    )
    covers = await pin_pictures(session, [s.cover_photo_key for s in summaries.values()])
    redactions = await covers_by_key(session, project_id, covers)
    base = project_api_base()
    shown: dict[int, _Shown] = {}
    for r in rows:
        if (summary := summaries.get(r.entity_key)) is None:
            continue
        cover = covers.get(summary.cover_photo_key) if summary.cover_photo_key is not None else None
        shown[r.entity_key] = _Shown(
            r.name or '',
            summary.n,
            None if cover is None else picture_thumbnail_url(base, cover),
            cover_of(redactions, summary.cover_photo_key),
        )
    return shown


async def _memory_shown(
    session: AsyncSession,
    project_id: uuid.UUID,
    rows: Sequence[entity_words.CollectionRow],
    words: str,
) -> dict[int, _Shown]:
    """The memories among ``rows`` that hold a photo a memory may show now (the eligibility of created
    outputs, as the memories list applies it) and whose served title, note or description still answers the
    typed ``words``. Opens its own transactions."""
    if not rows:
        return {}
    e = await eligibility(session, project_id)
    keys = [r.entity_key for r in rows]
    async with project_tx(session, project_id):
        counts = await eligible_reads.eligible_counts(
            session, project_id, keys, e.member_where, e.params
        )
        covers = await memory_views.eligible_covers(
            session, project_id, keys, e.member_where, e.params
        )
        pictures = await pin_pictures(session, list(covers.values()))
        redactions = await covers_by_key(session, project_id, list(covers.values()))
        stored = await memory_views.rows_by_keys(session, project_id, keys)
        titles = await shown_titles(session, project_id)
    base = project_api_base()
    served_titles = {m.entity_key: titles.title(m) for m in stored}
    # a hit by a stored title that may no longer be shown is one only if it matches without it
    named = {
        r.entity_key: title
        for r in rows
        if (title := served_titles.get(r.entity_key)) is not None
        and (title == r.name or r.snippet is not None or title_matches(words, title, limit=None))
    }
    return {
        r.entity_key: _Shown(
            named[r.entity_key],
            counts[r.entity_key],
            picture_thumbnail_url(base, pictures[covers[r.entity_key]]),
            redactions[covers[r.entity_key]],
        )
        for r in rows
        if counts.get(r.entity_key)
        and covers.get(r.entity_key) in pictures
        and r.entity_key in named
    }


async def collections_found(
    session: AsyncSession, project_id: uuid.UUID, words: str
) -> list[CollectionHit]:
    """The events, trips, albums and memories whose title, description or note match ``words``, newest
    change first, at most ten (statement N1), each only while it holds a photo the person may see: an
    event or trip as the events list counts it, an album as the grid does, a memory as the memories list
    does. A dismissed memory and a hidden album are never found. While stored titles wait to be rewritten
    under a tightened location policy, the excluded words are ignored: the statement matches the stored
    title, so a collection left out would say what it names. No query per collection: one read for
    the words, then one by keys for each kind. Call it outside ``project_tx``."""
    async with project_tx(session, project_id):
        if not (await shown_titles(session, project_id)).as_stored:
            words = without_excluded(words)
        if not words:
            return []
        rows = await entity_words.find_collections(session, project_id, words)
        if not rows:
            return []
        language = (await settings.read_values(session, project_id)).language
        of = {k: [r for r in rows if r.kind == k] for k in KIND_LABELS['en']}
        event_keys = [r.entity_key for k in ('event', 'trip') for r in of[k]]
        cards = await event_lists.cards_of(session, project_id, event_keys) if event_keys else {}
        albums = await _album_shown(session, project_id, of['album'])
    memories = await _memory_shown(session, project_id, of['memory'], words)
    shown = {
        **{
            k: _Shown(
                c.title,
                c.photo_count,
                c.cover_url,
                PhotoRedaction(tuple(c.redact), c.redact_pending),
            )
            for k, c in cards.items()
        },
        **albums,
        **memories,
    }
    labels = KIND_LABELS[language]
    return [
        CollectionHit(
            kind=r.kind,
            kind_label=labels[r.kind],
            collection_id=str(r.entity_id),
            title=shown[r.entity_key].title,
            snippet=(r.snippet or '').strip() or None,
            photo_count=shown[r.entity_key].photo_count,
            cover_url=shown[r.entity_key].cover_url,
            **served(shown[r.entity_key].redaction),
        )
        for r in rows
        if r.entity_key in shown
    ]
