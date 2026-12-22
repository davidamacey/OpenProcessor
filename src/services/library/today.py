"""``GET {L}/today`` and ``POST {L}/memories/{memory_id}/opened``: the person's day.

The answer is the day's picks (the library's day; before the night's pick has run, the day before's; never an
older day's), the featured photos from earlier years, whose birthday it is, at most two albums the calendar
suggests, and the newest memory still collecting. Nothing is trusted from when it was picked: each pick is
built as a card by keys through the one eligibility function, so a memory that was dismissed or deleted since,
or whose photos a rule hides now, is left out, and the featured photos, the birthdays and the albums apply
the rules in their own reads. The read writes nothing (the list of memories marks ``seen_at``; this does
not).
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Final

from src.db.repos import (
    library_memory_reads as eligible_reads,
    library_memory_views as views,
    memory_surfaced as repo,
    photo_reads,
)
from src.db.session import project_tx
from src.domain.memory_stage import DRAFT
from src.domain.memory_words import SURFACED_LABEL, birthday_label, reason_sentence
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_create import ReasonItem
from src.schemas.curation.library_organise import PageQuery
from src.schemas.curation.library_today import MAX_TODAY_ALBUMS, Today, TodayBirthday, TodayMemory
from src.services.library import settings as library_settings
from src.services.library.calendar import albums
from src.services.library.memories import detail, featured
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.shown_titles import shown_titles
from src.services.library.people.birthdays import todays_birthdays
from src.services.library.people.listing import person_wire
from src.services.privacy.cover_redaction import covers_by_key


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_create import MemoryCard
    from src.services.library.memories.eligibility import Eligibility

DRAFTS_LOOKED_AT: Final = 5
"""The newest drafts read to find one with a photo to show."""


async def _cards(
    session: AsyncSession,
    project: uuid.UUID,
    e: Eligibility,
    rows: list[views.MemoryRow],
    surfaced: dict[int, ReasonItem],
) -> dict[int, MemoryCard]:
    """The card of each memory of ``rows`` that has an eligible photo and a cover now (by keys: one read of
    the counts, one of the covers, one of the cover photos' ids)."""
    keys = [r.entity_key for r in rows]
    counts = await eligible_reads.eligible_counts(session, project, keys, e.member_where, e.params)
    covers = await views.eligible_covers(session, project, keys, e.member_where, e.params)
    ids = await photo_reads.pin_pictures(session, list(covers.values()))
    redactions = await covers_by_key(session, project, list(covers.values()))
    titles = await shown_titles(session, project)
    return {
        r.entity_key: detail.memory_card(
            r,
            titles,
            counts[r.entity_key],
            ids[covers[r.entity_key]],
            redactions[covers[r.entity_key]],
            surfaced.get(r.entity_key),
        )
        for r in rows
        if counts.get(r.entity_key) and covers.get(r.entity_key) in ids
    }


async def get_today(session: AsyncSession, project: uuid.UUID) -> Today:
    """The person's day: the picks, the featured photos, the birthdays, up to two albums, the newest draft."""
    strip = await featured.get_featured(session, project)
    moment = await library_settings.local_moment(session, project)
    day, language = moment.day, moment.values.language
    e = await eligibility(session, project)
    async with project_tx(session, project):
        found = await repo.picks_of_days(session, project, [day, day - dt.timedelta(days=1)])
        served = [p for p in found if p.surfaced_on == found[0].surfaced_on]
        picked = {
            r.entity_key: r
            for r in await views.rows_by_keys(session, project, [p.entity_key for p in served])
            if r.state != 'dismissed'
        }
        served = [p for p in served if p.entity_key in picked]
        drafts = await views.list_page(
            session,
            project,
            state=None,
            kind=None,
            stage=DRAFT,
            after=None,
            limit=DRAFTS_LOOKED_AT,
            excluded=e.excluded_persons,
        )
        collecting = [d for d in drafts if d.state != 'dismissed']
        sentences = {
            p.entity_key: reason_sentence(language, p.reason, picked[p.entity_key].kind, p.years)
            for p in served
        }
        surfaced = {
            key: ReasonItem(label=SURFACED_LABEL[language], value=value)
            for key, value in sentences.items()
        }
        cards = await _cards(
            session, project, e, [*(picked[p.entity_key] for p in served), *collecting], surfaced
        )
        birthdays = await todays_birthdays(session, project, day)
    memories = [
        TodayMemory(
            memory=cards[p.entity_key],
            reason_kind=p.reason,
            reason=sentences[p.entity_key],
            years=p.years,
        )
        for p in served
        if p.entity_key in cards
    ]
    newest = next((cards[d.entity_key] for d in collecting if d.entity_key in cards), None)
    suggested = await albums.list_calendar_albums(
        session, project, PageQuery(limit=MAX_TODAY_ALBUMS)
    )
    return Today(
        day=day,
        memories=memories,
        featured=strip.photos,
        birthdays=[
            TodayBirthday(
                person_id=person_wire(b.person_id),
                name=b.name,
                turns=b.turns,
                label=birthday_label(language, b.name, b.turns),
            )
            for b in birthdays
        ],
        album_suggestions=suggested.albums[:MAX_TODAY_ALBUMS],
        collecting=newest,
    )


async def mark_opened(session: AsyncSession, project: uuid.UUID, memory_id: str) -> None:
    """Record that the person opened the memory shown today; nothing is written for a memory that was not
    picked for today, or was opened already.

    Raises:
        RequestRejectedError: 404 ``not_found`` for an id that is not a memory id.
    """
    wanted = parse_dashed(memory_id)
    if wanted is None:
        raise detail.not_found(memory_id)
    day = await library_settings.local_today(session, project)
    async with project_tx(session, project):
        await repo.mark_opened(session, project, wanted, day, dt.datetime.now(dt.UTC))
