"""The photos a print holds, in print order (``INTERFACE.md`` sections 3 facts 11 and 12, and 10).

A **memory** already holds its best photos: its eligible photos as :func:`get_memory` serves them, in its
chapters, are the book. An **album**, a **range of dates** and a **selection** run the memories' own
choice (:func:`~src.services.library.memories.shots.shots_of`, then
:func:`~src.domain.memory_selection.select`) at the capacity the layout gives, so a book of an album picks
as a memory picks. A memory with more photos than the capacity is treated like an album.

Two eligibility rules, as for memories (``eligibility.py``): the automatic choice of a book or a calendar
reads its pool under ``Eligibility.where`` (no utility photo, not too blurry, top of its stack); the pool of
prints, a collage and a contact sheet, which a person chose, reads ``Eligibility.where_added`` (the same
privacy tests, so an excluded person is in none, but a blurry photo or a screenshot stays). The choice runs
only when the pool is larger than the capacity, and always for a book, whose cover it also names.

The functions open their own transactions (``eligibility`` and ``get_memory`` must not run inside
``project_tx``): call them with a session that is not inside one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.db.repos import library_albums, library_memory_reads as reads, print_source_reads
from src.db.repos.photo_reads import pin_image_ids
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import project_tx
from src.domain import print_words
from src.domain.memory_scoring import UNMEASURED, sharpness_quality
from src.domain.memory_selection import Selection, Shot, select
from src.domain.print_watermark import watermark_pattern
from src.schemas.curation.library_organise import LibraryFilter, LibrarySelection
from src.services.library import albums, culling_profile, query
from src.services.library.annotations import selection_scope
from src.services.library.memories.builder import load_profile
from src.services.library.memories.candidate_types import MAX_POOL
from src.services.library.memories.detail import get_memory
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.shots import Pool, shots_of
from src.services.library.memory_subjects import photo_subjects


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.framing import PhotoSubject
    from src.schemas.curation.library_prints import PrintKind, PrintSource
    from src.schemas.curation.memories_profile import MemoriesProfileBody
    from src.services.library.memories.eligibility import Eligibility

CHUNK: Final = 2_000
"""Keys per eligibility statement."""
AUTOMATIC: Final = frozenset({'book', 'calendar'})
"""The kinds whose photos are the machine's choice; the others print what a person chose."""
REFUSAL_CODE: Final = 'print_source_too_large'
SHARPNESS_WEIGHT: Final = 0.5
"""A page shows a photo large, so grain and softness count more than they do in a slideshow: the choice adds
this share of a photo's stored sharpness to its quality, so the sharper of near-equal photos is printed."""
DIVERSITY: Final = 0.5
"""The weight of "unlike what is already chosen" in a printed choice. A memory's profile number (0.3) leans on
a separate look-alike thinning; a book has none, so this weight alone keeps two photos of one stack apart."""
EDGE_CUT_WEIGHT: Final = 0.3
"""A face the photo's own frame cuts is a flaw no crop mends, and a page shows it large: the choice takes this
off a photo's value, so a clean photo of near-equal quality is printed first and the cut one only when the
pool is short of clean ones. A guess, about the lean of the sharpness weight; the gate counts the pages
whose cut face is the original frame's."""


class PrintSourceTooLargeError(Exception):
    """The source holds more photos than the choice reads (:data:`MAX_POOL`): the caller serves the
    refusal ``print_source_too_large`` with :attr:`sentence`."""

    code = REFUSAL_CODE

    def __init__(self) -> None:
        self.sentence = print_words.source_too_large(MAX_POOL)
        super().__init__(self.sentence)


@dataclass(frozen=True)
class PrintPick:
    """One photo of a print: what the layout reads of it. ``caption`` is the memory's own caption for
    the photo (``None`` for any other source); the place and the day are :mod:`captions`' words."""

    photo_key: int
    image_id: str
    subject: PhotoSubject
    taken: dt.datetime
    chapter: int
    chapter_title: str
    caption: str | None
    cover: bool
    sharpness: float = UNMEASURED
    """The photo's stored sharpness quality (0 to 1; neutral when never measured): the layout gives a soft
    photo a small slot."""

    @property
    def width(self) -> int:
        return self.subject.width

    @property
    def height(self) -> int:
        return self.subject.height


@dataclass(frozen=True)
class _Row:
    photo_key: int
    taken: dt.datetime
    chapter: int = 0
    title: str = ''
    caption: str | None = None
    cover: bool = False


def rule_of(e: Eligibility, kind: PrintKind) -> Sequence[str]:
    """The conjuncts that make a photo eligible for a print of ``kind`` (fact 12)."""
    return e.where if kind in AUTOMATIC else e.where_added


async def _eligible_keys(
    session: AsyncSession,
    project: uuid.UUID,
    keys: Sequence[int],
    e: Eligibility,
    kind: PrintKind,
) -> list[int]:
    """``keys`` that pass the rule of ``kind`` now, in their order."""
    rule = rule_of(e, kind)
    passed: set[int] = set()
    for start in range(0, len(keys), CHUNK):
        part = keys[start : start + CHUNK]
        passed |= await reads.eligible_among(session, project, part, rule, e.params)
    return [k for k in keys if k in passed]


async def _unmarked(session: AsyncSession, project: uuid.UUID, keys: Sequence[int]) -> list[int]:
    """``keys`` without the photos whose stored text names a stock agency (a watermarked preview): the
    machine's choice never prints one. The session is inside ``project_tx``."""
    marked = await print_source_reads.watermarked_among(session, project, keys, watermark_pattern())
    return [k for k in keys if k not in marked]


async def _resolved_keys(
    session: AsyncSession, project: uuid.UUID, selection: LibrarySelection
) -> list[int]:
    """The photos of a selection through the one query builder, at most :data:`MAX_POOL`."""
    scope = await selection_scope(session, project, selection)
    found: set[int] = set()
    async for chunk in query.resolve_selection(session, scope, selection):
        found.update(chunk.photo_keys)
        if len(found) > MAX_POOL:
            raise PrintSourceTooLargeError
    return sorted(found)


def selection_of(source: PrintSource, project: uuid.UUID) -> LibrarySelection | None:
    """The selection a range, a selection or the Favourites album stands for; ``None`` for a memory and
    for a stored album."""
    if source.range is not None:
        return LibrarySelection(
            filter=LibraryFilter(taken_from=source.range.start, taken_to=source.range.end)
        )
    if source.selection is not None:
        return source.selection
    if source.album_id is not None and albums.is_favourites(project, source.album_id):
        return LibrarySelection(filter=LibraryFilter(visibility='favourites'))
    return None


async def _album_keys(session: AsyncSession, project: uuid.UUID, album_id: str) -> list[int]:
    """The members of a stored album in the person's order."""
    row = await albums.album_row(session, project, album_id)
    members = await library_albums.members_in_order(session, row.entity_key)
    if len(members) > MAX_POOL:
        raise PrintSourceTooLargeError
    return [photo for photo, _position in members]


async def source_keys(
    session: AsyncSession, project: uuid.UUID, source: PrintSource
) -> tuple[list[int], bool]:
    """The photos of an album, a range or a selection before any eligibility test, and whether their
    order is the person's own (an album's). The session is inside ``project_tx``."""
    selection = selection_of(source, project)
    if selection is not None:
        return await _resolved_keys(session, project, selection), False
    if source.album_id is None:
        msg = 'a memory is read through get_memory'
        raise ValueError(msg)
    return await _album_keys(session, project, source.album_id), True


def _important(pool: Pool, profile: MemoriesProfileBody) -> frozenset[int]:
    floor = profile.minimums.person_photos
    return frozenset(k for k, p in pool.people.items() if p.name and p.photo_count >= floor)


def _choose(pool: Pool, capacity: int, profile: MemoriesProfileBody) -> Selection:
    n = profile.selection
    return select(
        pool.shots,
        total=capacity,
        diversity=DIVERSITY,
        max_chapters=n.max_chapters,
        important=_important(pool, profile),
        sharpness_weight=SHARPNESS_WEIGHT,
        edge_cut_weight=EDGE_CUT_WEIGHT,
    )


def _titled(selection: Selection) -> list[_Row]:
    """The chosen photos in time order with a chapter title of their days, never a model's words. Two
    chapters of one month fall back to their first day, so no two chapters are titled alike."""
    days: dict[int, list[dt.date]] = {}
    for p in selection.picks:
        days.setdefault(p.chapter, []).append(p.shot.taken.date())
    titles = {c: print_words.chapter_title(min(d), max(d)) for c, d in days.items()}
    seen: set[str] = set()
    for c in sorted(titles):
        if titles[c] in seen:
            titles[c] = print_words.chapter_title(min(days[c]), min(days[c]))
        seen.add(titles[c])
    cover = selection.cover.shot.photo_key if selection.picks else None
    return [
        _Row(
            p.shot.photo_key,
            p.shot.taken,
            p.chapter,
            titles[p.chapter],
            None,
            p.shot.photo_key == cover,
        )
        for p in selection.picks
    ]


async def _arranged(
    session: AsyncSession,
    project: uuid.UUID,
    keys: list[int],
    e: Eligibility,
    kind: PrintKind,
    capacity: int,
    *,
    in_album_order: bool,
) -> list[_Row]:
    """The eligible ``keys`` of an album, a range or a selection as rows in print order: the choice at
    ``capacity`` for a book or a calendar (always) and for any kind that holds more photos than that."""
    if not keys:
        return []
    if kind not in AUTOMATIC and len(keys) <= capacity:
        facts = {
            f.photo_key: f.taken_local for f in await reads.photo_facts(session, project, keys)
        }
        rows = [_Row(k, facts[k]) for k in keys if k in facts]
        if not in_album_order:
            rows.sort(key=lambda r: (r.taken, r.photo_key))
        return rows
    profile = await load_profile(session, project)
    pool = await shots_of(session, project, keys, e, profile)
    selection = _choose(pool, capacity, profile)
    if not selection.picks:
        return []
    rows = _titled(selection)
    if in_album_order:
        place = {k: i for i, k in enumerate(keys)}
        rows = [
            _Row(r.photo_key, r.taken, 0, '', None, r.cover)
            for r in sorted(rows, key=lambda r: place[r.photo_key])
        ]
    return rows


async def _memory_rows(
    session: AsyncSession,
    project: uuid.UUID,
    memory_id: str,
    capacity: int,
) -> list[_Row]:
    """The photos of a memory as it serves them, in its chapters; with more than ``capacity`` the choice
    runs on them and keeps the chosen ones in the memory's order."""
    memory = await get_memory(session, project, memory_id)
    entries = [(c, p) for c in memory.chapters for p in c.photos]
    e = await eligibility(session, project) if len(entries) > capacity else None
    async with project_tx(session, project):
        keys = await photo_keys_by_image_id(session, project, [p.image_id for _c, p in entries])
        facts = {
            f.photo_key: f.taken_local
            for f in await reads.photo_facts(session, project, sorted(keys.values()))
        }
        rows = [
            _Row(
                keys[p.image_id],
                facts[keys[p.image_id]],
                c.idx,
                c.title,
                p.caption,
                p.role == 'cover',
            )
            for c, p in entries
            if p.image_id in keys and keys[p.image_id] in facts
        ]
        if len(rows) > capacity and e is not None:
            profile = await load_profile(session, project)
            pool = await shots_of(session, project, [r.photo_key for r in rows], e, profile)
            chosen = _choose(pool, capacity, profile)
            kept = {p.shot.photo_key for p in chosen.picks}
            cover = chosen.cover.shot.photo_key if chosen.picks else None
            rows = [
                _Row(r.photo_key, r.taken, r.chapter, r.title, r.caption, r.photo_key == cover)
                for r in rows
                if r.photo_key in kept
            ]
    return rows


def _one_cover(rows: list[_Row]) -> list[_Row]:
    """Exactly one row is the cover: the first, when the source named none that is still in the print."""
    if not rows or sum(r.cover for r in rows) == 1:
        return rows
    named = next((r.photo_key for r in rows if r.cover), rows[0].photo_key)
    return [
        _Row(r.photo_key, r.taken, r.chapter, r.title, r.caption, r.photo_key == named)
        for r in rows
    ]


async def picks_for(
    session: AsyncSession,
    project: uuid.UUID,
    source: PrintSource,
    kind: PrintKind,
    capacity: int,
) -> list[PrintPick]:
    """The photos a print of ``kind`` holds, every one eligible now, in print order, at most ``capacity``
    unless the kind prints a person's own pool and it fits.

    Raises:
        PrintSourceTooLargeError: an album, range or selection holds more than :data:`MAX_POOL` photos.
        ValueError: ``capacity`` is below one.
        RequestRejectedError: 404 for a memory or album that is not in the library.
    """
    if capacity < 1:
        msg = f'capacity {capacity} holds no photo'
        raise ValueError(msg)
    if source.memory_id is not None:
        rows = await _memory_rows(session, project, source.memory_id, capacity)
        if kind in AUTOMATIC:
            async with project_tx(session, project):
                clean = set(await _unmarked(session, project, [r.photo_key for r in rows]))
            rows = [r for r in rows if r.photo_key in clean]
    else:
        e = await eligibility(session, project)
        async with project_tx(session, project):
            raw, in_album_order = await source_keys(session, project, source)
            keys = await _eligible_keys(session, project, raw, e, kind)
            if kind in AUTOMATIC:
                keys = await _unmarked(session, project, keys)
            rows = await _arranged(
                session, project, keys, e, kind, capacity, in_album_order=in_album_order
            )
    return await _finish(session, project, _one_cover(rows))


async def _finish(session: AsyncSession, project: uuid.UUID, rows: list[_Row]) -> list[PrintPick]:
    """Add each photo's wire id and subject (its stored size and boxes), by set."""
    keys = [r.photo_key for r in rows]
    async with project_tx(session, project):
        ids = await pin_image_ids(session, keys)
        subjects = await photo_subjects(session, project, keys)
        blur = await culling_profile.blur_limit(session, project)
        sharp = {
            f.photo_key: sharpness_quality(f.sharpness, blur, f.exposure)
            for f in await reads.photo_facts(session, project, keys)
        }
    return [
        PrintPick(
            r.photo_key, ids[r.photo_key], subjects[r.photo_key], r.taken, r.chapter, r.title,
            r.caption, r.cover, sharp.get(r.photo_key, UNMEASURED),
        )
        for r in rows
        if r.photo_key in ids and r.photo_key in subjects
    ]  # fmt: skip


async def eligible_shots(
    session: AsyncSession, project: uuid.UUID, source: PrintSource
) -> tuple[Shot, ...]:
    """Every photo of ``source`` the automatic choice may take (``Eligibility.where``; a memory's own
    served photos), as the choice reads it, with no capacity: what a calendar picks its month photos
    from."""
    if source.memory_id is not None:
        rows = await _memory_rows(session, project, source.memory_id, MAX_POOL)
        keys = [r.photo_key for r in rows]
        e = await eligibility(session, project)
    else:
        e = await eligibility(session, project)
        async with project_tx(session, project):
            raw, _own_order = await source_keys(session, project, source)
            keys = await _eligible_keys(session, project, raw, e, 'calendar')
    async with project_tx(session, project):
        keys = await _unmarked(session, project, keys)
        profile = await load_profile(session, project)
        return (await shots_of(session, project, keys, e, profile)).shots


async def picks_of_shots(
    session: AsyncSession, project: uuid.UUID, shots: Sequence[Shot]
) -> list[PrintPick]:
    """The :class:`PrintPick` of each chosen shot, in the order given, in one chapter and none the cover."""
    return await _finish(session, project, [_Row(s.photo_key, s.taken) for s in shots])
