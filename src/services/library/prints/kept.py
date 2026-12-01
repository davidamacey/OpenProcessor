"""What a relayout with ``keep_edited`` keeps of a person's work (``INTERFACE.md`` section 10).

A relayout lays the whole document out again from its source. A **locked** slot (the person chose its photo
or its crop) keeps its photo: a photo the source's choice no longer holds is put back in time order, as long
as the shorter rule (``Eligibility.where_added``) still lets it be printed, and a photo that may no longer be
printed is dropped, never silently kept. It keeps its crop when its new place is the same box as before (so
a crop that was checked for faces is still right), else the layout frames it again. An **edited** text keeps
its words: a text of a photo follows that photo's slot, a page text follows its page (the n-th page of its
role). The functions open their own transactions where they read (call them outside ``project_tx``).
"""

from __future__ import annotations

import copy
import dataclasses
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import library_memory_reads as reads
from src.db.session import project_tx
from src.domain.memory_selection import Shot
from src.domain.print_layout import Placed, shorten_text
from src.services.library.memories.eligibility import eligibility
from src.services.library.prints import picks as picks_service


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.framing import PhotoSubject
    from src.services.library.prints.calendar_marks import CalendarMarks
    from src.services.library.prints.picks import PrintPick

SAME_BOX_MM: Final = 0.01

type SlotBuilder = Callable[..., dict[str, Any]]
"""``layout_job.stored_slot``: passed in because the job imports this module."""


def locked_keys(old: Mapping[str, Any]) -> list[int]:
    """The photos of the locked slots of a stored layout, in page order."""
    return list(
        dict.fromkeys(int(s['photo_key']) for p in old['pages'] for s in p['slots'] if s['locked'])
    )


async def _picks_of(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, PrintPick]:
    """The picks of the ``keys`` the shorter rule still lets be printed."""
    e = await eligibility(session, project)
    async with project_tx(session, project):
        allowed = await reads.eligible_among(session, project, keys, e.where_added, e.params)
        facts = await reads.photo_facts(session, project, sorted(allowed))
    shots = [Shot(f.photo_key, f.taken_local, 0.0) for f in facts]
    found = await picks_service.picks_of_shots(session, project, shots)
    return {p.photo_key: p for p in found}


def _merged(picks: list[PrintPick], extras: Sequence[PrintPick]) -> list[PrintPick]:
    """``extras`` placed among ``picks`` by the time they were taken, each in the chapter of the pick before."""
    out = list(picks)
    for extra in sorted(extras, key=lambda p: p.taken):
        at = next((i for i, p in enumerate(out) if p.taken > extra.taken), len(out))
        before = out[max(at - 1, 0)] if out else None
        placed = (
            extra
            if before is None
            else dataclasses.replace(
                extra, chapter=before.chapter, chapter_title=before.chapter_title
            )
        )
        out.insert(at, dataclasses.replace(placed, cover=False))
    return out


async def with_locked(
    session: AsyncSession, project: uuid.UUID, picks: list[PrintPick], old: Mapping[str, Any]
) -> list[PrintPick]:
    """``picks`` with the photos of the old layout's locked slots that the choice left out put back."""
    held = {p.photo_key for p in picks}
    missing = [k for k in locked_keys(old) if k not in held]
    if not missing:
        return picks
    found = await _picks_of(session, project, missing)
    return _merged(picks, [found[k] for k in missing if k in found])


async def with_locked_months(
    session: AsyncSession, project: uuid.UUID, marks: CalendarMarks, old: Mapping[str, Any]
) -> CalendarMarks:
    """``marks`` with the photo of each month whose old page has a locked photo."""
    months = [p for p in old['pages'] if p['role'] == 'month']
    chosen = {
        marks.months[i]: int(page['slots'][0]['photo_key'])
        for i, page in enumerate(months[: len(marks.months)])
        if page['slots'] and page['slots'][0]['locked']
    }
    if not chosen:
        return marks
    found = await _picks_of(session, project, sorted(set(chosen.values())))
    month_photos = {**marks.month_photos}
    for month, key in chosen.items():
        if key in found:
            month_photos[month] = found[key]
    return dataclasses.replace(marks, month_photos=month_photos)


def _same_box(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(abs(x - y) <= SAME_BOX_MM for x, y in zip(a, b, strict=True))


def _keep_slots(
    new: dict[str, Any],
    old: Mapping[str, Any],
    subjects: Mapping[int, PhotoSubject],
    stored_slot: SlotBuilder,
) -> None:
    locked = {int(s['photo_key']): s for p in old['pages'] for s in p['slots'] if s['locked']}
    for page in new['pages']:
        for slot in page['slots']:
            was = locked.get(int(slot['photo_key']))
            if was is None:
                continue
            slot['locked'] = True
            if (
                was['fit'] == 'fill'
                and slot['fit'] == 'fill'
                and _same_box(was['box_mm'], slot['box_mm'])
            ):
                box = slot['box_mm']
                crop = was['crop']
                placed = Placed(
                    (box[0], box[1], box[2], box[3]),
                    (crop[0], crop[1], crop[2], crop[3]),
                    'fill',
                    0.0,
                )
                slot.update(
                    stored_slot(
                        slot['slot_id'],
                        int(slot['photo_key']),
                        placed,
                        subjects[int(slot['photo_key'])],
                        locked=True,
                    )
                )


def _owner_key(old: Mapping[str, Any], slot_id: str) -> int | None:
    for page in old['pages']:
        for slot in page['slots']:
            if slot['slot_id'] == slot_id:
                return int(slot['photo_key'])
    return None


def _keep_texts(new: dict[str, Any], old: Mapping[str, Any]) -> None:
    slot_of_photo = {int(s['photo_key']): s['slot_id'] for p in new['pages'] for s in p['slots']}
    pages_of_role: dict[str, list[dict[str, Any]]] = {}
    for page in new['pages']:
        pages_of_role.setdefault(page['role'], []).append(page)
    seen: dict[str, int] = {}
    for page in old['pages']:
        nth = seen.get(page['role'], 0)
        seen[page['role']] = nth + 1
        for text in page['texts']:
            if not text['edited']:
                continue
            target = _find_text(new, pages_of_role, slot_of_photo, old, page, nth, text)
            if target is not None:
                words, _cut = shorten_text(text['text'], target['max_chars'])
                target.update(text=words, edited=True)


def _find_text(
    new: Mapping[str, Any],
    pages_of_role: Mapping[str, list[dict[str, Any]]],
    slot_of_photo: Mapping[int, str],
    old: Mapping[str, Any],
    page: Mapping[str, Any],
    nth: int,
    text: Mapping[str, Any],
) -> dict[str, Any] | None:
    if text.get('slot_id'):
        key = _owner_key(old, text['slot_id'])
        slot_id = None if key is None else slot_of_photo.get(key)
        candidates = [t for p in new['pages'] for t in p['texts'] if t.get('slot_id') == slot_id]
    else:
        same_role = pages_of_role.get(page['role'], [])
        candidates = same_role[nth]['texts'] if nth < len(same_role) else []
        candidates = [t for t in candidates if t.get('slot_id') is None]
    return next((t for t in candidates if t['role'] == text['role']), None)


def merge_kept(
    new: Mapping[str, Any],
    old: Mapping[str, Any],
    subjects: Mapping[int, PhotoSubject],
    stored_slot: SlotBuilder,
) -> dict[str, Any]:
    """The new stored layout with the old one's locked slots and edited texts put back (see the module)."""
    out = copy.deepcopy(dict(new))
    _keep_slots(out, old, subjects, stored_slot)
    _keep_texts(out, old)
    return out
