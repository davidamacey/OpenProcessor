"""Chapter captions: one short line under a chapter's title that says what its photos are about.

A chapter is a sub-event of the memory. Its words are the event-kind meanings its photos match (read for all
the memory's chosen photos in one batch with ``meanings_of_photos``): the meaning at least two of the
chapter's photos match, most photos first, then best score, then name. The caption is the title table's
``event`` row of that meaning's title family in the plain variant, so a caption is never a model's text and
a family the table has no row for gives no caption. A caption that repeats the memory's title or the
chapter's own title is left out.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import meaning_reads
from src.domain.memory_titles import PLAIN, TitleTableError, fill_title


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.meaning_reads import PhotoMeaningRow
    from src.domain.memory_selection import Selection
    from src.services.library.meanings.document import LoadedSet

MIN_PHOTOS: Final = 2
"""A meaning words a chapter only when at least this many of its photos match it."""
EVENT_KIND: Final = 'event_kind'
KINDS: Final = (EVENT_KIND, 'theme', 'setting')


def best_meaning(
    rows_by_photo: Mapping[int, Sequence[Any]], photo_keys: Sequence[int]
) -> str | None:
    """The name of the event-kind meaning that most of ``photo_keys`` match (at least
    :data:`MIN_PHOTOS`), ties by the sum of the scores, then by name; ``None`` when none qualifies.

    ``rows_by_photo`` maps a photo to its ``PhotoMeaningRow`` list (``name``, ``meaning_kind``, ``weight``).
    """
    votes: dict[str, list[float]] = defaultdict(list)
    for key in photo_keys:
        for row in rows_by_photo.get(key, ()):
            if row.meaning_kind == EVENT_KIND:
                votes[row.name].append(0.0 if row.weight is None else float(row.weight))
    ranked = sorted(
        ((len(w), sum(w), name) for name, w in votes.items() if len(w) >= MIN_PHOTOS),
        key=lambda t: (-t[0], -t[1], t[2]),
    )
    return ranked[0][2] if ranked else None


async def read_meanings(
    session: AsyncSession, project: uuid.UUID, chosen: Selection, loaded: LoadedSet | None
) -> dict[int, list[PhotoMeaningRow]]:
    """The event-kind, theme and setting meanings each chosen photo matches, in one batch (empty with no
    meanings set); the session is inside ``project_tx``. The captions and the scene words of a hosted
    title are both made from this one read."""
    if loaded is None or not chosen.picks:
        return {}
    keys = sorted({p.shot.photo_key for p in chosen.picks})
    return await meaning_reads.meanings_of_photos(session, project, keys, KINDS)


def chapter_captions(
    rows: Mapping[int, Sequence[Any]],
    chosen: Selection,
    chapter_titles: Sequence[str],
    title: str,
    *,
    loaded: LoadedSet | None,
    templates: Mapping[str, Any],
    language: str,
) -> tuple[str | None, ...]:
    """The caption of each chapter (``None`` for one with no words) from the meanings of the photos read by
    :func:`read_meanings`. With no meanings set every caption is ``None``."""
    n = len(chapter_titles)
    if loaded is None or not chosen.picks:
        return (None,) * n
    out: list[str | None] = []
    for idx in range(n):
        picks = [p for p in chosen.picks if p.chapter == idx]
        name = best_meaning(rows, [p.shot.photo_key for p in picks])
        out.append(
            None
            if name is None or not picks
            else _caption(name, loaded, min(p.shot.taken for p in picks), templates, language)
        )
    return tuple(c if c not in (title, chapter_titles[i]) else None for i, c in enumerate(out))


def _caption(
    meaning: str, loaded: LoadedSet, taken: Any, templates: Mapping[str, Any], language: str
) -> str | None:
    entry = loaded.entry(meaning)
    family = (entry.title_family if entry else None) or meaning
    if family not in templates['rows'].get('event', {}):
        return None
    try:
        return fill_title(
            'event',
            family,
            PLAIN,
            {'month': taken.month, 'year': taken.year},
            templates,
            language,
        )
    except TitleTableError:
        return None
