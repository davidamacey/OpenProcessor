"""The title sources that go in front of the template table, and the opt-in hosted title.

In order (``title_sources.TITLE_SOURCES``): a calendar entry's own title (an accepted entry that is not
private), a holiday's name, a birthday person's name, the hosted text model when the library chose it, then the
table. The three first read text the memory already holds; the hosted one is the only call a model ever gets,
and only with the library setting ``vlm_titles`` = ``hosted_text_only``.

**What a hosted request holds** is one system line and one user line of text: the fact sheet (date range,
place, how many people, event words, at most three scene words). No picture, no name of a person and no
calendar text, on any path: the sheet is built from the candidate's dates, its place fact and the labels of
meanings, never from ``calendar_title``. A reply is checked against :data:`TITLE_SCHEMA`; one retry; then the
table. The prompt and schema are the ones of run R8 (``docs/research/title_model_eval.md``, "The prompt, the
schema and the decode settings"); ``tests/library/test_memory_title_sources.py`` pins them to that note. The reply's
subtitle is checked and not stored (a memory's subtitle is the generator's own).

No database session is held while the model answers: the sheet is read first and the call comes after.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Final

from src.core.logging import get_logger
from src.domain.memory_titles import TitleTableError, fill_title
from src.services.library.memories.labeler import active_labeler


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from src.services.library.memories.candidate_types import Candidate
    from src.services.library.memories.title_sources import TitleFacts

logger = get_logger(__name__)

HOSTED: Final = 'hosted_text_only'
"""The value of the library setting ``vlm_titles`` that allows the hosted call (the other is ``off``)."""
SCENE_WORDS: Final = 3
SCENE_MIN_PHOTOS: Final = 2
EVENT_WORDS: Final = 3
ATTEMPTS: Final = 2
"""One call and one retry."""
NONE_WORD: Final = 'none'

SYSTEM: Final = (
    'You write short titles for photo memories. Use only the facts given. Never add a place, a name, a '
    'number, a date or an event that is not listed. Answer with one JSON object and nothing else.'
)
USER: Final = """Facts:
Dates: {dates}
Place: {place}
People: {people}{named}
Event: {event}
Scene words: {scene_words}

Write a title of at most 8 words and a subtitle of at most 12 words. Answer as {"title": "...", "subtitle": "..."}."""
TITLE_SCHEMA: Final[dict[str, Any]] = {
    'type': 'object',
    'properties': {
        'title': {'type': 'string', 'maxLength': 50},
        'subtitle': {'type': 'string', 'maxLength': 70},
    },
    'required': ['title', 'subtitle'],
    'additionalProperties': False,
}
_FIELDS: Final = ('dates', 'place', 'people', 'named', 'event', 'scene_words')


# --- the sources that answer from text the memory already holds -----------------------------------------


async def calendar_source(candidate: Candidate, t: TitleFacts) -> tuple[str, str] | None:
    """The entry's own title for an accepted entry or a repeating one (a tradition); a private entry has none
    in the facts, so it never answers."""
    title = t.facts.get('calendar_title')
    return (
        (str(title), 'calendar') if candidate.kind in ('calendar', 'tradition') and title else None
    )


def _named(kind: str, fact: str, candidate: Candidate, t: TitleFacts) -> tuple[str, str] | None:
    """The title of the table's ``@<kind>`` rows for a ``kind`` memory that has the ``fact`` (its name)."""
    if candidate.kind != kind or not t.facts.get(fact):
        return None
    try:
        return fill_title(kind, f'@{kind}', t.variant, t.facts, t.templates, t.language), kind
    except TitleTableError:
        return None


async def holiday_source(candidate: Candidate, t: TitleFacts) -> tuple[str, str] | None:
    """The holiday's name (the ``event`` fact) in the table's ``@holiday`` rows."""
    return _named('holiday', 'event', candidate, t)


async def birthday_source(candidate: Candidate, t: TitleFacts) -> tuple[str, str] | None:
    """The linked person's name (the ``person`` fact) in the table's ``@birthday`` rows."""
    return _named('birthday', 'person', candidate, t)


# --- the hosted opt-in -----------------------------------------------------------------------------------


def dates_text(start: dt.date, end: dt.date) -> str:
    return start.isoformat() if start == end else f'{start.isoformat()} to {end.isoformat()}'


def fact_sheet(
    candidate: Candidate,
    *,
    n_people: int,
    event_words: Sequence[str],
    scene_words: Sequence[str],
) -> dict[str, str]:
    """The text a hosted request is made from. Names of people and calendar text are not in it."""
    place = candidate.facts.get('place')
    return {
        'dates': dates_text(candidate.period_start, candidate.period_end),
        'place': str(place) if place else NONE_WORD,
        'people': str(n_people),
        'named': '',
        'event': ', '.join(event_words[:EVENT_WORDS]) or NONE_WORD,
        'scene_words': ', '.join(scene_words[:SCENE_WORDS]) or NONE_WORD,
    }


def scene_words_of(
    rows_by_photo: Mapping[int, Sequence[Any]], labels: Mapping[str, str]
) -> list[str]:
    """The labels of the theme and setting meanings that at least :data:`SCENE_MIN_PHOTOS` of the photos
    match, highest mean score first (then name), at most :data:`SCENE_WORDS`. ``rows_by_photo`` holds the
    ``PhotoMeaningRow`` lists of the memory's photos."""
    scores: dict[str, list[float]] = defaultdict(list)
    for rows in rows_by_photo.values():
        for row in rows:
            if row.meaning_kind in ('theme', 'setting'):
                scores[row.name].append(0.0 if row.weight is None else float(row.weight))
    ranked = sorted(
        ((sum(w) / len(w), name) for name, w in scores.items() if len(w) >= SCENE_MIN_PHOTOS),
        key=lambda t: (-t[0], t[1]),
    )
    return [labels.get(name, name) for _score, name in ranked[:SCENE_WORDS]]


def user_message(sheet: Mapping[str, str]) -> str:
    """The user line with the sheet's words in place of the ``{...}`` fields."""
    text = USER
    for field in _FIELDS:
        text = text.replace('{' + field + '}', sheet[field])
    return text


def check_reply(reply: Mapping[str, Any] | None) -> tuple[str, str] | None:
    """``(title, subtitle)`` when the reply follows :data:`TITLE_SCHEMA` (exactly the two strings, each within
    its ``maxLength``, the title not blank), else ``None``."""
    props = TITLE_SCHEMA['properties']
    if reply is None or set(reply) != set(TITLE_SCHEMA['required']):
        return None
    out: list[str] = []
    for name in ('title', 'subtitle'):
        value = reply[name]
        if not isinstance(value, str) or len(value) > props[name]['maxLength']:
            return None
        out.append(value.strip())
    return (out[0], out[1]) if out[0] else None


async def hosted_source(candidate: Candidate, t: TitleFacts) -> tuple[str, str] | None:
    """A title from the project's hosted model, asked with the fact sheet only (the library must have
    chosen ``hosted_text_only`` and the memory must carry a sheet); ``None`` for the table to answer. A memory
    that has one already is not asked for again: each request is billed."""
    if t.vlm_titles != HOSTED:
        return None
    if t.kept is not None:
        return t.kept, 'vlm'
    if t.sheet is None:
        return None
    labeler = await active_labeler()
    if labeler is None:
        return None
    user = user_message(t.sheet)
    for _attempt in range(ATTEMPTS):
        checked = check_reply(await labeler.ask_json(SYSTEM, user))
        if checked is not None:
            return checked[0], 'vlm'
    logger.info('hosted_title_refused', kind=candidate.kind)
    return None
