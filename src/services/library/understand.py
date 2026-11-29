"""One typed sentence into the chips a person can see and the words left for the meaning search.

Rules and database reads only: no model, no job. The sentence is folded and cut into every run of one to
four words (:mod:`src.domain.query_sentence`); one statement per vocabulary kind reads, by set and under
the same view rule as the suggestions, which of those runs name a person, a place, an album, a keyword,
a class or a camera of the library (:mod:`src.db.repos.library_vocabulary_reads`); a camera the sentence
named is kept only while a photo of it is in view. The parse itself (including ``dateparser``, which is
CPU work) runs on the process's CPU pool (:func:`src.utils.cpu_pool.run_cpu`), never on the event
loop, and after the database transaction has closed. The photos of a sentence are the existing
search over the served filter and words.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any

from src.db.repos import library_search_reads as search_reads, library_vocabulary_reads as reads
from src.db.session import project_tx
from src.domain import query_sentence as qs
from src.domain.country_hemisphere import SOUTHERN_COUNTRIES
from src.domain.country_names import COUNTRY_NAMES, country_name
from src.domain.place_keys import admin1_key, country_key, locality_key, parse_place_key
from src.domain.understand_words import WORDS
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_organise import LibraryFilter
from src.schemas.curation.library_understand import (
    ChipAlternative,
    QueryChip,
    UnderstandQuery,
    Understood,
)
from src.services.library import settings
from src.services.library.exclusion_filters import view_filter
from src.services.library.meanings import document
from src.services.library.people.listing import person_wire
from src.utils.cpu_pool import run_cpu


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

FIRST_YEAR = 1900


def _served(language: str) -> dict[str, Any]:
    return WORDS.get(language) or WORDS['en']


def _by_name(items: Sequence[tuple[str, qs.Reading]]) -> dict[str, list[qs.Reading]]:
    out: dict[str, list[qs.Reading]] = {}
    for key, reading in items:
        out.setdefault(key, []).append(reading)
    return out


async def _hemisphere(session: AsyncSession, home_place: str | None) -> bool:
    """Whether the library's home is south of the equator: a town by its latitude, a region or a
    country by the country's capital."""
    if home_place is None:
        return False
    key = parse_place_key(home_place)
    if key.level == 'locality':
        latitude = await reads.home_latitude(session, key.geonames_id or 0)
        return latitude is not None and latitude < 0
    return (key.country or '') in SOUTHERN_COUNTRIES


async def _places(
    session: AsyncSession,
    project_id: uuid.UUID,
    names: Sequence[str],
    view: search_reads.SuggestView,
) -> dict[str, list[qs.Reading]]:
    """Countries (by name, kept to those the library holds), first-level regions and towns."""
    wanted = set(names)
    codes = {code: qs.folded(name) for code, name in COUNTRY_NAMES.items()}
    asked = [code for code, name in codes.items() if name in wanted]
    held = await search_reads.countries_held(session, project_id, asked, view)
    found = [
        (
            codes[code],
            qs.Reading(
                'place', country_key(code), country_name(code), 0, {'place': [country_key(code)]}
            ),
        )
        for code in sorted(held)
    ]
    for r in await reads.regions(session, project_id, names, view):
        key = admin1_key(r.country, r.admin1_code)
        label = f'{r.name}, {country_name(r.country)}'
        found.append(
            (qs.folded(r.name), qs.Reading('place', key, label, r.photos, {'place': [key]}))
        )
    for t in await reads.towns(session, project_id, names, view):
        key = locality_key(t.geonames_id)
        reading = qs.Reading('place', key, t.name, t.photos, {'place': [key]})
        found += [(qs.folded(t.name), reading)]
        if qs.folded(t.ascii_name) != qs.folded(t.name):
            found.append((qs.folded(t.ascii_name), reading))
    return _by_name(found)


async def _vocabulary(
    session: AsyncSession,
    project_id: uuid.UUID,
    names: Sequence[str],
    view: search_reads.SuggestView,
    hidden_classes: Sequence[str],
) -> dict[str, dict[str, list[qs.Reading]]]:
    """The people, places, albums, keywords and classes of the library the candidate ``names`` hit."""
    people = [
        (
            qs.folded(p.name),
            qs.Reading(
                'person', person_wire(p.ident), p.name, p.photos, {'person': [person_wire(p.ident)]}
            ),
        )
        for p in await reads.people(session, project_id, names, view)
    ]
    albums = [
        (
            qs.folded(a.name),
            qs.Reading('album', to_wire(a.ident), a.name, a.photos, {'album': to_wire(a.ident)}),
        )
        for a in await reads.albums(session, project_id, names, view)
    ]
    wanted = set(names)
    keywords = []
    for k in await reads.keywords(session, project_id, names, view):
        reading = qs.Reading('keyword', k.name, k.name, k.photos, {'keyword': [k.name]})
        full, leaf = qs.folded(k.name), qs.folded(k.name.rsplit('/', 1)[-1])
        keywords += [(key, reading) for key in {full, leaf} if key in wanted]
    classes = [
        (qs.folded(c), qs.Reading('class', c, c, 0, {'class_name': [c]}))
        for c in await reads.classes(session, project_id, names, hidden_classes)
    ]
    return {
        'person': _by_name(people),
        'place': await _places(session, project_id, names, view),
        'album': _by_name(albums),
        'keyword': _by_name(keywords),
        'class': _by_name(classes),
    }


def _meaning_reader(
    loaded: document.LoadedSet | None, language: str
) -> Callable[[str], qs.Reading | None]:
    """The meaning a folded text names (name, label in the library's language, or a phrase)."""

    def named(text: str) -> qs.Reading | None:
        if loaded is None:
            return None
        name = document.named_by(loaded.body, text, language)
        if name is None:
            return None
        return qs.Reading('meaning', name, document.label_of(loaded.entry(name), name, language))

    return named


def _date_label(a: dt.date, b: dt.date, served: Mapping[str, Any]) -> str:
    """The span as words: ``2019``, ``Jun 2018``, ``Jun to Aug 2025``, ``6 to 12 Jul 2026``."""
    month, to = served['months'], served['to']
    whole_months = a.day == 1 and (b + dt.timedelta(days=1)).day == 1
    if a == b:
        return f'{a.day} {month[a.month - 1]} {a.year}'
    if (a.month, a.day, b.month, b.day) == (1, 1, 12, 31) and a.year == b.year:
        return str(a.year)
    if whole_months:
        first = f'{month[a.month - 1]} {a.year}'
        last = f'{month[b.month - 1]} {b.year}'
        if first == last:
            return first
        return f'{month[a.month - 1]}{to}{last}' if a.year == b.year else f'{first}{to}{last}'
    if (a.year, a.month) == (b.year, b.month):
        return f'{a.day}{to}{b.day} {month[b.month - 1]} {b.year}'
    start = f'{a.day} {month[a.month - 1]}'
    start = start if a.year == b.year else f'{start} {a.year}'
    return f'{start}{to}{b.day} {month[b.month - 1]} {b.year}'


def _label_of(reading: qs.Reading, served: Mapping[str, Any]) -> str:
    if reading.kind == 'date':
        a, b = qs.date_of(reading)
        return _date_label(a, b, served)
    return reading.label


def _chip_label(chip: qs.ParsedChip, served: Mapping[str, Any]) -> str:
    labels = [_label_of(r, served) for r in chip.readings]
    if chip.shape == 'any_people':
        return str(served['or']).join(labels)
    if chip.shape == 'rule_any':
        return str(served['rule_any']).format(parts=str(served['or']).join(labels))
    if chip.shape == 'rule_none':
        return str(served['rule_none']).format(parts=str(served['or']).join(labels))
    return labels[0]


def _wire_chip(chip: qs.ParsedChip, served: Mapping[str, Any]) -> QueryChip:
    kinds = served['kinds']
    return QueryChip(
        chip_id=chip.chip_id,
        kind=chip.kind,
        label=_chip_label(chip, served),
        typed=chip.typed,
        filter=LibraryFilter(**chip.terms),
        source='parser',
        alternatives=[
            ChipAlternative(
                chip_id=a.chip_id,
                label=served['alternative'].format(
                    label=_label_of(a, served), kind=kinds[a.chip_kind]
                ),
            )
            for a in chip.alternatives
        ],
    )


def _answer(
    sentence: str, parsed: qs.Parsed, served: Mapping[str, Any], *, dropped: bool
) -> Understood:
    chips = [_wire_chip(c, served) for c in parsed.chips]
    unsure = not chips and not dropped
    words = sentence.strip() if unsure else ' '.join(parsed.words)
    return Understood(
        sentence=sentence,
        chips=chips,
        words=words or None,
        filter=LibraryFilter(**qs.merge_terms(parsed.chips)),
        unsure=unsure,
        note=served['unsure_note'] if unsure else None,
    )


async def understand(
    session: AsyncSession, project_id: uuid.UUID, q: UnderstandQuery
) -> Understood:
    """The sentence ``q.q`` as chips, leftover words and the merged filter. ``q.drop`` takes chips
    away (their words return), ``q.pick`` chooses alternatives."""
    loaded = await document.load_set()
    async with project_tx(session, project_id):
        values = await settings.read_values(session, project_id)
        words = qs.load_words(values.language)
        served = _served(values.language)
        names = qs.candidate_names(q.q, words)
        view_rows = await view_filter(session, project_id)
        view = search_reads.SuggestView(
            sorted(view_rows.hidden_persons), view_rows.where, view_rows.params
        )
        names_by_kind = await _vocabulary(
            session, project_id, names, view, sorted(view_rows.hidden_classes)
        )
        pairs = await reads.camera_pairs(session, project_id)
        ctx = qs.Context(
            settings.day_of(values),
            words,
            southern=await _hemisphere(session, values.home_place),
            first_year=FIRST_YEAR,
        )
        vocab = qs.Vocabulary(names_by_kind, pairs, _meaning_reader(loaded, values.language))
        named = qs.matched_cameras(q.q, vocab, ctx)
        seen = await reads.cameras_in_view(
            session, project_id, named[: reads.CAMERA_CHECK_LIMIT], view
        )
    # a camera the sentence names stays only when a photo of it was seen in view (fail closed)
    unseen = set(named) - seen
    kept = [p for p in pairs if p not in unseen]
    vocab = qs.Vocabulary(names_by_kind, kept, vocab.meaning_named)
    parsed = await run_cpu(qs.parse, q.q, vocab, ctx, drop=q.drop, pick=q.pick)
    return _answer(q.q, parsed, served, dropped=bool(q.drop))
