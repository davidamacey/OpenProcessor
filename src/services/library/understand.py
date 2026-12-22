"""One typed sentence into the chips a person can see and the words left for the meaning search.

Rules and database reads only: no model, no job. The sentence is folded and cut into every run of one to
four words (:mod:`src.domain.query_sentence`); one statement per vocabulary kind reads, by set and under
the same view rule as the suggestions, which of those runs name a person, a place, an album, a keyword,
a class or a camera of the library (:mod:`src.db.repos.library_vocabulary_reads`); a camera the sentence
named is kept only while a photo of it is in view. The parse itself (including ``dateparser``, which is
CPU work) runs on the process's CPU pool (:func:`src.utils.cpu_pool.run_cpu`), never on the event
loop, and after the database transaction has closed. The photos of a sentence are the existing
search over the served filter and query: only the applied chips are filters, a keyword or a class is
offered and ranked through the query until the person applies it. A typed question
(:func:`understand_question`) is read first by its own words (favourites, a quoted phrase, videos, a colour;
:mod:`src.domain.query_question`), then the rest as a sentence; no model reads either.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from src.db.repos import (
    library_search_reads as search_reads,
    library_vocabulary_reads as reads,
    settings as settings_repo,
)
from src.db.session import project_tx
from src.domain import query_question as qq, query_sentence as qs
from src.domain.colours import PALETTE
from src.domain.country_hemisphere import SOUTHERN_COUNTRIES
from src.domain.country_names import COUNTRY_NAMES, country_name
from src.domain.location_policy import serves_places, serves_towns
from src.domain.place_keys import admin1_key, country_key, locality_key, parse_place_key
from src.domain.query_language import ENGLISH, query_language, query_language_without_names
from src.domain.query_sentence_text import first_of_word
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
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

FIRST_YEAR = 1900


def _served(language: str) -> dict[str, Any]:
    return WORDS.get(language) or WORDS['en']


async def _by_key(session: AsyncSession, names: Sequence[str]) -> dict[str, list[str]]:
    """The candidates of the sentence by the key the database folds them to (``unaccent`` is the only
    fold, so a name with o-with-stroke, l-with-stroke or ae meets its candidate)."""
    by_key: dict[str, list[str]] = {}
    for candidate, key in (await reads.candidate_keys(session, names)).items():
        by_key.setdefault(key, []).append(candidate)
    return by_key


def _keyed(
    items: Iterable[tuple[Iterable[str], qs.Reading]], by_key: Mapping[str, Sequence[str]]
) -> dict[str, list[qs.Reading]]:
    """Each reading under every candidate of the sentence that folds to one of its row's keys."""
    out: dict[str, list[qs.Reading]] = {}
    for keys, reading in items:
        for candidate in {c for key in keys for c in by_key.get(key, ())}:
            out.setdefault(candidate, []).append(reading)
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
    by_key: Mapping[str, Sequence[str]],
    view: search_reads.SuggestView,
    served: Mapping[str, Any],
) -> dict[str, list[qs.Reading]]:
    """Countries (by name, kept to those the library holds), first-level regions and towns. A region the
    sentence named by one of its aliases is labelled with the alias, then the region in brackets. Only as the
    location policy names them: no town but under ``store``, none at all under ``drop``."""
    policy = await settings_repo.location_policy_in(session, project_id)
    if not serves_places(policy):
        return {}
    wanted = {c for candidates in by_key.values() for c in candidates}
    codes = {code: qs.folded(name) for code, name in COUNTRY_NAMES.items()}
    asked = [code for code, name in codes.items() if name in wanted]
    held = await search_reads.countries_held(session, project_id, asked, view)
    out: dict[str, list[qs.Reading]] = {}
    for code in sorted(held):
        key = country_key(code)
        reading = qs.Reading('place', key, country_name(code), 0, {'place': [key]})
        out.setdefault(codes[code], []).append(reading)
    found: list[tuple[Iterable[str], qs.Reading]] = []
    towns, regions = await reads.places(session, project_id, list(by_key), view)
    for r in regions:
        key = admin1_key(r.country, r.admin1_code)
        label = f'{r.name}, {country_name(r.country)}'
        aliases = dict(r.aliases)
        for hit in r.keys:
            shown = (
                str(served['place_alias']).format(alias=aliases[hit], region=label)
                if hit in aliases
                else label
            )
            reading = qs.Reading('place', key, shown, r.photos, {'place': [key]})
            found.append(((hit,), reading))
    for t in towns if serves_towns(policy) else ():
        key = locality_key(t.geonames_id)
        found.append((t.keys, qs.Reading('place', key, t.name, t.photos, {'place': [key]})))
    for candidate, readings in _keyed(found, by_key).items():
        out.setdefault(candidate, []).extend(readings)
    return out


async def _vocabulary(
    session: AsyncSession,
    project_id: uuid.UUID,
    by_key: Mapping[str, Sequence[str]],
    view: search_reads.SuggestView,
    hidden_classes: Sequence[str],
    served: Mapping[str, Any],
) -> dict[str, dict[str, list[qs.Reading]]]:
    """The people, places, albums, keywords and classes of the library the candidates ``by_key`` hit."""
    names = list(by_key)
    people = [
        (
            p.keys,
            qs.Reading(
                'person', person_wire(p.ident), p.name, p.photos, {'person': [person_wire(p.ident)]}
            ),
        )
        for p in await reads.people(session, project_id, names, view)
    ]
    albums = [
        (
            a.keys,
            qs.Reading('album', to_wire(a.ident), a.name, a.photos, {'album': to_wire(a.ident)}),
        )
        for a in await reads.albums(session, project_id, names, view)
    ]
    keywords = [
        (k.keys, qs.Reading('keyword', k.name, k.name, k.photos, {'keyword': [k.name]}))
        for k in await reads.keywords(session, project_id, names, view)
    ]
    classes = [
        (c.keys, qs.Reading('class', c.name, c.name, 0, {'class_name': [c.name]}))
        for c in await reads.classes(session, project_id, names, hidden_classes)
    ]
    return {
        'person': _keyed(people, by_key),
        'place': await _places(session, project_id, by_key, view, served),
        'album': _keyed(albums, by_key),
        'keyword': _keyed(keywords, by_key),
        'class': _keyed(classes, by_key),
    }


def _meaning_reader(
    loaded: document.LoadedSet | None, language: str, label_language: str
) -> Callable[[str], qs.Reading | None]:
    """The meaning a folded text names (name, label or phrase) in the language of the sentence; its chip
    is labelled in the library's language."""

    def named(text: str) -> qs.Reading | None:
        if loaded is None:
            return None
        name = document.named_by(loaded.body, text, language)
        if name is None:
            return None
        return qs.Reading(
            'meaning', name, document.label_of(loaded.entry(name), name, label_language)
        )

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
        applied=chip.applied,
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
    sentence: str,
    parsed: qs.Parsed,
    served: Mapping[str, Any],
    language: qs.Words,
    *,
    dropped: bool,
) -> Understood:
    chips = [_wire_chip(c, served) for c in parsed.chips]
    unsure = not chips and not dropped
    words = qs.without_little_words(sentence, language) if unsure else qs.join_words(parsed.words)
    return Understood(
        sentence=sentence,
        chips=chips,
        words=words or None,
        query=qs.search_text(sentence, parsed),
        filter=LibraryFilter(**qs.merge_terms(parsed.chips)),
        unsure=unsure,
        note=served['unsure_note'] if unsure else None,
        language=language.language,
    )


async def understand(
    session: AsyncSession, project_id: uuid.UUID, q: UnderstandQuery
) -> Understood:
    """The sentence ``q.q`` as chips, leftover words, the search text and the merged filter of the applied
    chips. ``q.drop`` takes chips away (their words return), ``q.pick`` chooses alternatives, ``q.apply``
    turns offered chips (keywords, classes, meanings aside) into filters. The sentence is read in its own language
    when it is one of the library's ``search_languages``, else in English."""
    return await _understand(session, project_id, q, None)


def _question_chip(chip: qq.QuestionChip, served: Mapping[str, Any]) -> QueryChip:
    words = served['question']
    label = {
        'favourite': lambda: str(words['favourite']),
        'text': lambda: str(words['text']).format(text=chip.typed),
        'media': lambda: str(words['media'][chip.value]),
        'colour': lambda: next(c.label for c in PALETTE if c.name == chip.value),
    }[chip.kind]()
    return QueryChip(
        chip_id=chip.chip_id,
        kind=chip.kind,
        label=label,
        typed=chip.typed,
        filter=LibraryFilter(**chip.terms),
        source='parser',
        applied=True,
    )


def _question_terms(chips: Sequence[qq.QuestionChip]) -> dict[str, Any]:
    """The question chips' terms as one AND: every quoted phrase must be read in the photo (the text search
    ANDs its phrases), any of the colours, the kind and the favourite."""
    out: dict[str, Any] = {}
    for chip in chips:
        for name, value in chip.terms.items():
            if name == 'text':
                out['text'] = f'{out[name]} {value}' if name in out else value
            elif name == 'colour':
                out['colour'] = [*out.get('colour', []), *value]
            else:
                out[name] = value
    return out


def _about(
    text: str | None, kept: Sequence[str], qw: qq.QuestionWords, words: qs.Words
) -> str | None:
    """The words a question is about: ``text`` and ``kept`` without the words that frame it."""
    typed = [t.typed for _, t in first_of_word(qs.split(text or ''))]
    return ' '.join(qq.without_ask_words([*typed, *kept], qw, words.little)) or None


async def understand_question(
    session: AsyncSession, project_id: uuid.UUID, question: str
) -> Understood:
    """A typed question as chips, by rules and the library's own names, never a model: the chips the
    question words file reads (favourites, a quoted phrase read in the picture, videos, a colour of the
    photo), then the sentence parser's chips over the rest (:func:`question_answer`)."""
    qw = qq.load_question_words(ENGLISH)
    if qw is None:
        msg = 'the English question words file is missing'
        raise RuntimeError(msg)
    read = qq.read_question(question, qw, qs.load_words(ENGLISH).any_words)
    # the rest is empty when every word of the question went to a chip of its own ("my favourites")
    rest = UnderstandQuery.model_construct(q=read.rest, drop=[], pick=[], apply=[])
    parsed, served, words = await _parsed(session, project_id, rest, None)
    return question_answer(question, read, parsed, served, words, qw)


def question_answer(
    question: str,
    read: qq.Question,
    parsed: qs.Parsed,
    served: Mapping[str, Any],
    words: qs.Words,
    qw: qq.QuestionWords,
) -> Understood:
    """The answer of a question from its read (:func:`~src.domain.query_question.read_question`) and the
    parse of its rest. The words that only frame the question (``can you show me``) leave the search
    words, so the meaning search ranks by what the question is about; every chip is applied but the parser's
    offered ones (a keyword, an object, a meaning)."""
    chips = [
        *(_question_chip(c, served) for c in read.chips),
        *(_wire_chip(c, served) for c in parsed.chips),
    ]
    unsure = not chips
    about = _about(question if unsure else qs.search_text(read.rest, parsed), read.kept, qw, words)
    left = qq.without_ask_words([*parsed.words, *read.kept], qw, words.little)
    return Understood(
        sentence=question,
        chips=chips,
        words=' '.join(left) or None,
        query=about,
        filter=LibraryFilter(**qs.merge_terms(parsed.chips), **_question_terms(read.chips)),
        unsure=unsure,
        note=served['unsure_note'] if unsure else None,
        language=words.language,
    )


async def model_words_in(
    session: AsyncSession, project_id: uuid.UUID, q: UnderstandQuery, language: str
) -> str | None:
    """What a model may read of ``q.q`` in ``language``: the sentence as typed without the names the parser
    resolved (:func:`src.domain.query_sentence.words_for_model`); ``None`` when nothing is left."""
    parsed, _served_words, _words = await _parsed(session, project_id, q, language)
    return qs.words_for_model(q.q, parsed)


def _sentence_language(
    values: settings.LibraryValues, sentence: str, without_names: str | None = None
) -> str:
    """The code of the words file the sentence is read in; ``without_names`` is the sentence with the names
    the library holds taken out, which stand in for it where it is read for a language."""
    if without_names is None or without_names == sentence:
        found = query_language(sentence, values.search_languages)
    else:
        found = query_language_without_names(sentence, without_names, values.search_languages)
    return found.code if found.chosen else ENGLISH


async def _read_names(
    session: AsyncSession,
    project_id: uuid.UUID,
    sentence: str,
    words: qs.Words,
    served: Mapping[str, Any],
) -> tuple[search_reads.SuggestView, dict[str, dict[str, list[qs.Reading]]]]:
    """The view rule and the vocabulary the runs of ``sentence`` hit, with the plural forms of ``words``."""
    by_key = await _by_key(session, qs.candidate_names(sentence, words))
    view_rows = await view_filter(session, project_id)
    view = search_reads.SuggestView(
        sorted(view_rows.hidden_persons), view_rows.where, view_rows.params
    )
    names_by_kind = await _vocabulary(
        session, project_id, by_key, view, sorted(view_rows.hidden_classes), served
    )
    return view, names_by_kind


async def _understand(
    session: AsyncSession, project_id: uuid.UUID, q: UnderstandQuery, language: str | None
) -> Understood:
    parsed, served, words = await _parsed(session, project_id, q, language)
    return _answer(q.q, parsed, served, words, dropped=bool(q.drop))


async def _parsed(
    session: AsyncSession, project_id: uuid.UUID, q: UnderstandQuery, language: str | None
) -> tuple[qs.Parsed, Mapping[str, Any], qs.Words]:
    """The parse of ``q.q`` (read in ``language``, else in the language it is detected in), the served words
    of the library's language and the words file the sentence was read in."""
    loaded = await document.load_set()
    async with project_tx(session, project_id):
        values = await settings.read_values(session, project_id)
        served = _served(values.language)
        words = qs.load_words(language or ENGLISH)
        view, names_by_kind = await _read_names(session, project_id, q.q, words, served)
        pairs = await reads.camera_pairs(session, project_id)
        ctx = qs.Context(
            settings.day_of(values),
            words,
            southern=await _hemisphere(session, values.home_place),
            first_year=FIRST_YEAR,
        )
        if language is None:
            # the names the library holds are read first (in English: a name has no plural), so that
            # they do not vote for a language
            voting = qs.without_names(q.q, qs.Vocabulary(names_by_kind, pairs), ctx)
            language = _sentence_language(values, q.q, voting)
            if language != ENGLISH:
                words = qs.load_words(language)
                ctx = replace(ctx, words=words)
                view, names_by_kind = await _read_names(session, project_id, q.q, words, served)
        vocab = qs.Vocabulary(
            names_by_kind, pairs, _meaning_reader(loaded, language or ENGLISH, values.language)
        )
        named = qs.matched_cameras(q.q, vocab, ctx)
        seen = await reads.cameras_in_view(
            session, project_id, named[: reads.CAMERA_CHECK_LIMIT], view
        )
    # a camera the sentence names stays only when a photo of it was seen in view (fail closed)
    unseen = set(named) - set(seen)
    kept = [p for p in pairs if p not in unseen]
    vocab = qs.Vocabulary(names_by_kind, kept, vocab.meaning_named, seen)
    parsed = await run_cpu(qs.parse, q.q, vocab, ctx, drop=q.drop, pick=q.pick, apply=q.apply)
    return parsed, served, ctx.words
