"""One typed sentence into chips and leftover words: the rules of the understood search.

Pure functions, no database, no model (chapter 10 INTERFACE section 3; the rules run RQ1 measured,
``docs/research/sentence_parser_eval.md``). The caller reads the library's vocabulary (people, places,
albums, keywords, classes, cameras) and passes it in as a :class:`Vocabulary`; this module folds the
sentence, finds every run of one to four words longest first, reads the dates by its own rules
(year, month, season, relative phrases against the library's day) and by ``dateparser`` for the
phrases they do not cover, claims each word once (kind order on a tie), joins ``or`` and
``not``/``without`` into one chip, and returns the chips and the words no chip took. Every word is in
a chip or in the leftover words (the little words of the language file are the one exception).

The concerns sit in their own modules, re-exported here so callers have one entry point:
``query_sentence_text`` (language file, folding, runs, vocabulary types), ``query_sentence_cameras``
and ``query_sentence_dates``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

from src.domain.query_sentence_cameras import CameraIndex, camera_index, camera_readings, make_key
from src.domain.query_sentence_dates import (
    accept_phrase,
    date_of,
    date_reading,
    dateparser_dates,
    dates_in,
    warm_dates,
    word_at,
)
from src.domain.query_sentence_text import (
    MAX_RUN,
    MAX_WORDS,
    PIECE,
    Context,
    Reading,
    Token,
    Vocabulary,
    Words,
    WordsError,
    candidate_names,
    candidates,
    first_of_word,
    fold,
    folded,
    join_words,
    load_words,
    shipped_languages,
    singular,
    split,
    typed,
    without_little_words,
    without_spans,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

KEYWORD_SUPPORT: Final = 5
"""The fewest photos a keyword may hold and still be a chip. A library imports the keywords its files carry,
many of them ordinary words on one to three photos (``blue``, ``park``, ``bench``); such a word would take the
span of a class or leave a plain word as a one-photo filter. Below this the word goes to the text search,
which reads keywords too (``src/db/queries/library_filter/text.py``), so no photo is lost. The floor of a
faceted search's minimum document count (Elasticsearch ``min_doc_count``, Solr ``facet.mincount``)."""
KIND_ORDER: Final = ('date', 'person', 'place', 'camera', 'album', 'keyword', 'class', 'meaning')

__all__ = [
    'KEYWORD_SUPPORT',
    'KIND_ORDER',
    'MAX_RUN',
    'MAX_WORDS',
    'CameraIndex',
    'Context',
    'Found',
    'Parsed',
    'ParsedChip',
    'Reading',
    'Token',
    'Vocabulary',
    'Words',
    'WordsError',
    'accept_phrase',
    'camera_index',
    'candidate_names',
    'candidates',
    'date_of',
    'dateparser_dates',
    'dates_in',
    'fold',
    'folded',
    'join_words',
    'load_words',
    'matched_cameras',
    'merge_terms',
    'parse',
    'rule_of',
    'search_text',
    'shipped_languages',
    'split',
    'warm_dates',
    'without_little_words',
    'without_names',
    'words_for_model',
]


def matched_cameras(text: str, vocab: Vocabulary, ctx: Context) -> list[tuple[str, str]]:
    """The (make, model) pairs any run of the sentence names: the ones the caller checks for a photo
    in view before they may become a chip."""
    cams = camera_index(vocab.cameras, ctx.words, vocab.camera_photos)
    words = [t.word for t in split(text)]
    pairs: set[tuple[str, str]] = set()
    for s, e in candidates(words):
        run = tuple(words[s:e])
        for key in cams.makes.get(run, ()):
            pairs.update((m, model) for m, model in vocab.cameras if make_key(m) == key)
        pairs.update(cams.prefixes.get(run, ()))
    return sorted(pairs)


def _readings(
    run: tuple[str, ...],
    vocab: Vocabulary,
    cams: CameraIndex,
    words: Words,
    before: Sequence[str],
    after: Sequence[str] = (),
) -> list[Reading]:
    """Every reading of one run apart from dates; the singular form counts for keywords, classes
    and meanings only. A lone function word of the language file (``or``, ``at``) reads as nothing: a
    library can hold a keyword called ``or`` (the metadata of a file), and it must not take the word that
    joins two chips."""
    if len(run) == 1 and run[0] in words.function_words:
        return []
    out: list[Reading] = []
    text = join_words(run)
    for kind in ('person', 'place'):
        out += vocab.names.get(kind, {}).get(text, [])
    out += camera_readings(run, cams, words, before, after)
    out += vocab.names.get('album', {}).get(text, [])
    for kind in ('keyword', 'class', 'meaning'):
        for variant in singular(run, words.plural_suffixes):
            joined = join_words(variant)
            if kind == 'meaning':
                meaning = vocab.meaning_named(joined)
                hits = [meaning] if meaning else []
            else:
                hits = list(vocab.names.get(kind, {}).get(joined, []))
                if kind == 'keyword':
                    hits = [h for h in hits if h.photos >= KEYWORD_SUPPORT]
            if hits:
                out += hits[:1]
                break
    return out


_NAMED_KINDS: Final = frozenset({'person', 'place', 'album', 'camera'})


def without_names(text: str, vocab: Vocabulary, ctx: Context) -> str:
    """``text`` minus the runs that name a person, place, album or camera of the library and are typed
    with a capital on every word: the words that vote for a language (:mod:`src.domain.query_language`).
    A name belongs to no language of the library (``Xiaomi shots of Ben`` was read as German), while a
    lower-case run, a keyword and an everyday word that is also a camera (``galaxy``) are ordinary words."""
    tokens = split(text)
    words = [t.word for t in tokens]
    cams = camera_index(vocab.cameras, ctx.words, vocab.camera_photos)
    taken = [False] * len(words)
    for s, e in candidates(words):
        if any(taken[s:e]) or not all(t.typed[:1].isupper() for t in tokens[s:e]):
            continue
        readings = _readings(tuple(words[s:e]), vocab, cams, ctx.words, ())
        if any(r.chip_kind in _NAMED_KINDS and not r.weak for r in readings):
            taken[s:e] = [True] * (e - s)
    return join_words(t.typed for t, gone in zip(tokens, taken, strict=True) if not gone)


def _phrase_dates(
    text: str, tokens: Sequence[Token], ctx: Context, own: Sequence[tuple[int, int, Reading]]
) -> list[tuple[int, int, Reading]]:
    """The phrases ``dateparser`` adds: confident ones that no own rule covers, trimmed of little
    words, never a span that starts after the library's day."""
    words = [t.word for t in tokens]
    little = ctx.words.little | {'the'}
    out: list[tuple[int, int, Reading]] = []
    for phrase, a, b in dateparser_dates(fold(text), ctx):
        if not accept_phrase(phrase, ctx.words) or a > ctx.today:
            continue
        ph = PIECE.findall(fold(phrase))
        while ph and ph[0] in little:
            ph.pop(0)
        while ph and ph[-1] in little:
            ph.pop()
        for i in range(len(words) - len(ph) + 1) if ph else ():
            end = i + len(ph)
            if words[i:end] == ph and not any(i < e and s < end for s, e, _ in (*own, *out)):
                out.append((i, end, date_reading(a, b)))
                break
    return out


# -------------------------------------------------------------- assembly


@dataclass(frozen=True)
class Found:
    """A span of the sentence one chip took: the reading kept, and the other readings it could
    have been (kind order, then more photos)."""

    start: int
    end: int
    reading: Reading
    alternatives: tuple[Reading, ...] = ()
    folded: tuple[tuple[int, int], ...] = ()
    """The spans of the second date or album chips folded into this one (with their ``or``)."""


def _is_town(reading: Reading) -> bool:
    return reading.kind == 'place' and reading.value.startswith('locality:')


def _rank(readings: Sequence[Reading], pick: frozenset[str]) -> list[Reading]:
    """One span's readings in the order they win: a reading that is only a guess last; then the kind;
    within the places, a town the library holds before a region or country (every reading of a span names
    its words exactly, so a town here is an exact name match: "Kyoto" is the city, the prefecture is the
    alternative, as geocoders rank them); then more photos."""
    order = {k: i for i, k in enumerate(KIND_ORDER)}
    ranked = sorted(
        readings, key=lambda r: (r.weak, order[r.chip_kind], not _is_town(r), -r.photos)
    )
    chosen = [r for r in ranked if r.chip_id in pick]
    return chosen + [r for r in ranked if r not in chosen]


def _claims(
    words: Sequence[str],
    vocab: Vocabulary,
    ctx: Context,
    dated: Sequence[tuple[int, int, Reading]],
    pick: frozenset[str],
) -> list[Found]:
    """Longest run first; one span's readings together; a claimed word is not matched again."""
    cams = camera_index(vocab.cameras, ctx.words, vocab.camera_photos)
    spans: dict[tuple[int, int], list[Reading]] = {}
    for s, e, reading in dated:
        spans.setdefault((s, e), []).append(reading)
    for s, e in candidates(words):
        readings = _readings(
            tuple(words[s:e]), vocab, cams, ctx.words, words[max(0, s - 2) : s], words[e : e + 2]
        )
        if readings:
            spans.setdefault((s, e), []).extend(readings)
    taken = [False] * len(words)
    found: list[Found] = []
    for (s, e), readings in sorted(
        spans.items(), key=lambda kv: (-(kv[0][1] - kv[0][0]), kv[0][0])
    ):
        if any(taken[s:e]):
            continue
        first, *rest = _rank(readings, pick)
        if first.weak and first.chip_id not in pick:
            continue  # an everyday word with no camera cue is a word, not a camera
        found.append(Found(s, e, first, tuple(rest)))
        taken[s:e] = [True] * (e - s)
    return sorted(found, key=lambda f: f.start)


@dataclass(frozen=True)
class ParsedChip:
    """One chip: its readings (one, or the parts of an ``or``/``not`` chip), its shape, the words as
    typed. ``shape`` is ``one``, ``any_people``, ``rule_any`` or ``rule_none``."""

    shape: str
    readings: tuple[Reading, ...]
    typed: str
    alternatives: tuple[Reading, ...] = ()
    spans: tuple[tuple[int, int], ...] = ()
    """The token spans of the sentence the chip took (its own, then the second date or album folded in)."""
    applied: bool = True
    """Whether its terms are in the filter: false for a chip only offered (see :func:`_offered`) until
    the person applies it."""

    @property
    def kind(self) -> str:
        if self.shape.startswith('rule'):
            return 'rule'
        return self.readings[0].chip_kind

    @property
    def rule(self) -> dict[str, Any] | None:
        """The ``library_rule/1`` of a rule chip, ``None`` for the other shapes."""
        if not self.shape.startswith('rule'):
            return None
        return rule_of('any' if self.shape == 'rule_any' else 'none', self.readings)

    @property
    def terms(self) -> dict[str, Any]:
        """The filter terms of the chip (a rule chip holds only ``rule``)."""
        if self.shape == 'any_people':
            return {'person_any': [r.value for r in self.readings]}
        if self.shape.startswith('rule'):
            return {'rule': json.dumps(self.rule, separators=(',', ':'), sort_keys=True)}
        return dict(self.readings[0].terms)

    @property
    def chip_id(self) -> str:
        if self.shape == 'any_people':
            return 'person:' + ','.join(r.value for r in self.readings)
        if self.shape.startswith('rule'):
            digest = hashlib.sha256(self.terms['rule'].encode()).hexdigest()
            return f'rule:{digest[:12]}'
        return self.readings[0].chip_id


_RULE_FIELD = {
    'person': 'person',
    'place': 'place',
    'keyword': 'keyword',
    'class_name': 'class_name',
    'camera_model': 'camera_model',
    'album': 'album',
}

_IN_FIELDS: Final = frozenset({'camera_model', 'album'})


def rule_of(match: str, parts: Sequence[Reading]) -> dict[str, Any] | None:
    """A ``library_rule/1`` that holds ``parts`` (any of them, or none of them), the values of one
    field together; ``None`` when a part has no rule field: a meaning is refused in a filter's
    rule (``filter_rule`` checks it as a smart album's rule). An album's term is one id, the rule's
    ``album`` value a list of them."""
    merged: dict[str, dict[str, Any]] = {}
    for part in parts:
        for name, value in part.terms.items():
            if name in _RULE_FIELD:
                op = 'in' if name in _IN_FIELDS else 'contains_any'
                cond = merged.setdefault(name, {'field': _RULE_FIELD[name], 'op': op, 'value': []})
                for v in [value] if isinstance(value, str) else value:
                    if v not in cond['value']:
                        cond['value'].append(v)
            elif name == 'taken_from':
                merged['taken_at'] = {
                    'field': 'taken_at',
                    'op': 'between',
                    'value': [part.terms['taken_from'], part.terms['taken_to']],
                }
            elif name != 'taken_to':
                return None
        if not part.terms:
            return None
    return {'match': match, 'rules': list(merged.values())}


_ALL_OF = ('person', 'class_name', 'keyword')
_ANY_OF = ('place', 'camera_model', 'person_any')


def merge_terms(chips: Sequence[ParsedChip]) -> dict[str, Any]:
    """The applied chips' filter terms as one flat AND (INTERFACE section 3): person, class and keyword
    hold all of their values, place and camera any of them, a date or an album one value; several rule
    chips are ANDed as groups. An offered chip adds nothing."""
    out: dict[str, Any] = {}
    rules: list[Any] = []
    for chip in (c for c in chips if c.applied):
        for name, value in chip.terms.items():
            if name in (*_ALL_OF, *_ANY_OF):
                out[name] = [*out.get(name, []), *(v for v in value if v not in out.get(name, []))]
            elif name == 'rule':
                rules.append(json.loads(value))
            else:
                out[name] = value
    if len(rules) == 1:
        out['rule'] = json.dumps(rules[0], separators=(',', ':'), sort_keys=True)
    elif rules:
        groups = {'match': 'all', 'rules': [{'group': r} for r in rules]}
        out['rule'] = json.dumps(groups, separators=(',', ':'), sort_keys=True)
    return out


@dataclass(frozen=True)
class Parsed:
    """The chips and the leftover words (as typed, in order)."""

    chips: tuple[ParsedChip, ...]
    words: tuple[str, ...]


def _fold_seconds(words: Sequence[str], found: Sequence[Found], ctx: Context) -> list[Found]:
    """A second date or album chip becomes an alternative of the first; its words (and the ``or``
    before it) go with the first chip."""
    first: dict[str, int] = {}
    out: list[Found] = []
    for f in found:
        kind = f.reading.chip_kind
        if kind in ('date', 'album'):
            if kind in first:
                keep = out[first[kind]]
                lo = f.start - 1 if word_at(words, f.start - 1) in ctx.words.any_words else f.start
                out[first[kind]] = replace(
                    keep,
                    alternatives=(*keep.alternatives, f.reading),
                    folded=(*keep.folded, (lo, f.end)),
                )
                continue
            first[kind] = len(out)
        out.append(f)
    return out


def _chains(words: Sequence[str], found: Sequence[Found], ctx: Context) -> list[list[Found]]:
    chains: list[list[Found]] = []
    for f in found:
        if (
            chains
            and f.start - chains[-1][-1].end == 1
            and words[f.start - 1] in ctx.words.any_words
        ):
            chains[-1].append(f)
        else:
            chains.append([f])
    return chains


def _negator(words: Sequence[str], chain: Sequence[Found], ctx: Context) -> int | None:
    """The ``not`` or ``without`` before the chain (little words may stand between)."""
    j = chain[0].start - 1
    while j >= 0 and words[j] in ctx.words.little:
        j -= 1
    return j if j >= 0 and words[j] in ctx.words.none_words else None


def _shape(chain: Sequence[Found], *, negated: bool) -> tuple[list[tuple[str, list[Found]]], bool]:
    """The chips of a chain as (shape, parts), and whether the chain's ``or`` and ``not`` words are
    taken. A chain no rule can hold (a meaning inside an ``or`` or after ``not``) gives no
    chip at all: a flat chip would search the opposite of the sentence, so its words stay words."""
    readings = [f.reading for f in chain]
    kinds = {f.reading.chip_kind for f in chain}
    singles = [('one', [f]) for f in chain]
    if negated:
        if rule_of('none', readings):
            return [('rule_none', list(chain))], True
        return [], False
    if len(chain) == 1:
        return singles, False
    if kinds == {'person'}:
        return [('any_people', list(chain))], True
    if kinds in ({'place'}, {'camera'}):
        return singles, True
    if rule_of('any', readings):
        return [('rule_any', list(chain))], True
    return [], False


_SOFT_KINDS: Final = frozenset({'keyword', 'class'})


def _offered(shape: str, readings: Sequence[Reading]) -> bool:
    """Whether a chip is a suggestion, not a filter, until the person applies it: a keyword or a class (or an
    any-of of nothing else) and a meaning. A negation is never offered: a text embedding cannot exclude (a query
    "without dogs" ranks dogs higher), so what the person excluded filters. A keyword imported from a file sits on a few photos and the detector
    misses objects, so filtering by one drops the photo a caption names (w9 replay of 500 captions: 81 of 81
    keyword chips and 30 of 124 class chips excluded the target); the ranking of the words carries the concept
    instead. Hybrid search keeps hard filters for exact references: a person, a place, a date, a camera, an
    album."""
    if shape == 'rule_none':
        return False
    if shape == 'one' and readings[0].chip_kind == 'meaning':
        return True
    return all(r.chip_kind in _SOFT_KINDS for r in readings)


def _assemble(
    tokens: Sequence[Token],
    found: Sequence[Found],
    ctx: Context,
    drop: frozenset[str],
    apply: frozenset[str],
) -> Parsed:
    words = [t.word for t in tokens]
    used = [False] * len(words)
    claimed = [False] * len(words)
    chips: list[ParsedChip] = []
    for chain in _chains(words, _fold_seconds(words, found, ctx), ctx):
        neg = _negator(words, chain, ctx)
        shapes, consumed = _shape(chain, negated=neg is not None)
        for k, (shape, parts) in enumerate(shapes):
            joined = consumed and shape == 'one' and k > 0  # the second of ``Italy or France``
            lo = parts[0].start - 1 if joined else parts[0].start
            if neg is not None and shape == 'rule_none':
                lo = neg
            while lo > 0 and words[lo - 1] in ctx.words.little and not claimed[lo - 1]:
                lo -= 1
            hi = parts[-1].end
            extra = [span for p in parts for span in p.folded]
            said = join_words([typed(tokens[lo:hi]), *(typed(tokens[a:b]) for a, b in extra)])
            readings = tuple(p.reading for p in parts)
            chip = ParsedChip(
                shape,
                readings,
                said,
                parts[0].alternatives if shape == 'one' else (),
                ((lo, hi), *extra),
            )
            if _offered(shape, readings):
                # a meaning has no terms to apply: its words stay in the search
                turned = chip.chip_id in apply and readings[0].chip_kind != 'meaning'
                chip = replace(chip, applied=turned)
            claimed[lo:hi] = [True] * (hi - lo)
            if chip.chip_id in drop:
                continue
            chips.append(chip)
            for p in parts:
                if p.reading.kind != 'meaning':
                    used[p.start : p.end] = [True] * (p.end - p.start)
            for lo2, hi2 in extra:
                used[lo2:hi2] = [True] * (hi2 - lo2)
            if joined:
                used[parts[0].start - 1] = True
            elif consumed and shape != 'one':
                for a, b in itertools.pairwise(parts):
                    if b.start - a.end == 1:
                        used[a.end] = True
                if neg is not None:
                    used[neg] = True
    left = [t for i, t in first_of_word(tokens) if not used[i] and words[i] not in ctx.words.little]
    return Parsed(tuple(chips), tuple(t.typed for t in left))


def _typed_outside(text: str, spans: Iterable[tuple[int, int]]) -> str:
    """``text`` as typed without the words of the token ``spans``."""
    tokens = split(text)
    hidden = [False] * len(tokens)
    for lo, hi in spans:
        hidden[lo:hi] = [True] * (hi - lo)
    return join_words(t.typed for i, t in first_of_word(tokens) if not hidden[i])


_COMMON_KINDS: Final = frozenset({'class', 'meaning'})
"""The chips that name a word of the language, not something of the library: a model may read them."""


def words_for_model(text: str, parsed: Parsed) -> str | None:
    """``text`` as typed without the words of every chip that names something of the library (a person, a
    place, an album, a keyword, a camera, a date): what a model may read of a search (INTERFACE section 7: a
    name the parser resolved never reaches a model; the words it did not resolve go as typed). The little words
    and the words of a class or a meaning stay, so a translator reads a sentence, not a list of words (run
    RQ4 measured its recall on the whole caption); ``None`` when nothing is left. Not the text of the
    search: :func:`search_text` takes out the applied chips instead. The sentence keeps its punctuation (a
    clause mark is the only break in Chinese), cut only where a chip was."""
    named = (c for c in parsed.chips if not all(r.chip_kind in _COMMON_KINDS for r in c.readings))
    cut = without_spans(text, split(text), (span for c in named for span in c.spans))
    return cut or None


def search_text(text: str, parsed: Parsed) -> str | None:
    """The words the text search of a sentence runs: ``text`` as typed without the words of the applied chips
    (the filter holds their terms), so the little words and the words of an offered chip stay and the ranking
    carries them (hybrid search: hard filters for exact references, the rest in the query). A sentence with
    no applied chip is searched as typed, a phrase in quotes included; ``None`` when nothing is left."""
    spans = [span for c in parsed.chips if c.applied for span in c.spans]
    if not spans:
        return text.strip() or None
    return _typed_outside(text, spans) or None


def parse(
    text: str,
    vocab: Vocabulary,
    ctx: Context,
    *,
    drop: Iterable[str] = (),
    pick: Iterable[str] = (),
    apply: Iterable[str] = (),
) -> Parsed:
    """One sentence into chips and leftover words. ``drop`` names chips taken away (their words
    return to the leftover words, and nothing else takes the span); ``pick`` names the alternatives
    chosen in place of the reading first taken; ``apply`` names offered chips the person turned into
    filters (an id that is no offered chip of this sentence changes nothing)."""
    tokens = split(text)
    words = [t.word for t in tokens]
    dated = dates_in(words[:MAX_WORDS], ctx)
    dated += _phrase_dates(text, tokens, ctx, dated)
    found = _claims(words, vocab, ctx, dated, frozenset(pick))
    return _assemble(tokens, found, ctx, frozenset(drop), frozenset(apply))
