"""Match keys for a box's text: the compact form and the confusable-folded form.

``text_norm`` is the reading with every character that is not a letter or a digit removed, accents
folded and upper-cased -- the same chain the retired items index applied at write time:
``pattern_replace`` char filter, then the
``asciifolding`` and ``uppercase`` token filters. ``text_fold`` is ``text_norm`` after the
profile's confusable map (O to 0 and the like). The map is per profile and the index analysis is
fixed per index, so it is applied here, never in the store. Both are storage-only match keys.

"""

from __future__ import annotations

import functools
import math
import re
import sys
import unicodedata
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

from rapidfuzz.distance import Levenshtein

from src.config.library_plates import PLATE_LOOKALIKES


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Mapping, Sequence

# How a plate-text search matches a box's reading (``region_text_search``).
TextMatch = Literal['exact', 'fuzzy', 'fragment']


def _ascii_fold(ch: str) -> str:
    """Drop the accents of one precomposed letter (``asciifolding`` for Latin letters)."""
    decomposed = unicodedata.normalize('NFKD', ch)
    return ''.join(c for c in decomposed if not unicodedata.combining(c))


def normalize(text: str) -> str:
    """The ``text_norm`` of a reading."""
    kept = (ch for ch in text if ch.isalpha() or ch.isdecimal())
    return ''.join(_ascii_fold(ch) for ch in kept).upper()


def fold(text: str, confusables: Mapping[str, str]) -> str:
    """The ``text_fold`` of a reading: ``normalize`` then the profile's confusable map.

    The map keys and values are upper-case characters; it is validated idempotent
    (``confusables_issue``), so folding twice changes nothing.
    """
    return ''.join(confusables.get(ch, ch) for ch in normalize(text))


_LOOKALIKE_TABLE: Final = str.maketrans(PLATE_LOOKALIKES)


def lookalike_key(fold_text: str) -> str:
    """The look-alike search key of a folded plate: each letter of ``PLATE_LOOKALIKES`` replaced by its digit.

    The SQL twin is ``txt.lookalike_key``, ``translate`` over the same eight letters; both act on a string the fold
    already produced, so they agree on every input. A search compares keys, an entry is never merged by one.
    """
    return fold_text.translate(_LOOKALIKE_TABLE)


def match_fields(text: str | None, confusables: Mapping[str, str]) -> dict[str, str | None]:
    """The storage-only match keys written next to ``text``; both ``None`` for no usable text."""
    norm = normalize(text) if text else ''
    if not norm:
        return {'text_norm': None, 'text_fold': None}
    return {'text_norm': norm, 'text_fold': fold(norm, confusables)}


TIER_CONFIDENT = 'confident'
TIER_PARTIAL = 'partial'
TIER_NONE = 'none'
TEXT_TIERS: tuple[str, ...] = (TIER_CONFIDENT, TIER_PARTIAL, TIER_NONE)


def text_tier(text: str | None, conf_char_min: float | None, confident_char_min: float) -> str:
    """The confidence tier of one reading (run R7's rule, ``assign_tier`` of
    ``scripts/research/plates/score.py``): ``none`` for no text, ``confident`` when the weakest
    character is at least ``confident_char_min``, else ``partial``. A cut of 0.0 is the profile's
    "no confident tier", and a reading with no per-character probability (a VLM's) is never confident.
    """
    if not text or not text.strip():
        return TIER_NONE
    if (
        confident_char_min > 0.0
        and conf_char_min is not None
        and conf_char_min >= confident_char_min
    ):
        return TIER_CONFIDENT
    return TIER_PARTIAL


def ocr_reading_row(
    *,
    row_reader: str,
    text: str,
    text_raw: str | None,
    text_frame: str | None,
    confidence: float | None,
    conf_char_min: float | None,
    tier: str,
    reader: str,
    reader_version: str,
    run_id: uuid.UUID | None,
) -> dict[str, Any]:
    """The ``box_texts`` row of one OCR-family reading, without ``analyser_id``: ``row_reader`` is the
    row's ``reader`` (``ocr`` for PP-OCR, ``line_reader`` for the dedicated line reader) and
    ``analyser`` names the ``text_reader`` analyser (the model and its version) that the writer
    resolves to a key.

    The one builder of the row: the region worker's write and the text re-read job both use it.
    """
    return {
        'reader': row_reader,
        'text': text,
        'invalid': None,
        'text_raw': text_raw,
        'text_frame': text_frame,
        'confidence': confidence,
        'conf_char_min': conf_char_min,
        'tier': tier,
        'run_id': run_id,
        'analyser': ('text_reader', reader, reader_version),
    }


FRAGMENT_MIN_CHARS = 3
"""pg_trgm extracts no trigram from a shorter fragment, so its search would read every row."""
VARIANT_MAX_ALPHABET = 40
VARIANT_MAX_KEY = 12
NEAR_MIN_KEY = 3
"""The shortest key the two-edit probe takes (``txt.near_folds``): a shorter one is within two edits of
nearly every fold."""
NEAR_MAX_EDITS = 2
"""The most edits ``txt.deletion_keys`` keys for: the deletion neighbourhood of a fold token."""


class TextTooShortError(ValueError):
    """A fragment search key under :data:`FRAGMENT_MIN_CHARS` characters (400 ``text_too_short``)."""

    code = 'text_too_short'


def fragment_key(text: str, confusables: Mapping[str, str]) -> str:
    """The folded fragment to search for.

    Raises:
        TextTooShortError: fewer than :data:`FRAGMENT_MIN_CHARS` characters are left after the fold.
    """
    key = fold(text, confusables)
    if len(key) < FRAGMENT_MIN_CHARS:
        msg = f'a text fragment needs at least {FRAGMENT_MIN_CHARS} letters or digits'
        raise TextTooShortError(msg)
    return key


@functools.lru_cache(maxsize=32)
def _alphabet(charset: str, confusable_keys: frozenset[str]) -> frozenset[str] | None:
    allowed = re.compile(charset)
    found: set[str] = set()
    for point in range(sys.maxunicode + 1):
        ch = chr(point)
        if ch in confusable_keys or not allowed.fullmatch(ch) or normalize(ch) != ch:
            continue
        found.add(ch)
        if len(found) > VARIANT_MAX_ALPHABET:
            return None
    return frozenset(found)


def variant_alphabet(charset: str, confusables: Mapping[str, str]) -> frozenset[str] | None:
    """The alphabet ``A`` of a profile's stored folds, or ``None`` when the variant list does not
    apply: no ``charset`` (every non-space character is kept), or more than
    :data:`VARIANT_MAX_ALPHABET` characters. ``A`` holds the characters ``c`` with
    ``fold(c) == c`` (a letter or decimal digit ``normalize`` keeps unchanged, not a confusable
    key) that the one-character regex ``charset`` matches."""
    if not charset:
        return None
    return _alphabet(charset, frozenset(confusables))


def distance1_variants(key: str, alphabet: frozenset[str] | None) -> list[str] | None:
    """Every string over ``alphabet`` at Damerau-Levenshtein distance at most 1 from ``key``
    (substitutions, insertions, deletions, adjacent transpositions, and ``key`` itself), sorted;
    an empty string is never a stored fold, so it is left out. ``None`` when the list does not
    apply (no alphabet, or ``key`` longer than :data:`VARIANT_MAX_KEY`): the caller takes the
    trigram form. A stored fold holding a character outside ``alphabet`` is not found here."""
    if alphabet is None or len(key) > VARIANT_MAX_KEY:
        return None
    letters = sorted(alphabet)
    out = {key}
    for i in range(len(key) + 1):
        out.update(key[:i] + c + key[i:] for c in letters)
        if i < len(key):
            out.update(key[:i] + c + key[i + 1 :] for c in letters)
            out.add(key[:i] + key[i + 1 :])
        if i < len(key) - 1:
            out.add(key[:i] + key[i + 1] + key[i] + key[i + 2 :])
    out.discard('')
    return sorted(out)


TRIGRAM_FLOOR = 0.1
"""The lowest threshold ``txt.fuzzy_items`` takes (``src/db/sql/txt_search.sql``)."""
TRIGRAM_MIN_KEY = 4
"""The shortest key of the trigram form: every key of 4 to 7 characters has a threshold at or above
:data:`TRIGRAM_FLOOR` (``tests/domain/test_fuzzy_threshold.py`` checks every one); a key of 1 to 3
characters has a one-edit variant that shares no trigram with it."""
_FRESH = '#'
"""Stands for any character outside the key in :func:`_key_shape`; no fold holds it."""


class FuzzyNotSupportedError(ValueError):
    """A fuzzy key the trigram form cannot search without missing a match (400
    ``fuzzy_not_supported``): the profile has no closed alphabet and the key is too short."""

    code = 'fuzzy_not_supported'


def _word_trigrams(text: str) -> list[str]:
    """pg_trgm's trigrams in order: each word lower-cased, two spaces before, one after."""
    out: list[str] = []
    for word in text.lower().split():
        padded = f'  {word} '
        out.extend(padded[i : i + 3] for i in range(len(padded) - 2))
    return out


def _union_share(count: int, len1: int, len2: int) -> float:
    return count / (len1 + len2 - count)


def word_similarity(key: str, target: str) -> float:
    """pg_trgm 18's ``word_similarity(key, target)``: the greatest share of trigrams between the
    key and a continuous extent of the target's trigrams, as ``count / (len1 + len2 - count)``
    (``DIVUNION``). A transcription of ``iterate_word_similarity`` in ``contrib/pg_trgm/trgm_op.c``,
    for keys and targets of letters and digits joined by spaces (every stored fold is one)."""
    wanted = set(_word_trigrams(key))
    seq = _word_trigrams(target)
    ulen1 = len(wanted)
    lastpos: dict[str, int] = {}
    ulen2 = count = 0
    lower = -1
    best = 0.0
    for i, trg in enumerate(seq):
        if lower >= 0 or trg in wanted:
            if trg not in lastpos:
                ulen2 += 1
                count += trg in wanted
            lastpos[trg] = i
        if trg not in wanted:
            continue
        if lower == -1:
            lower, ulen2 = i, 1
        prev_lower = lower
        cur, ulen2, lower, count = _best_lower(
            seq, wanted, lastpos, (lower, i), (ulen1, ulen2, count)
        )
        best = max(best, cur)
        for pos in range(prev_lower, lower):
            if lastpos.get(seq[pos]) == pos:
                del lastpos[seq[pos]]
    return best


def _best_lower(
    seq: list[str],
    wanted: set[str],
    lastpos: dict[str, int],
    bounds: tuple[int, int],
    lens: tuple[int, int, int],
) -> tuple[float, int, int, int]:
    """The inner loop of ``iterate_word_similarity``: move the extent's lower end right while the
    share grows. Returns ``(share, ulen2, lower, count)``."""
    lower, upper = bounds
    ulen1, ulen2, count = lens
    cur = _union_share(count, ulen1, ulen2)
    tmp_ulen2, tmp_count = ulen2, count
    for pos in range(lower, upper + 1):
        share = _union_share(tmp_count, ulen1, tmp_ulen2)
        if share > cur:
            cur, ulen2, lower, count = share, tmp_ulen2, pos, tmp_count
        if lastpos.get(seq[pos]) == pos:
            tmp_ulen2 -= 1
            tmp_count -= seq[pos] in wanted
    return cur, ulen2, lower, count


def _key_shape(key: str) -> str:
    """The key with its characters renamed in order of first appearance (``A``, ``B``, ...).
    The share of trigrams only compares characters, so it is the same for every key of one shape."""
    names: dict[str, str] = {}
    return ''.join(names.setdefault(ch, chr(ord('A') + len(names))) for ch in key.lower())


@functools.lru_cache(maxsize=1024)
def _shape_threshold(shape: str) -> float:
    letters = frozenset(shape) | {_FRESH}
    variants = distance1_variants(shape, letters) or []
    return min(word_similarity(shape, v) for v in variants)


def trigram_threshold(key: str) -> float:
    """The word-similarity threshold of the trigram fuzzy form for ``key``: the least share of any
    stored word at distance at most 1 from it, rounded down to 4 decimals (the database compares a
    ``real``), so ``key <% folds`` finds every such word. A variant that brings in a character not
    in the key shares as much as any other such character does, so one stand-in covers them all.

    Raises:
        FuzzyNotSupportedError: the key is shorter than :data:`TRIGRAM_MIN_KEY`, longer than
            :data:`VARIANT_MAX_KEY`, or its threshold falls under :data:`TRIGRAM_FLOOR`.
    """
    n = len(key)
    if TRIGRAM_MIN_KEY <= n <= VARIANT_MAX_KEY:
        threshold = math.floor(_shape_threshold(_key_shape(key)) * 10_000) / 10_000
        if threshold >= TRIGRAM_FLOOR:
            return threshold
    msg = (
        f'fuzzy search on a profile without text_charset needs a key of {TRIGRAM_MIN_KEY} to '
        f'{VARIANT_MAX_KEY} letters or digits whose one-edit variants all share trigrams with it; '
        f'{key!r} has {n}'
    )
    raise FuzzyNotSupportedError(msg)


@dataclass(frozen=True)
class BoxTextQuery:
    """How one box-text search reads ``box_state`` (15b section 8, the match table).

    A search is made by look-alike key (:func:`lookalike_key`: plan 15 section 4.6), so ``O`` finds ``0`` and two
    stored folds with one key both match. Exactly one form is set. ``keys``, the keys that match, which the caller
    turns into the stored folds that hold them (``folds``); ``folds``, the stored folds that match, compared by
    equality (X33; an empty tuple matches nothing); ``fragment``, a fragment key of at least
    :data:`FRAGMENT_MIN_CHARS` characters; ``trigram``, ``(key, threshold)`` for the trigram fuzzy form, whose
    candidates the caller reads and keeps with :func:`kept_folds` into ``folds``; ``near``, ``(key, edits)`` for the
    deletion-key probe, whose key tokens the caller turns into folds.
    """

    keys: tuple[str, ...] | None = None
    folds: tuple[str, ...] | None = None
    fragment: str | None = None
    trigram: tuple[str, float] | None = None
    near: tuple[str, int] | None = None


def box_text_query(
    text: str,
    match: TextMatch,
    confusables: Mapping[str, str],
    charset: str,
    *,
    max_edits: int = 1,
) -> BoxTextQuery:
    """The query form of one search under a profile's confusable map and ``text_charset``.

    ``fuzzy`` takes the variant list when the profile's alphabet is closed (every key of 1 to
    :data:`VARIANT_MAX_KEY` characters), else the trigram form. ``max_edits=2`` (the library's
    plate search) asks the deletion-key probe instead, for a key of :data:`NEAR_MIN_KEY` to
    :data:`VARIANT_MAX_KEY` characters; the edit budget changes only the ``fuzzy`` form.

    Raises:
        TextTooShortError: a fragment under :data:`FRAGMENT_MIN_CHARS` characters.
        FuzzyNotSupportedError: an open-alphabet fuzzy key :func:`trigram_threshold` refuses, or a
            two-edit key outside the probe's lengths.
        ValueError: no letter or digit is left after the fold, or ``max_edits`` is not 1 or 2.
    """
    if max_edits not in range(1, NEAR_MAX_EDITS + 1):
        msg = f'max_edits must be 1 or {NEAR_MAX_EDITS}, not {max_edits}'
        raise ValueError(msg)
    if match == 'fragment':
        return BoxTextQuery(fragment=lookalike_key(fragment_key(text, confusables)))
    strict = fold(text, confusables)
    if not strict:
        msg = 'text must contain a letter or digit'
        raise ValueError(msg)
    key = lookalike_key(strict)
    if match == 'exact':
        return BoxTextQuery(keys=(key,))
    if max_edits == NEAR_MAX_EDITS:
        if not NEAR_MIN_KEY <= len(key) <= VARIANT_MAX_KEY:
            msg = (
                f'a search with {NEAR_MAX_EDITS} wrong characters needs a key of {NEAR_MIN_KEY} to '
                f'{VARIANT_MAX_KEY} letters or digits; {key!r} has {len(key)}'
            )
            raise FuzzyNotSupportedError(msg)
        return BoxTextQuery(near=(key, max_edits))
    variants = distance1_variants(strict, variant_alphabet(charset, confusables))
    if variants is not None:
        return BoxTextQuery(keys=tuple(sorted({lookalike_key(v) for v in variants})))
    return BoxTextQuery(trigram=(key, trigram_threshold(key)))


def kept_folds(key: str, candidates: Iterable[str]) -> tuple[str, ...]:
    """The trigram form's keep step: the candidate folds whose key is within distance 1 of ``key``, sorted."""
    return tuple(sorted({c for c in candidates if within_distance1(key, lookalike_key(c))}))


def within_distance1(a: str, b: str) -> bool:
    """Whether ``a`` and ``b`` are at optimal-string-alignment distance at most 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        i, j = diff[0], diff[-1]
        return len(diff) == 2 and j == i + 1 and a[i] == b[j] and a[j] == b[i]
    short, long_ = (a, b) if la < lb else (b, a)
    i = next((k for k in range(len(short)) if short[k] != long_[k]), len(short))
    return short[i:] == long_[i + 1 :]


def confusables_issue(confusables: Mapping[str, str], charset: str) -> str | None:
    """Why a confusable map is not valid, or ``None``.

    Every key and value is one character, no value is also a key (so the fold is idempotent), and
    when the profile has a ``charset`` regex every value matches it (closed over the charset).
    """
    if not confusables:
        return None
    try:
        allowed = re.compile(charset) if charset else None
    except re.error:
        # An invalid charset is reported by its own check.
        allowed = None
    for key, value in confusables.items():
        if len(key) != 1 or len(value) != 1:
            return f'{key!r}: {value!r} must map one character to one character'
        if value in confusables:
            return (
                f'{key!r} -> {value!r}: {value!r} is also a key, the fold would not be idempotent'
            )
        if allowed is not None and not allowed.fullmatch(value):
            return f'{key!r} -> {value!r}: the target is outside text_charset'
    return None


# ---- the vote over the frames of one object ----------------------------------------------------------
#
# Method: the "medoid alignment vote". UFPR-ALPR (https://arxiv.org/abs/1802.09567) reports the gain of
# a vote over several frames of one vehicle. Every reading is aligned to the medoid reading with
# Levenshtein opcodes (RapidFuzz, https://rapidfuzz.github.io/RapidFuzz/Usage/distance/Levenshtein.html),
# each slot of the medoid is decided by the summed confidence of the characters aligned to it, and a
# slot that most of the weight leaves empty is dropped. A tie is decided by the best single frame.
# Ported from run R7's script (docs/research/plate_reading_eval.md), whose tests moved with it.


@dataclass(frozen=True)
class VoteReading:
    """One reading of one frame: its normalized text and how sure the reader was.

    ``char_probs`` (one per character) is optional; a reader that gives only a line score sets
    ``conf_min`` and ``conf_mean`` to it and every character then weighs the same.
    """

    text: str
    conf_min: float
    conf_mean: float
    char_probs: tuple[float, ...] | None = None

    def weight(self, index: int) -> float:
        if self.char_probs is not None and index < len(self.char_probs):
            return self.char_probs[index]
        return self.conf_mean


@dataclass(frozen=True)
class VoteResult:
    text: str
    n_readings: int
    used_fallback: bool


def best_single_frame(readings: Sequence[VoteReading]) -> VoteReading:
    """The reading with the highest character minimum (ties: highest mean, then the first)."""
    if not readings:
        raise ValueError('no readings')
    best = readings[0]
    for r in readings[1:]:
        if (r.conf_min, r.conf_mean) > (best.conf_min, best.conf_mean):
            best = r
    return best


def _medoid(readings: Sequence[VoteReading]) -> int:
    """Index of the reading with the least summed edit distance to the others (ties: the best frame)."""
    best_i = 0
    best_key: tuple[int, float, float] | None = None
    for i, a in enumerate(readings):
        total = sum(Levenshtein.distance(a.text, b.text) for j, b in enumerate(readings) if j != i)
        key = (total, -a.conf_min, -a.conf_mean)
        if best_key is None or key < best_key:
            best_i, best_key = i, key
    return best_i


def _slots(
    center: VoteReading, readings: Sequence[VoteReading]
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Votes per medoid slot (``cells``) and per gap before each slot and after the last (``gaps``)."""
    n = len(center.text)
    cells: list[dict[str, float]] = [defaultdict(float) for _ in range(n)]
    gaps: list[dict[str, float]] = [defaultdict(float) for _ in range(n + 1)]
    for r in readings:
        for op in Levenshtein.opcodes(center.text, r.text):
            if op.tag in ('equal', 'replace'):
                width = min(op.src_end - op.src_start, op.dest_end - op.dest_start)
                for k in range(width):
                    cells[op.src_start + k][r.text[op.dest_start + k]] += r.weight(
                        op.dest_start + k
                    )
                for k in range(width, op.src_end - op.src_start):  # medoid slots this reading lacks
                    cells[op.src_start + k][''] += r.conf_mean
                for k in range(
                    width, op.dest_end - op.dest_start
                ):  # extra characters of the reading
                    gaps[op.src_end][r.text[op.dest_start + k]] += r.weight(op.dest_start + k)
            elif op.tag == 'delete':
                for k in range(op.src_start, op.src_end):
                    cells[k][''] += r.conf_mean
            else:  # insert
                for k in range(op.dest_start, op.dest_end):
                    gaps[op.src_start][r.text[k]] += r.weight(k)
    return cells, gaps


def _winner(votes: Mapping[str, float]) -> tuple[str, bool]:
    """The character with the most weight and whether the top two were tied."""
    ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
    tied = len(ranked) > 1 and ranked[0][1] == ranked[1][1]
    return ranked[0][0], tied


def confidence_weighted_vote(readings: Sequence[VoteReading]) -> VoteResult:
    """One reading for the group; the best single frame when one reading is given or a slot is tied."""
    if not readings:
        raise ValueError('no readings')
    best = best_single_frame(readings)
    if len(readings) == 1:
        return VoteResult(best.text, 1, True)
    center = readings[_medoid(readings)]
    cells, gaps = _slots(center, readings)
    total = sum(r.conf_mean for r in readings)
    out: list[str] = []
    for i in range(len(center.text) + 1):
        gap = gaps[i]
        if gap:
            # an extra character is kept only when more than half of the weight supports it
            top, weight = max(gap.items(), key=lambda kv: (kv[1], kv[0]))
            if weight > total / 2:
                out.append(top)
        if i < len(center.text):
            char, tied = _winner(cells[i])
            if tied:
                return VoteResult(best.text, len(readings), True)
            out.append(char)
    return VoteResult(''.join(out), len(readings), False)


class TypedReadingsDisagreeError(ValueError):
    """The members a person typed give more than one text, so the group has no decided reading."""


@dataclass(frozen=True)
class GroupVote:
    """What a group of frames agreed on. ``typed`` is true when a person's reading decided it."""

    text: str
    n_frames: int
    n_agree: int
    conf_char_min: float | None
    confidence: float | None
    typed: bool


def decide_vote(
    method: str, readings: Sequence[VoteReading], typed: Sequence[str], *, min_frames: int
) -> GroupVote | None:
    """The reading of one group, or ``None`` for the method ``off`` or fewer than ``min_frames``
    frames. ``readings`` are the machine frames; ``typed`` the normalized texts of the frames a
    person typed. A typed text is final: it decides the group, and no vote out-votes it.

    Raises:
        TypedReadingsDisagreeError: the typed members are not all the same text.
    """
    if method == 'off':
        return None
    texts = set(typed)
    if len(texts) > 1:
        raise TypedReadingsDisagreeError
    n_frames = len(readings) + len(typed)
    if n_frames < min_frames or n_frames == 0:
        return None
    if texts:
        (text,) = texts
    elif method == 'best_frame':
        text = best_single_frame(readings).text
    elif method == 'aligned_vote':
        text = confidence_weighted_vote(readings).text
    else:
        raise ValueError(f'unknown vote method {method!r}')
    agreeing = [r for r in readings if r.text == text]
    weighed = agreeing or list(readings)
    return GroupVote(
        text=text,
        n_frames=n_frames,
        n_agree=len(agreeing) + len(typed),
        conf_char_min=max((r.conf_min for r in agreeing), default=None),
        confidence=sum(r.conf_mean for r in weighed) / len(weighed) if weighed else None,
        typed=bool(typed),
    )


def split_by_window(
    frames: Sequence[tuple[int, dt.datetime | None]], window_s: float
) -> list[list[int]]:
    """Cut frames into chains: after sorting by capture time, a gap of more than ``window_s`` seconds
    starts a new chain. A frame with no capture time is in no chain (it cannot be placed)."""
    timed = sorted((t, key) for key, t in frames if t is not None)
    chains: list[list[int]] = []
    previous: dt.datetime | None = None
    for taken, key in timed:
        if previous is None or (taken - previous).total_seconds() > window_s:
            chains.append([])
        chains[-1].append(key)
        previous = taken
    return chains


_VOTE_NAMESPACE = uuid.UUID('6f1c2d9a-4b7e-5c3a-9e18-0d2a7b6c5e41')


def vote_id_of(project_id: uuid.UUID, box_keys: Iterable[int], method: str) -> uuid.UUID:
    """The id of the vote over these boxes: the same members and method always give the same id, so
    a second pass over unchanged frames rewrites no row."""
    members = ','.join(str(k) for k in sorted(box_keys))
    return uuid.uuid5(_VOTE_NAMESPACE, f'{project_id}:{method}:{members}')
