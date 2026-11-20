"""Match keys for a box's text: the compact form and the confusable-folded form.

``text_norm`` is the reading with every character that is not a letter or a digit removed, accents
folded and upper-cased -- the same chain as the ``op_text_compact`` normalizer of the items index
(``src/clients/curation_opensearch/text_analysis.py``): ``pattern_replace`` char filter, then the
``asciifolding`` and ``uppercase`` token filters. ``text_fold`` is ``text_norm`` after the
profile's confusable map (O to 0 and the like). The map is per profile and the index analysis is
fixed per index, so it is applied here, never in the index. Both are storage-only match keys.

OpenSearch normalizers: https://docs.opensearch.org/latest/analyzers/normalizers/
"""

from __future__ import annotations

import functools
import re
import sys
import unicodedata
from typing import TYPE_CHECKING, Literal


if TYPE_CHECKING:
    from collections.abc import Mapping

# The char filter's pattern: everything that is not a letter or a decimal digit.
NON_ALNUM_PATTERN = '[^\\p{L}\\p{Nd}]'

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


def match_fields(text: str | None, confusables: Mapping[str, str]) -> dict[str, str | None]:
    """The storage-only match keys written next to ``text``; both ``None`` for no usable text."""
    norm = normalize(text) if text else ''
    if not norm:
        return {'text_norm': None, 'text_fold': None}
    return {'text_norm': norm, 'text_fold': fold(norm, confusables)}


FRAGMENT_MIN_CHARS = 3
"""pg_trgm extracts no trigram from a shorter fragment, so its search would read every row."""
VARIANT_MAX_ALPHABET = 40
VARIANT_MAX_KEY = 12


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
