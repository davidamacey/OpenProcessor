"""Fuzzy box-text search over a closed alphabet (15b section 8, "the variant list"): no stored text at
Damerau-Levenshtein distance 1 is missed, checked against a brute-force distance."""

from __future__ import annotations

import itertools
import random

import pytest

from src.domain.region_text import (
    VARIANT_MAX_KEY,
    TextTooShortError,
    distance1_variants,
    fragment_key,
    variant_alphabet,
    within_distance1,
)


CODE_CHARSET = '[A-Z0-9]'


def _osa(a: str, b: str) -> int:
    """Optimal-string-alignment distance, the textbook dynamic programme."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i, j in itertools.product(range(1, len(a) + 1), range(1, len(b) + 1)):
        cost = 0 if a[i - 1] == b[j - 1] else 1
        d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
        if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
            d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]


def test_the_code_alphabet_is_the_folded_letters_and_digits_the_charset_keeps() -> None:
    alphabet = variant_alphabet(CODE_CHARSET, {'O': '0'})

    assert alphabet == frozenset('ABCDEFGHIJKLMNPQRSTUVWXYZ0123456789')


def test_without_a_charset_or_with_a_large_one_there_is_no_variant_list() -> None:
    assert variant_alphabet('', {}) is None
    assert variant_alphabet(r'\w', {}) is None
    assert distance1_variants('AB12', None) is None
    alphabet = variant_alphabet(CODE_CHARSET, {})
    assert distance1_variants('A' * (VARIANT_MAX_KEY + 1), alphabet) is None


def test_the_variant_count_stays_inside_the_plans_bound() -> None:
    alphabet = variant_alphabet(CODE_CHARSET, {})
    assert alphabet is not None
    variants = distance1_variants('A' * VARIANT_MAX_KEY, alphabet)
    assert variants is not None
    a = len(alphabet)
    assert (
        len(variants) <= VARIANT_MAX_KEY * (a - 1) + (VARIANT_MAX_KEY + 1) * a + 2 * VARIANT_MAX_KEY
    )


def test_no_stored_text_at_distance_one_is_missed_and_no_farther_one_is_listed() -> None:
    small = frozenset('AB0')
    words = [''.join(p) for n in range(6) for p in itertools.product(sorted(small), repeat=n)]
    for key in (w for w in words if 0 < len(w) < 5):
        variants = distance1_variants(key, small)
        assert variants is not None
        want = {w for w in words if w and _osa(key, w) <= 1}
        assert set(variants) == want, key


def test_random_codes_and_their_neighbours_agree_with_the_brute_force() -> None:
    alphabet = variant_alphabet(CODE_CHARSET, {})
    assert alphabet is not None
    letters = sorted(alphabet)
    rng = random.Random(7)
    for _ in range(40):
        key = ''.join(rng.choice(letters) for _ in range(rng.randint(1, VARIANT_MAX_KEY)))
        variants = distance1_variants(key, alphabet)
        assert variants is not None
        listed = set(variants)
        assert all(_osa(key, v) <= 1 for v in listed)
        for _ in range(200):
            other = ''.join(rng.choice(letters) for _ in range(rng.randint(1, VARIANT_MAX_KEY + 1)))
            assert (other in listed) == (_osa(key, other) <= 1), (key, other)


@pytest.mark.parametrize(
    ('a', 'b'),
    [('AB12', 'AB12'), ('AB12', 'AB13'), ('AB12', 'BA12'), ('AB12', 'AB1'), ('AB12', 'AXB12')],
)
def test_the_kept_matches_are_within_distance_one(a: str, b: str) -> None:
    assert within_distance1(a, b)
    assert within_distance1(b, a)


@pytest.mark.parametrize(
    ('a', 'b'), [('AB12', 'BA21'), ('AB12', 'A1'), ('AB12', 'CD12'), ('A', 'ABC')]
)
def test_farther_texts_are_not_kept(a: str, b: str) -> None:
    assert not within_distance1(a, b)
    assert not within_distance1(b, a)


def test_within_distance1_agrees_with_the_brute_force() -> None:
    words = [''.join(p) for n in range(5) for p in itertools.product('AB0', repeat=n)]
    for a, b in itertools.product(words, repeat=2):
        assert within_distance1(a, b) == (_osa(a, b) <= 1), (a, b)


@pytest.mark.parametrize('text', ['', 'a', 'ab', 'a-b', ' *x '])
def test_a_fragment_under_three_characters_is_too_short(text: str) -> None:
    with pytest.raises(TextTooShortError) as caught:
        fragment_key(text, {})
    assert caught.value.code == 'text_too_short'


def test_a_fragment_is_folded_before_its_length_counts() -> None:
    assert fragment_key('o-1x', {'O': '0'}) == '01X'
    assert fragment_key('c-12', {}) == fragment_key('C12', {}) == 'C12'
