"""Fuzzy box-text search over a closed alphabet (15b section 8, "the variant list"): no stored text at
Damerau-Levenshtein distance 1 is missed, checked against a brute-force distance."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from src.domain.region_text import (
    TRIGRAM_FLOOR,
    TRIGRAM_MIN_KEY,
    VARIANT_MAX_KEY,
    FuzzyNotSupportedError,
    TextTooShortError,
    box_text_query,
    distance1_variants,
    fragment_key,
    kept_folds,
    trigram_threshold,
    variant_alphabet,
    within_distance1,
    word_similarity,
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


def _trigrams(text: str) -> list[str]:
    out: list[str] = []
    for word in text.lower().split():
        padded = f'  {word} '
        out.extend(padded[i : i + 3] for i in range(len(padded) - 2))
    return out


def _best_extent(key: str, target: str) -> float:
    """The documented definition, by brute force: the greatest ``count / (len1 + len2 - count)``
    (pg_trgm's ``DIVUNION``) between the key's trigram set and any continuous extent of the
    target's ordered trigrams."""
    want = set(_trigrams(key))
    seq = _trigrams(target)
    best = 0.0
    for lo in range(len(seq)):
        for hi in range(lo, len(seq)):
            ext = set(seq[lo : hi + 1])
            shared = len(want & ext)
            best = max(best, shared / (len(want) + len(ext) - shared))
    return best


def _shapes(n: int) -> list[str]:
    """Every key of ``n`` characters up to a renaming of its characters."""
    out = ['']
    for _ in range(n):
        out = [s + chr(ord('A') + c) for s in out for c in range(len(set(s)) + 1)]
    return out


def test_the_transcription_matches_the_pg_trgm_page_and_the_brute_force_definition() -> None:
    # pg_trgm page, F.35.2: word_similarity('word', 'two words') is 0.8.
    assert word_similarity('word', 'two words') == pytest.approx(0.8)
    rng = random.Random(11)
    for _ in range(3000):
        key = ''.join(rng.choice('ABC') for _ in range(rng.randint(1, 9)))
        words = rng.randint(1, 3)
        target = ' '.join(
            ''.join(rng.choice('ABCD') for _ in range(rng.randint(1, 9))) for _ in range(words)
        )
        assert word_similarity(key, target) == pytest.approx(_best_extent(key, target)), (
            key,
            target,
        )


def test_every_key_of_four_to_seven_characters_has_a_threshold_at_or_above_the_floor() -> None:
    for n in range(TRIGRAM_MIN_KEY, 8):
        for shape in _shapes(n):
            assert trigram_threshold(shape) >= TRIGRAM_FLOOR, shape


@pytest.mark.parametrize('key', ['', 'A', 'AB', 'A1B', 'A' * (VARIANT_MAX_KEY + 1)])
def test_a_key_the_trigram_form_cannot_search_whole_is_refused(key: str) -> None:
    with pytest.raises(FuzzyNotSupportedError) as caught:
        trigram_threshold(key)
    assert caught.value.code == 'fuzzy_not_supported'
    assert f'{TRIGRAM_MIN_KEY} to {VARIANT_MAX_KEY}' in str(caught.value)


def test_a_short_key_really_has_a_variant_with_no_shared_trigram() -> None:
    for key in ('A', 'AB', 'ABC'):
        variants = distance1_variants(key, frozenset(key + 'Z')) or []
        assert min(_best_extent(key, v) for v in variants) < TRIGRAM_FLOOR, key


def test_every_word_at_distance_one_passes_the_threshold_in_any_stored_text() -> None:
    """The recall proof of the trigram form against the definition: random keys (repeated
    characters forced by small alphabets), every distance-1 variant over a wider alphabet than the
    threshold looked at, inside an item's text with other folds before and after it."""
    rng = random.Random(5)
    wide = frozenset('ABCDEFGHJK0123')
    for _ in range(40):
        letters = rng.choice(['AB', 'ABC', 'AB01', 'ABCDEFGH0123'])
        key = ''.join(rng.choice(letters) for _ in range(rng.randint(TRIGRAM_MIN_KEY, 12)))
        threshold = trigram_threshold(key)
        assert threshold >= TRIGRAM_FLOOR
        for v in distance1_variants(key, wide) or []:
            assert _osa(key, v) <= 1
            other = ''.join(rng.choice(letters) for _ in range(rng.randint(1, 10)))
            around = rng.choice([f'{other} {v}', f'{v} {other}', f'{other} {v} {other[::-1]}'])
            for target in (v, around):
                assert _best_extent(key, target) >= threshold, (key, target, threshold)
                assert word_similarity(key, target) >= threshold, (key, target, threshold)


def test_the_threshold_is_the_least_share_of_the_variants_rounded_down() -> None:
    key = 'AB12CD3'
    least = min(_best_extent(key, v) for v in distance1_variants(key, frozenset(key + 'Z')) or [])
    assert trigram_threshold(key) <= least < trigram_threshold(key) + 1e-4


def test_more_fresh_characters_never_lower_the_minimum() -> None:
    """Ruling 11: the threshold minimises over the key's own characters plus ONE character not in
    the key. A one-edit variant brings in at most one new character, so a second or third fresh
    character gives the same shares; the threshold equals the minimum over any number of them."""
    rng = random.Random(3)
    keys = [s for n in (4, 5, 6) for s in _shapes(n)]
    keys += [''.join(rng.choice('ABC1') for _ in range(rng.randint(7, 12))) for _ in range(30)]
    for key in keys:
        shape = ''.join(dict.fromkeys(key).keys())
        for fresh in ('#', '#$', '#$%'):
            alphabet = frozenset(shape) | frozenset(fresh)
            least = min(word_similarity(key, v) for v in distance1_variants(key, alphabet) or [])
            assert math.floor(least * 10_000) / 10_000 == trigram_threshold(key), (key, fresh)


def test_fuzzy_on_a_closed_alphabet_is_the_variant_list_for_every_length() -> None:
    for n in range(1, VARIANT_MAX_KEY + 1):
        q = box_text_query('A' * n, 'fuzzy', {}, CODE_CHARSET)
        assert q.keys is not None
        assert q.trigram is None
        assert 'A' * n in q.keys


def test_fuzzy_on_an_open_alphabet_is_the_trigram_form_or_refused() -> None:
    q = box_text_query('ab-12c', 'fuzzy', {}, '')
    assert q.trigram == ('A812C', trigram_threshold('A812C')), (
        'the key of the folded text, B read as 8'
    )
    with pytest.raises(FuzzyNotSupportedError):
        box_text_query('ab', 'fuzzy', {}, '')


def test_exact_and_fragment_forms_are_the_key_of_the_fold() -> None:
    assert box_text_query('o-1x', 'exact', {'O': '0'}, '').keys == ('01X',)
    assert box_text_query('o-1x', 'fragment', {'O': '0'}, '').fragment == '01X'
    with pytest.raises(TextTooShortError):
        box_text_query('ab', 'fragment', {}, '')
    with pytest.raises(ValueError, match='letter or digit'):
        box_text_query('--', 'exact', {}, '')


def test_the_keep_step_keeps_only_folds_whose_key_is_within_distance_one() -> None:
    assert kept_folds('A812C', ['AB12C', 'AB13C', 'BA12C', 'XY12C', 'AB12CD', 'AB12C']) == (
        'AB12C',
        'AB12CD',
        'AB13C',
        'BA12C',
    )


@pytest.mark.parametrize('text', ['', 'a', 'ab', 'a-b', ' *x '])
def test_a_fragment_under_three_characters_is_too_short(text: str) -> None:
    with pytest.raises(TextTooShortError) as caught:
        fragment_key(text, {})
    assert caught.value.code == 'text_too_short'


def test_a_fragment_is_folded_before_its_length_counts() -> None:
    assert fragment_key('o-1x', {'O': '0'}) == '01X'
    assert fragment_key('c-12', {}) == fragment_key('C12', {}) == 'C12'
