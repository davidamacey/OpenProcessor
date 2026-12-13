"""The RAW+JPEG pair rule (plan 17 section 7, lane CQ10): which two photos are one shot in two files.

Pure: no database. The statements and the writes are in the ``db`` tests at the end of
``tests/library/test_raw_pair_pass.py`` and the plan test ``test_rp1_*`` of ``tests/db/test_library9_plans.py``,
pending the wave run.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain import raw_pairs as rule
from src.domain.raw_pairs import Facts


T0 = dt.datetime.fromisoformat('2026-05-04T10:30:15')  # naive local time, as photo_state stores it


def photo(
    key: int,
    name: str,
    taken: dt.datetime = T0,
    *,
    subsecond: bool = False,
    serial: str | None = None,
    make: str | None = 'SONY',
    model: str | None = 'ILCE-7M3',
    size: tuple[int, int] = (6000, 4000),
) -> Facts:
    return Facts(key, name, taken, subsecond, serial, make, model, size[0], size[1])


RAW = photo(1, 'cards/a/DSC_0001.ARW')
STILL = photo(2, 'cards/b/DSC_0001.JPG')


def facts(*members: Facts) -> dict[int, Facts]:
    return {m.photo_key: m for m in members}


# --- the kind of an original ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('name', 'kind'),
    [
        ('a/IMG_1.CR2', 'raw'),
        ('a/img_1.dng', 'raw'),
        ('a/IMG_1.JPG', 'still'),
        ('a/IMG_1.jpeg', 'still'),
        ('a/IMG_1.HEIC', 'still'),
        ('a/IMG_1.heif', 'still'),
        ('s3://bucket/a/IMG_1.NEF#etag=abc', 'raw'),
        ('a/IMG_1.png', None),
        ('a/IMG_1.tif', None),
        ('a/noextension', None),
        ('store/projects/p/originals/ab/' + 'a' * 64, None),
    ],
)
def test_the_kind_of_an_original_is_read_from_its_name(name: str, kind: str | None) -> None:
    assert rule.original_kind(name) == kind


# --- the same camera body ------------------------------------------------------------------------------


def test_the_same_serial_is_the_same_body_whatever_the_model_says() -> None:
    a = photo(1, 'a.ARW', serial='123', model='ILCE-7M3')
    b = photo(2, 'b.JPG', serial='123', model='ILCE-7M3 ')
    assert rule.same_body(a, b)


def test_two_serials_are_two_bodies_even_when_the_model_is_the_same() -> None:
    a = photo(1, 'a.ARW', serial='123')
    b = photo(2, 'b.JPG', serial='456')
    assert not rule.same_body(a, b)


def test_without_a_serial_on_both_sides_the_make_and_the_model_decide() -> None:
    assert rule.same_body(photo(1, 'a.ARW', serial='123'), photo(2, 'b.JPG'))
    assert rule.same_body(photo(1, 'a.ARW'), photo(2, 'b.JPG'))
    assert not rule.same_body(photo(1, 'a.ARW'), photo(2, 'b.JPG', model='ILCE-7M4'))
    assert not rule.same_body(photo(1, 'a.ARW'), photo(2, 'b.JPG', make='NIKON'))


def test_a_missing_or_empty_make_or_model_is_no_body() -> None:
    assert not rule.same_body(photo(1, 'a.ARW', make=None), photo(2, 'b.JPG', make=None))
    assert not rule.same_body(photo(1, 'a.ARW', model=''), photo(2, 'b.JPG', model=''))


# --- the same moment -----------------------------------------------------------------------------------


def test_the_same_second_is_the_same_moment_without_a_subsecond() -> None:
    assert rule.same_moment(RAW, STILL)
    assert not rule.same_moment(RAW, photo(2, 'b.JPG', T0 + dt.timedelta(seconds=1)))


def test_a_subsecond_on_one_side_only_does_not_separate_two_photos_of_one_second() -> None:
    fine = photo(2, 'b.JPG', T0.replace(microsecond=400_000), subsecond=True)
    assert rule.same_moment(RAW, fine)


def test_two_subseconds_must_be_equal() -> None:
    first = photo(1, 'a.ARW', T0.replace(microsecond=100_000), subsecond=True)
    same = photo(2, 'b.JPG', T0.replace(microsecond=100_000), subsecond=True)
    later = photo(3, 'c.JPG', T0.replace(microsecond=400_000), subsecond=True)
    assert rule.same_moment(first, same)
    assert not rule.same_moment(first, later)


# --- the confirmation ----------------------------------------------------------------------------------


def test_an_equal_aspect_within_one_percent_confirms() -> None:
    assert rule.same_aspect(RAW, photo(2, 'b.JPG', size=(6000, 4000)))
    assert rule.same_aspect(RAW, photo(2, 'b.JPG', size=(5992, 4000)))
    assert rule.same_aspect(RAW, photo(2, 'b.JPG', size=(3000, 2000)))


def test_another_aspect_does_not_confirm() -> None:
    assert not rule.same_aspect(RAW, photo(2, 'b.JPG', size=(5328, 4000)))
    assert not rule.same_aspect(RAW, photo(2, 'b.JPG', size=(4000, 6000)))
    assert not rule.same_aspect(RAW, photo(2, 'b.JPG', size=(6061, 4000)))


def test_the_vector_confirms_a_pair_the_aspect_does_not() -> None:
    square = photo(2, 'b.JPG', size=(4000, 4000))
    pairs = [(1, 2)]
    kept = rule.confirmed(pairs, facts(RAW, square), {(1, 2): 0.95}, 0.90)
    assert kept == [(1, 2)]
    assert rule.confirmed(pairs, facts(RAW, square), {(1, 2): 0.85}, 0.90) == []
    assert rule.confirmed(pairs, facts(RAW, square), {}, 0.90) == []


def test_a_pair_the_aspect_confirms_needs_no_vector_to_be_confirmed() -> None:
    assert rule.confirmed([(1, 2)], facts(RAW, STILL), {}, 0.90) == [(1, 2)]


def test_the_pairs_the_vector_must_decide_are_those_the_aspect_leaves() -> None:
    square = photo(3, 'c.JPG', size=(4000, 4000))
    found = rule.needing_a_vector([(1, 2), (1, 3)], facts(RAW, STILL, square))
    assert found == [(1, 3)]


# --- the candidates ------------------------------------------------------------------------------------


def test_a_raw_and_a_still_of_one_body_and_one_second_are_a_candidate_pair() -> None:
    assert rule.candidate_pairs(facts(RAW, STILL), [(1, 2)]) == [(1, 2)]


def test_the_pair_is_the_same_whichever_side_the_query_named_first() -> None:
    assert rule.candidate_pairs(facts(RAW, STILL), [(2, 1)]) == [(1, 2)]
    assert rule.candidate_pairs(facts(RAW, STILL), [(1, 2), (2, 1)]) == [(1, 2)]


def test_a_still_with_a_still_and_a_raw_with_a_raw_are_never_a_pair() -> None:
    other_still = photo(3, 'c.HEIC')
    other_raw = photo(4, 'd.DNG')
    everything = facts(RAW, STILL, other_still, other_raw)
    assert rule.candidate_pairs(everything, [(2, 3), (1, 4)]) == []


def test_a_name_that_is_neither_a_raw_nor_a_still_is_no_pair() -> None:
    png = photo(3, 'c.png')
    assert rule.candidate_pairs(facts(RAW, png), [(1, 3)]) == []


def test_another_body_or_another_second_is_no_candidate() -> None:
    other_body = photo(3, 'c.JPG', model='ILCE-9')
    other_second = photo(4, 'd.JPG', T0 + dt.timedelta(seconds=3))
    everything = facts(RAW, other_body, other_second)
    assert rule.candidate_pairs(everything, [(1, 3), (1, 4)]) == []


def test_a_photo_with_no_facts_is_no_candidate() -> None:
    assert rule.candidate_pairs(facts(RAW), [(1, 2)]) == []


# --- exactly one on each side --------------------------------------------------------------------------


def test_one_raw_and_one_still_are_matched() -> None:
    found = rule.unambiguous([(1, 2)])
    assert found.matched == {1: 2}
    assert found.ambiguous == 0


def test_two_stills_of_one_second_for_one_raw_are_no_match_and_counted() -> None:
    found = rule.unambiguous([(1, 2), (1, 3)])
    assert found.matched == {}
    assert found.ambiguous == 1


def test_two_raws_of_one_second_for_one_still_are_no_match_and_counted() -> None:
    found = rule.unambiguous([(1, 3), (2, 3)])
    assert found.matched == {}
    assert found.ambiguous == 2


def test_an_ambiguous_pair_does_not_hide_a_clean_one() -> None:
    found = rule.unambiguous([(1, 2), (3, 4), (3, 5)])
    assert found.matched == {1: 2}
    assert found.ambiguous == 1


def test_a_subsecond_separates_two_shots_of_one_second() -> None:
    first = T0.replace(microsecond=100_000)
    later = T0.replace(microsecond=600_000)
    members = facts(
        photo(1, 'a1.ARW', first, subsecond=True),
        photo(2, 'b1.JPG', first, subsecond=True),
        photo(3, 'a2.ARW', later, subsecond=True),
        photo(4, 'b2.JPG', later, subsecond=True),
    )
    pairs = rule.candidate_pairs(members, [(1, 2), (1, 4), (3, 2), (3, 4)])
    assert pairs == [(1, 2), (3, 4)]
    assert rule.unambiguous(pairs).matched == {1: 2, 3: 4}


def test_two_shots_of_one_second_with_no_subsecond_are_ambiguity_and_no_stack() -> None:
    members = facts(photo(1, 'a1.ARW'), photo(2, 'b1.JPG'), photo(3, 'a2.ARW'), photo(4, 'b2.JPG'))
    pairs = rule.candidate_pairs(members, [(1, 2), (1, 4), (3, 2), (3, 4)])
    found = rule.unambiguous(pairs)
    assert found.matched == {}
    assert found.ambiguous == 2


# --- a person's decision ---------------------------------------------------------------------------------


def test_a_pair_a_person_broke_is_never_stacked_again() -> None:
    kept = rule.without_broken([(1, 2), (1, 4), (3, 2)], {(1, 2): 'different', (2, 3): 'same'})
    assert kept == [(1, 4), (3, 2)]


def test_a_broken_pair_no_longer_makes_its_neighbours_ambiguous() -> None:
    members = facts(photo(1, 'a.ARW'), photo(2, 'b.JPG'), photo(3, 'c.JPG'))
    pairs = rule.without_broken(
        rule.candidate_pairs(members, [(1, 2), (1, 3)]), {(1, 2): 'different'}
    )
    assert rule.unambiguous(pairs).matched == {1: 3}


# --- the whole rule ------------------------------------------------------------------------------------


def test_the_rule_resolves_a_pair_with_the_cosine_the_group_is_written_with() -> None:
    found = rule.resolve(facts(RAW, STILL), [(2, 1)], {(1, 2): 0.97}, {}, 0.90)
    assert found.best == {1: (2, 0.97)}
    assert (found.ambiguous, found.unscored) == (0, 0)


def test_a_pair_with_no_vector_is_not_written_and_is_counted() -> None:
    found = rule.resolve(facts(RAW, STILL), [(1, 2)], {}, {}, 0.90)
    assert found.best == {}
    assert found.unscored == 1


def test_the_rule_counts_ambiguity_and_honours_a_broken_pair() -> None:
    members = facts(RAW, STILL, photo(3, 'c.JPG'))
    pairs = [(1, 2), (1, 3)]
    cosines = {(1, 2): 0.97, (1, 3): 0.96}
    both = rule.resolve(members, pairs, cosines, {}, 0.90)
    assert (both.best, both.ambiguous) == ({}, 1)
    broken = rule.resolve(members, pairs, cosines, {(1, 2): 'different'}, 0.90)
    assert broken.best == {1: (3, 0.96)}
