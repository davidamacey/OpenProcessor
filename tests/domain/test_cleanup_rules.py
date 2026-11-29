"""The pure rules of "keep the best, merge the rest" (``src/domain/cleanup.py``) and its served words.

Offline. Every skip reason, the edited-copy rule, what the keeper takes (only what changes it), the
captions joined in capture order without repeats, the location copied only when every located member
agrees within 50 m, and 50 scripted stacks whose expected gains are worked out independently.
"""

from __future__ import annotations

import datetime as dt
import random

import pytest

from src.domain import cleanup as rules
from src.domain.cleanup import Gains, Member, StackView
from src.domain.cleanup_words import (
    CATEGORY_TITLES,
    SKIP_LABELS,
    merge_sentence,
    size_words,
    space_sentence,
)


LISBON = (38.7223, -9.1393)
# 0.0003 degrees of latitude is about 33 m; 0.001 is about 111 m
NEAR = (38.7226, -9.1393)
FAR = (38.7233, -9.1393)


def _m(key: int, day: int | None = None, **kw: object) -> Member:
    base: dict[str, object] = {
        'photo_key': key,
        'taken': None if day is None else dt.datetime.combine(dt.date(2024, 5, day), dt.time(12)),
        'favourite': False,
        'caption': None,
        'location': None,
        'pick': 'none',
        'collections': frozenset(),
    }
    return Member(**{**base, **kw})  # type: ignore[arg-type]


def _stack(keeper: Member, *spares: Member, holdout: bool = False) -> StackView:
    return StackView(has_holdout=holdout, keeper=keeper, spares=spares)


# --- which stacks ---------------------------------------------------------------------------


def test_only_near_copy_stacks_are_candidates() -> None:
    assert rules.is_candidate('near_copy')
    assert not rules.is_candidate('edited_copy')
    assert not rules.is_candidate('')


def test_a_free_stack_has_no_skip_reason() -> None:
    assert rules.skip_reason(_stack(_m(1), _m(2)), locked=False, protected=set()) is None


@pytest.mark.parametrize(
    ('stack', 'locked', 'protected', 'reason'),
    [
        (_stack(_m(1), _m(2)), True, set(), 'locked'),
        (_stack(_m(1), _m(2)), False, {2}, 'model_used'),
        (_stack(_m(1), _m(2)), False, {1}, 'model_used'),
        (_stack(_m(1), _m(2), holdout=True), False, set(), 'in_holdout'),
        (_stack(_m(1), _m(2, pick='pick')), False, set(), 'person_pick'),
    ],
)
def test_each_skip_reason(stack: StackView, locked: bool, protected: set[int], reason: str) -> None:
    assert rules.skip_reason(stack, locked=locked, protected=protected) == reason
    assert reason in SKIP_LABELS


def test_a_pick_on_the_keeper_or_a_reject_on_a_spare_does_not_skip() -> None:
    stack = _stack(_m(1, pick='pick'), _m(2, pick='reject'))
    assert rules.skip_reason(stack, locked=False, protected=set()) is None


def test_the_first_reason_in_order_wins() -> None:
    stack = _stack(_m(1), _m(2, pick='pick'), holdout=True)
    assert rules.skip_reason(stack, locked=True, protected={1}) == 'locked'
    assert rules.skip_reason(stack, locked=False, protected={1}) == 'model_used'
    assert rules.skip_reason(stack, locked=False, protected=set()) == 'in_holdout'


# --- what the keeper takes ------------------------------------------------------------------


def test_albums_and_keywords_are_unioned_without_what_the_keeper_has() -> None:
    keeper = _m(1, collections=frozenset({10}))
    got = rules.gains(
        keeper, [_m(2, collections=frozenset({10, 11})), _m(3, collections=frozenset({12}))]
    )
    assert got.collections == (11, 12)


def test_favourite_when_any_member_is_one_and_never_twice() -> None:
    assert rules.gains(_m(1), [_m(2), _m(3, favourite=True)]).favourite
    assert not rules.gains(_m(1, favourite=True), [_m(2, favourite=True)]).favourite
    assert not rules.gains(_m(1), [_m(2)]).favourite


def test_captions_joined_distinct_in_capture_order() -> None:
    keeper = _m(1, day=3, caption='Harbour')
    spares = [
        _m(2, day=1, caption='Boats'),
        _m(3, day=2, caption='Harbour'),
        _m(4, caption='Later'),
    ]
    assert rules.joined_caption(keeper, spares) == 'Boats\n\nHarbour\n\nLater'


def test_a_caption_the_keeper_already_has_is_no_change() -> None:
    assert rules.joined_caption(_m(1, caption='Same'), [_m(2, caption=' Same ')]) is None
    assert rules.joined_caption(_m(1), [_m(2)]) is None


def test_location_copied_when_every_located_member_agrees_within_50_m() -> None:
    got = rules.agreed_location(_m(1), [_m(2, day=2, location=NEAR), _m(3, day=1, location=LISBON)])
    assert got == LISBON


def test_no_location_copied_when_two_members_disagree() -> None:
    assert rules.agreed_location(_m(1), [_m(2, location=LISBON), _m(3, location=FAR)]) is None


def test_a_located_keeper_keeps_its_own_place() -> None:
    assert rules.agreed_location(_m(1, location=FAR), [_m(2, location=LISBON)]) is None


def test_gains_name_the_fields_they_change() -> None:
    assert Gains().fields == ()
    assert Gains(favourite=True, collections=(1,)).fields == ('favourite', 'collections')


def test_fifty_scripted_stacks() -> None:
    """Random stacks, each checked against the rules worked out member by member."""
    rng = random.Random(9)
    for n in range(50):
        size = rng.randint(2, 5)
        members = [
            _m(
                n * 10 + i,
                day=rng.choice([None, 1, 2, 3, 4]),
                favourite=rng.random() < 0.2,
                caption=rng.choice([None, 'a', 'b', 'c']),
                location=rng.choice([None, LISBON, NEAR, FAR]),
                collections=frozenset(rng.sample(range(5), rng.randint(0, 3))),
            )
            for i in range(size)
        ]
        keeper, spares = members[0], members[1:]
        got = rules.gains(keeper, spares)
        assert (
            set(got.collections)
            == set().union(*(m.collections for m in spares)) - keeper.collections
        )
        assert got.favourite == (not keeper.favourite and any(m.favourite for m in spares))
        ordered = sorted(
            members,
            key=lambda m: (m.taken is None, m.taken.isoformat() if m.taken else '', m.photo_key),
        )
        texts = list(dict.fromkeys(m.caption for m in ordered if m.caption))
        expected = '\n\n'.join(texts)
        assert got.caption == (None if expected == (keeper.caption or '') else expected)
        located = {m.location for m in spares if m.location is not None}
        if keeper.location is not None or not located or (FAR in located and len(located) > 1):
            assert got.location is None
        else:
            assert got.location in located


# --- served words ---------------------------------------------------------------------------


def test_every_category_has_a_title() -> None:
    assert list(CATEGORY_TITLES) == [
        'duplicate_files',
        'near_copies',
        'utility',
        'blurry',
        'large_videos',
    ]


def test_sizes_are_decimal() -> None:
    assert size_words(999) == '999 bytes'
    assert size_words(1_200_000_000) == '1.2 GB'
    assert size_words(630_000_000) == '630.0 MB'


def test_the_space_sentence_tells_freed_moved_and_left() -> None:
    on = space_sentence(freed=1_000_000, moved=2_000_000, folders=2_000_000, quarantine=True)
    assert 'frees 1.0 MB' in on
    assert 'keep their space until you delete' in on
    off = space_sentence(freed=1_000_000, moved=0, folders=2_000_000, quarantine=False)
    assert 'quarantine is off' in off
    assert 'stay where they are' in off


def test_the_space_sentence_of_a_capped_category_says_at_least() -> None:
    capped = space_sentence(
        freed=1_000_000, moved=2_000_000, folders=2_000_000, quarantine=True, at_least=True
    )
    assert 'frees at least 1.0 MB' in capped
    assert 'At least 2.0 MB of originals' in capped
    off = space_sentence(freed=0, moved=0, folders=2_000_000, quarantine=False, at_least=True)
    assert 'At least 2.0 MB of originals on your folders stay' in off
    assert 'at least' not in space_sentence(freed=1, moved=0, folders=0, quarantine=False)


def test_the_dry_run_sentence_says_file_edges_become_the_keepers() -> None:
    said = merge_sentence(dry_run=True, n_stacks=3, n_trashed=4, n_skipped=1)
    assert 'read from the files' in said
    assert 'Undo' in said
    assert '1 stack left' in said
    assert merge_sentence(dry_run=True, n_stacks=0, n_trashed=0, n_skipped=0).startswith('There is')
