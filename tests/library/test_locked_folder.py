"""The locked folder, offline: the fold, the visibility rank, the lists, the refusals of an act on a
locked photo, the PIN rules and the elevation arithmetic (chapter 13, INTERFACE section 10).

The database tier of the same lane is ``test_locked_surfaces.py`` and ``tests/db/test_accounts_plans.py``
(pending the wave run).
"""

from __future__ import annotations

import datetime as dt
import re
import uuid

import pytest

from src.db.queries.library_filter.visibility import summary_vis, visibility_clause
from src.db.repos.library_annotations import PhotoMarks
from src.domain import claim_builders_library_photo as builders, locked_elevation
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import FlagSet, Payload
from src.domain.claims import Claim, ClaimDraft, Subject, commit
from src.domain.fold_photo import fold_photo
from src.domain.library_visibility import (
    ARCHIVED,
    HIDDEN,
    LOCKED,
    SHOWN,
    TRASHED,
    VISIBILITY_SQL,
    visibility,
)
from src.domain.tallies import timeline_key
from src.services.accounts import AccountRefusalError
from src.services.library import annotations as photo_acts


OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000cc'))
T0 = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
TRASH_TIME = dt.datetime(2026, 11, 1, tzinfo=dt.UTC)


class History:
    """A photo's claims in the order they were made."""

    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def add(self, kind: ClaimKind, payload: Payload) -> int:
        n = len(self.claims) + 1
        draft = ClaimDraft(
            ActorKind.HUMAN, 'api', OP, kind, Subject(SubjectKind.PHOTO, photo_key=5), payload
        )
        self.claims.append(commit(draft, claim_id=n, at=T0 + dt.timedelta(minutes=n)))
        return n

    def lock(self, *, value: bool = True) -> int:
        return self.add(ClaimKind.LOCKED_SET, FlagSet(value=value))

    def hide(self, *, value: bool = True) -> int:
        return self.add(ClaimKind.HIDDEN_SET, FlagSet(value=value))

    def withdraw(self, claim_id: int) -> None:
        n = len(self.claims) + 1
        draft = withdraw_claim(claim_id, op_id=OP)
        self.claims.append(commit(draft, claim_id=n, at=T0 + dt.timedelta(minutes=n)))


# --- the fold -------------------------------------------------------------------------------


def test_a_photo_nobody_locked_is_not_locked() -> None:
    row = fold_photo(None, [])
    assert (row.locked, row.locked_at, row.hidden) == (False, None, False)


def test_a_locked_photo_is_hidden_too_and_carries_the_time_of_the_lock() -> None:
    h = History()
    h.lock()
    row = fold_photo(None, h.claims)
    assert (row.locked, row.hidden) == (True, True)
    assert row.locked_at == T0 + dt.timedelta(minutes=1)


def test_moving_out_restores_the_hidden_value_the_photo_had_before() -> None:
    plain = History()
    plain.lock()
    plain.lock(value=False)
    out = fold_photo(None, plain.claims)
    assert (out.locked, out.hidden, out.locked_at) == (False, False, None)

    was_hidden = History()
    was_hidden.hide()
    was_hidden.lock()
    assert fold_photo(None, was_hidden.claims).hidden is True
    was_hidden.lock(value=False)
    back = fold_photo(None, was_hidden.claims)
    assert (back.locked, back.hidden) == (False, True)


def test_unhiding_a_locked_photo_does_not_unlock_it() -> None:
    h = History()
    h.lock()
    h.hide(value=False)
    row = fold_photo(None, h.claims)
    assert (row.locked, row.hidden) == (True, True)


def test_a_withdrawn_lock_is_no_lock() -> None:
    h = History()
    locked = h.lock()
    h.withdraw(locked)
    row = fold_photo(None, h.claims)
    assert (row.locked, row.hidden, row.locked_at) == (False, False, None)


def test_the_newest_lock_claim_decides_and_its_time_is_the_locked_at() -> None:
    h = History()
    h.lock()
    h.lock(value=False)
    h.lock()
    row = fold_photo(None, h.claims)
    assert row.locked is True
    assert row.locked_at == T0 + dt.timedelta(minutes=3)


def test_the_lock_claim_builder_writes_a_locked_set_claim_on_the_photo() -> None:
    draft = builders.locked_set(7, value=True, op_id=OP)
    assert draft.kind is ClaimKind.LOCKED_SET
    assert draft.subject == Subject(SubjectKind.PHOTO, photo_key=7)
    assert draft.payload == FlagSet(value=True)


# --- the visibility rank --------------------------------------------------------------------


def test_locked_is_ranked_first_and_has_its_own_value() -> None:
    assert (SHOWN, ARCHIVED, HIDDEN, TRASHED, LOCKED) == (0, 1, 2, 3, 4)
    assert visibility(TRASH_TIME, True, True, locked=True) == LOCKED
    assert visibility(None, True, False, locked=True) == LOCKED
    assert visibility(None, True, False) == HIDDEN


@pytest.mark.parametrize('locked', [False, True])
@pytest.mark.parametrize('trashed_at', [None, TRASH_TIME])
@pytest.mark.parametrize('hidden', [False, True])
@pytest.mark.parametrize('archived', [False, True])
def test_the_sql_form_agrees_with_the_function_on_every_row(
    locked: bool, trashed_at: dt.datetime | None, hidden: bool, archived: bool
) -> None:
    flags = {
        'locked': locked,
        'trashed_at IS NOT NULL': trashed_at is not None,
        'hidden': hidden,
        'archived': archived,
    }
    arms = re.findall(r'WHEN (.+?) THEN (\d)', VISIBILITY_SQL)
    assert [condition for condition, _ in arms] == list(flags)
    default = re.search(r'ELSE (\d) END', VISIBILITY_SQL)
    assert default
    expected = next((int(v) for c, v in arms if flags[c]), int(default.group(1)))
    assert expected == visibility(trashed_at, hidden, archived, locked=locked)


def test_the_month_counts_count_locked_photos_apart() -> None:
    taken = dt.datetime.fromisoformat('2025-01-09T08:00')
    assert timeline_key(taken, None, True, False, locked=True) == (dt.date(2025, 1, 1), LOCKED)
    assert timeline_key(taken, None, True, False) == (dt.date(2025, 1, 1), HIDDEN)


# --- the lists ------------------------------------------------------------------------------


def test_the_hidden_list_leaves_locked_photos_out_and_the_locked_list_holds_only_them() -> None:
    assert 'NOT s.locked' in visibility_clause('hidden')
    assert visibility_clause('locked').startswith('s.locked')
    assert 's.trashed_at IS NULL' in visibility_clause('locked')


def test_no_other_list_can_show_a_locked_photo() -> None:
    # a locked photo is hidden, and each of these lists names `NOT s.hidden` or `trashed_at IS NULL` plus it
    for name in ('default', 'favourites', 'archived'):
        assert 'NOT s.hidden' in visibility_clause(name)
    assert 'NOT s.locked' in visibility_clause('trash')


def test_the_summaries_count_the_hidden_and_the_locked_list_apart() -> None:
    assert summary_vis('hidden') == (HIDDEN,)
    assert summary_vis('locked') == (LOCKED,)
    assert summary_vis('default') == (SHOWN,)


# --- an act on a locked photo ---------------------------------------------------------------

LOCKED_MARKS = PhotoMarks(hidden=True, locked=True)


@pytest.mark.parametrize(
    'act',
    [
        photo_acts.trash_act(),
        photo_acts.restore_act(),
        photo_acts.annotate_of({'archived': True}),
        photo_acts.annotate_of({'hidden': False}),
        photo_acts.annotate_of({'favourite': True}),
    ],
)
def test_no_act_but_the_lock_changes_a_locked_photo(act: photo_acts.PhotoAct) -> None:
    with pytest.raises(AccountRefusalError) as refused:
        photo_acts.refuse_locked(act, {5: LOCKED_MARKS})
    assert (refused.value.status, refused.value.code) == (409, 'photo_locked')


def test_a_move_into_or_out_of_the_folder_may_name_a_locked_photo() -> None:
    photo_acts.refuse_locked(photo_acts.lock_act(value=True), {5: LOCKED_MARKS})
    photo_acts.refuse_locked(photo_acts.lock_act(value=False), {5: LOCKED_MARKS})


def test_an_act_on_photos_that_are_not_locked_is_not_refused() -> None:
    photo_acts.refuse_locked(photo_acts.trash_act(), {5: PhotoMarks(), 6: PhotoMarks(hidden=True)})


def test_moving_in_writes_one_claim_for_a_photo_that_is_not_locked() -> None:
    plan = photo_acts.lock_act(value=True).plan
    assert set(plan(PhotoMarks(), 5, OP)) == {'locked'}
    assert plan(LOCKED_MARKS, 5, OP) == {}


def test_moving_out_writes_one_claim_for_a_locked_photo_only() -> None:
    plan = photo_acts.lock_act(value=False).plan
    assert set(plan(LOCKED_MARKS, 5, OP)) == {'locked'}
    assert plan(PhotoMarks(), 5, OP) == {}


def test_a_trashed_photo_cannot_be_moved_in() -> None:
    plan = photo_acts.lock_act(value=True).plan
    assert plan(PhotoMarks(trashed_at=TRASH_TIME), 5, OP) == {}


# --- the elevation, on a fake clock ---------------------------------------------------------


def _minutes(n: float) -> dt.datetime:
    return T0 + dt.timedelta(minutes=n)


def test_unlocking_opens_the_folder_for_fifteen_minutes() -> None:
    at, until = locked_elevation.opened(_minutes(0))
    assert (at, until) == (_minutes(0), _minutes(15))
    assert locked_elevation.is_open(until, _minutes(14.9))
    assert not locked_elevation.is_open(until, _minutes(15))
    assert not locked_elevation.is_open(None, _minutes(1))


def test_a_read_moves_the_end_to_fifteen_minutes_after_the_read() -> None:
    at, until = locked_elevation.opened(_minutes(0))
    assert locked_elevation.extended_until(at, until, _minutes(10)) == _minutes(25)


def test_a_read_that_would_gain_under_thirty_seconds_writes_nothing() -> None:
    at = _minutes(0)
    assert locked_elevation.extended_until(at, _minutes(25), _minutes(10.2)) is None
    assert locked_elevation.extended_until(at, _minutes(25), _minutes(10.6)) == _minutes(25.6)


def test_a_shut_folder_is_never_extended() -> None:
    at, until = locked_elevation.opened(_minutes(0))
    assert locked_elevation.extended_until(at, until, _minutes(15)) is None
    assert locked_elevation.extended_until(None, None, _minutes(1)) is None


def test_reads_every_minute_keep_the_folder_open_to_sixty_minutes_and_no_longer() -> None:
    at, until = locked_elevation.opened(_minutes(0))
    shut_at = None
    for minute in range(1, 100):
        now = _minutes(minute)
        if not locked_elevation.is_open(until, now):
            shut_at = minute
            break
        until = locked_elevation.extended_until(at, until, now) or until
    assert shut_at == 60
    assert until == _minutes(60)


def test_the_seconds_left_are_whole_and_zero_when_shut() -> None:
    _at, until = locked_elevation.opened(_minutes(0))
    assert locked_elevation.seconds_left(until, _minutes(0)) == 900
    assert locked_elevation.seconds_left(until, _minutes(14.5)) == 30
    assert locked_elevation.seconds_left(until, _minutes(15)) == 0
    assert locked_elevation.seconds_left(None, _minutes(0)) == 0
