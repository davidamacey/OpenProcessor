"""The kind 11 rows of one ``photo_state`` write: pure, and equal to a recount of the final rows."""

from __future__ import annotations

import datetime as dt
import random
from collections import Counter

import pytest

from src.domain import tallies
from src.domain.library_visibility import ARCHIVED, HIDDEN, SHOWN, TRASHED
from src.domain.tallies import UNDATED_BUCKET, Delta, bucket_of, timeline_deltas, timeline_key


def _local(year: int, month: int, day: int, hour: int = 12) -> dt.datetime:
    """A ``taken_local`` value: a local time with no zone."""
    return dt.datetime.fromisoformat(f'{year:04d}-{month:02d}-{day:02d}T{hour:02d}:00')


JAN = dt.date(2025, 1, 1)
FEB = dt.date(2025, 2, 1)


def _row(bucket: dt.date, vis: int) -> tallies.TimelineKey:
    return bucket, vis


def _delta(bucket: dt.date, vis: int, sign: int) -> Delta:
    return Delta(tallies.KIND_TIMELINE, (('bucket', bucket), ('vis', vis)), sign)


def test_an_unchanged_key_emits_nothing() -> None:
    assert timeline_deltas(_row(JAN, SHOWN), _row(JAN, SHOWN)) == ()
    assert timeline_deltas(None, None) == ()


def test_a_move_is_a_signed_pair() -> None:
    assert timeline_deltas(_row(JAN, SHOWN), _row(FEB, SHOWN)) == (
        _delta(JAN, SHOWN, -1),
        _delta(FEB, SHOWN, 1),
    )
    assert timeline_deltas(_row(JAN, SHOWN), _row(JAN, TRASHED)) == (
        _delta(JAN, SHOWN, -1),
        _delta(JAN, TRASHED, 1),
    )


def test_an_insert_and_a_delete_are_one_row_each() -> None:
    assert timeline_deltas(None, _row(JAN, HIDDEN)) == (_delta(JAN, HIDDEN, 1),)
    assert timeline_deltas(_row(JAN, ARCHIVED), None) == (_delta(JAN, ARCHIVED, -1),)


def test_the_bucket_is_the_first_day_of_the_month_and_no_date_has_its_own() -> None:
    assert bucket_of(_local(2025, 2, 17, 23)) == FEB
    assert bucket_of(_local(2025, 12, 31, 23)) == dt.date(2025, 12, 1)
    assert bucket_of(None) == UNDATED_BUCKET == dt.date(1, 1, 1)


def test_the_key_of_a_row_is_its_bucket_and_the_shared_visibility() -> None:
    taken = _local(2025, 1, 9, 8)
    assert timeline_key(taken, None, False, False) == (JAN, SHOWN)
    assert timeline_key(taken, None, False, True) == (JAN, ARCHIVED)
    assert timeline_key(None, dt.datetime(2025, 3, 1, tzinfo=dt.UTC), True, True) == (
        UNDATED_BUCKET,
        TRASHED,
    )


@pytest.mark.parametrize('seed', range(5))
def test_summed_over_generated_changes_the_deltas_equal_a_group_by_of_the_final_rows(
    seed: int,
) -> None:
    rng = random.Random(seed)
    rows: dict[int, tallies.TimelineKey] = {}
    tally: Counter[tuple[dt.date, int]] = Counter()

    def random_key() -> tallies.TimelineKey:
        taken = rng.choice([None, _local(2024, rng.randint(1, 12), rng.randint(1, 28))])
        trashed = rng.choice([None, dt.datetime(2025, 1, 1, tzinfo=dt.UTC)])
        return timeline_key(taken, trashed, rng.random() < 0.2, rng.random() < 0.2)

    for _ in range(2000):
        photo = rng.randint(1, 60)
        old = rows.get(photo)
        new = None if (old is not None and rng.random() < 0.1) else random_key()
        for delta in timeline_deltas(old, new):
            tally[tuple(v for _, v in delta.key)] += delta.n
        if new is None:
            rows.pop(photo, None)
        else:
            rows[photo] = new
    recount = Counter(rows.values())
    assert {k: n for k, n in tally.items() if n} == dict(recount)
