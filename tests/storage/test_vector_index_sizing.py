"""The sizing rules of a space's vchordrq index (src/domain/vector_index.py): lists, rebuild, probes, samples."""

from __future__ import annotations

import pytest

from src.domain import vector_index as vi


@pytest.mark.parametrize(
    ('rows', 'lists'),
    [
        (0, 1),
        (127_999, 1),
        (128_000, 256),
        (957_196, 1024),
        (1_000_000, 1024),
        (1_024_000, 2048),
        (2_047_999, 2048),
        (2_048_000, 4096),
        (10_000_000, 8192),
        (100_000_000, 32768),
    ],
)
def test_lists_follow_immichs_rule(rows: int, lists: int) -> None:
    """Immich's targetListCount, whose numbers the research note checked: 1M -> 1,024, 10M -> 8,192,
    100M -> 32,768."""
    assert vi.target_lists(rows) == lists


def test_a_space_is_rebuilt_only_when_it_leaves_its_band_by_more_than_the_slack() -> None:
    assert not vi.needs_new_lists(1024, 1_000_000)
    assert vi.needs_new_lists(1024, 1_100_000)  # 2,048 lists now
    assert vi.needs_new_lists(1, 200_000)  # built small, grew past 128,000 rows
    # built at 1.2 times the rows it holds now (rows were deleted): within the slack
    assert not vi.needs_new_lists(vi.target_lists(int(900_000 * 1.2)), 900_000)


@pytest.mark.parametrize(
    ('lists', 'dim', 'factor'),
    [
        (1, 1024, 256),
        (1024, 1024, 256),
        (2048, 1024, 128),
        (4096, 1024, 64),
        (8192, 1024, 64),
        (4096, 512, 128),
    ],
)
def test_the_k_means_sample_stays_in_its_budget_above_the_floor(
    lists: int, dim: int, factor: int
) -> None:
    assert vi.sampling_factor(lists, dim) == factor
    if factor > vi.MIN_SAMPLING_FACTOR:
        assert lists * factor * dim * vi.FLOAT_BYTES <= vi.SAMPLE_BUDGET_BYTES


@pytest.mark.parametrize(
    ('lists', 'percent', 'probes'),
    [
        (1, 12.5, 1),
        (1024, 12.5, 128),
        (8192, 12.5, 1024),
        (1000, 1.0, 10),
        (10, 0.1, 1),
        (64, 100.0, 64),
    ],
)
def test_probes_are_a_share_of_the_lists(lists: int, percent: float, probes: int) -> None:
    assert vi.probes(lists, percent) == probes


def test_a_narrow_filter_reads_enough_lists_to_cover_its_depth() -> None:
    # 20,000 filtered rows over 1,024 lists: about 20 per list; 4 x 100 wanted needs 21 lists, under
    # the plain 128
    assert vi.prefilter_probes(1024, 12.5, depth=100, kept=20_000) == 128
    # a 2,000-deep box search on the same filter needs 410 lists
    assert vi.prefilter_probes(1024, 12.5, depth=2_000, kept=20_000) == 410
    # never more than every list
    assert vi.prefilter_probes(1024, 12.5, depth=2_000, kept=1_000) == 1024


@pytest.mark.parametrize(
    ('rows', 'built', 'exists', 'valid', 'work'),
    [
        # no index at all: built once the table is past what an exact read serves
        (vi.INDEX_MIN_ROWS + 1, 1, False, False, True),
        (76_013, 1, False, False, True),
        (vi.INDEX_MIN_ROWS, 1, False, False, False),
        (0, 1, False, False, False),  # an empty (or never analysed) table is not built
        # a valid index in its band: nothing, whatever the rows
        (76_013, 1, True, True, False),
        (5, 1, True, True, False),
        # a valid index the table left: new lists
        (200_000, 1, True, True, True),
        # an unfinished build: rebuilt whatever the size, unless the table is empty
        (500, 1, True, False, True),
        (0, 1, True, False, False),
    ],
)
def test_a_space_needs_its_index_built_when_it_has_none_or_a_broken_one_or_the_wrong_lists(
    rows: int, built: int, exists: bool, valid: bool, work: bool
) -> None:
    assert vi.needs_index_work(built, rows, exists=exists, valid=valid) is work


def test_the_relist_window_doubles_with_each_failure_in_a_row_up_to_its_cap() -> None:
    base = vi.RELIST_BACKOFF_BASE_S
    assert [vi.relist_backoff_s(n) for n in (0, 1, 2, 3)] == [0.0, base, 2 * base, 4 * base]
    assert vi.relist_backoff_s(50) == vi.RELIST_BACKOFF_CAP_S


def test_a_space_is_in_back_off_from_its_newest_failure_until_the_window_ends() -> None:
    base = vi.RELIST_BACKOFF_BASE_S
    assert not vi.in_relist_backoff([], 100.0)
    assert vi.in_relist_backoff([(True, 100.0)], 100.0 + base - 1)
    assert not vi.in_relist_backoff([(True, 100.0)], 100.0 + base)
    assert vi.in_relist_backoff([(True, 100.0), (True, 0.0)], 100.0 + base)
    assert not vi.in_relist_backoff([(False, 100.0), (True, 90.0)], 101.0)
