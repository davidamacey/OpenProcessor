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
