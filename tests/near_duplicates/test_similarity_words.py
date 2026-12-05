"""The plain-words similarity of a group member: a band, its words and a meter value, all derived
from the cut the run grouped at (no second copy of the thresholds)."""

from __future__ import annotations

from typing import get_args

import pytest

from src.db.repos import near_dup as near_dup_repo
from src.domain import near_dup as rules
from src.schemas.curation import near_duplicates as wire
from src.services.near_duplicates import member_views


@pytest.mark.parametrize(
    ('cosine', 'cut', 'band'),
    [
        (0.995, 0.98, 'nearly_identical'),
        (0.99, 0.98, 'nearly_identical'),
        (0.985, 0.98, 'very_similar'),
        (0.98, 0.98, 'very_similar'),
        (0.979, 0.98, 'similar'),
        # an encoder whose cut is looser has looser bands: the same 0.98 is "nearly identical"
        (0.98, 0.96, 'nearly_identical'),
        (0.965, 0.96, 'very_similar'),
        (0.955, 0.96, 'similar'),
    ],
)
def test_the_band_is_read_against_the_cut_the_run_used(
    cosine: float, cut: float, band: str
) -> None:
    assert rules.similarity_band(cosine, cut) == band


def test_every_band_has_words() -> None:
    assert set(rules.SIMILARITY_WORDS) == set(get_args(wire.SimilarityBand))
    assert rules.SIMILARITY_WORDS['nearly_identical'] == 'Nearly identical'


def test_the_meter_runs_from_the_loosest_allowed_cut_to_identical() -> None:
    assert rules.similarity_percent(1.0) == 100
    assert rules.similarity_percent(rules.MIN_LEAK_COSINE) == 0
    assert rules.similarity_percent(0.0) == 0
    assert rules.similarity_percent(1.2) == 100
    assert rules.similarity_percent(0.98) < rules.similarity_percent(0.99)


def test_the_cut_of_a_purpose_is_read_from_the_run_params() -> None:
    params = {'dedup_cosine': 0.98, 'leak_cosine': 0.95}
    assert rules.purpose_cut(params, 'dedup') == 0.98
    assert rules.purpose_cut(params, 'leak') == 0.95
    assert rules.purpose_cut({}, 'dedup') is None


def _view(cosine: float, *, rep: bool = False, cut: float | None = 0.98) -> wire.NearDupMemberView:
    return member_views.member_view(
        'image',
        ('m1', rep, cosine),
        {'m1': near_dup_repo.MemberFacts('i1', None, False)},
        {},
        {'m1': 'aaaaaaaaaaaa'},
        cut=cut,
    )


def test_a_member_serves_its_band_words_and_meter() -> None:
    similarity = _view(0.985).similarity
    assert similarity == wire.NearDupSimilarity(
        band='very_similar', words='Very similar', percent=rules.similarity_percent(0.985)
    )


def test_the_representative_has_no_similarity_to_itself() -> None:
    assert _view(1.0, rep=True).similarity is None


def test_a_run_without_a_cut_serves_no_similarity() -> None:
    assert _view(0.99, cut=None).similarity is None
