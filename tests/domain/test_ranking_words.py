"""The words of the ranking states: one for every state of the wire, and the status model carries its word."""

from __future__ import annotations

import typing

import pytest
from pydantic import ValidationError

from src.domain.ranking_words import RANKING_STATE_LABELS
from src.schemas.curation.library_today import RankingState, RankingStatus


def test_every_state_of_the_wire_has_a_word_and_no_word_lacks_a_state() -> None:
    assert set(RANKING_STATE_LABELS) == set(typing.get_args(RankingState))


def test_a_status_without_its_word_is_refused() -> None:
    example = RankingStatus.model_json_schema()['examples'][0]
    without = {k: v for k, v in example.items() if k != 'state_label'}
    with pytest.raises(ValidationError):
        RankingStatus.model_validate(without)
    assert (
        RankingStatus.model_validate(example).state_label == RANKING_STATE_LABELS[example['state']]
    )
