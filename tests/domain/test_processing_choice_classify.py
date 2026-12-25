"""The stage ``classify`` (plan 34 card J5): a classifier names each detected object again. It is stored like
any stage, in no preset, needs boxes (the detector's or the pose model's) and runs the engine branch
``classify_crops``."""

from __future__ import annotations

import pytest
from _switch_sets import ALL, NONE

from src.domain import processing_words as words
from src.domain.processing_choice import (
    KIND_ALLOWED,
    KINDS,
    PRESET_STAGES,
    STAGE_REQUIRES_ANY,
    ChoiceKind,
    engine_branches,
    ingest_plan,
    resolve_choice,
)
from src.domain.stage_choice import ChoiceError


@pytest.mark.parametrize('kind', KINDS)
def test_both_kinds_hold_classify_and_no_preset_sets_it(kind: ChoiceKind) -> None:
    assert 'classify' in KIND_ALLOWED[kind]
    for by_kind in PRESET_STAGES.values():
        assert 'classify' not in (by_kind[kind] or set())


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('boxes', ['detect', 'pose'])
def test_it_runs_the_classify_branch_after_the_boxes(kind: ChoiceKind, boxes: str) -> None:
    choice = resolve_choice(kind, stages={boxes, 'classify'}, allowed=ALL)
    assert engine_branches(choice) == (boxes, 'classify_crops')
    assert ingest_plan(choice).runs('classify_crops')


@pytest.mark.parametrize('kind', KINDS)
def test_without_a_box_stage_it_is_refused(kind: ChoiceKind) -> None:
    assert STAGE_REQUIRES_ANY['classify'] == ('detect', 'pose', 'obb')
    with pytest.raises(ChoiceError) as err:
        resolve_choice(kind, stages={'classify'}, allowed=NONE)
    assert (err.value.reason, err.value.stage) == ('missing_dependency', 'detect')


def test_its_words_are_served() -> None:
    assert words.STAGE_LABELS['classify'] == 'Classification'
    assert 'one of your classes' in words.STAGE_DESCRIPTIONS['classify']
    assert 'classify' in words.BACKFILL_SENTENCES
    assert words.FEATURE_LABELS['classification'] == 'Class suggestions'
    assert 'classification' in words.PRESET_DESCRIPTIONS['full']
