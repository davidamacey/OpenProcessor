"""The stage ``obb`` (plan 34 card J7): a rotated-box model finds objects with their outline. It is stored like any
stage, in no preset, runs the engine branch ``obb`` and is a box source for the stages over the boxes."""

from __future__ import annotations

import pytest
from _switch_sets import ALL, NONE

from src.domain import processing_words as words
from src.domain.processing_choice import (
    FEATURE_NEEDS,
    KIND_ALLOWED,
    KINDS,
    PRESET_STAGES,
    ChoiceKind,
    engine_branches,
    ingest_plan,
    resolve_choice,
)
from src.services.library.video.send_stills import STILL_PHOTO_STAGES


@pytest.mark.parametrize('kind', KINDS)
def test_both_kinds_hold_obb_and_no_preset_sets_it(kind: ChoiceKind) -> None:
    assert 'obb' in KIND_ALLOWED[kind]
    for by_kind in PRESET_STAGES.values():
        assert 'obb' not in (by_kind[kind] or set())


@pytest.mark.parametrize('kind', KINDS)
def test_it_runs_the_obb_branch_with_no_other_stage(kind: ChoiceKind) -> None:
    choice = resolve_choice(kind, stages={'obb'}, allowed=NONE)
    assert engine_branches(choice) == ('obb',)
    assert ingest_plan(choice).runs('obb')


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize(
    ('stage', 'branch'), [('embed_crops', 'embed_crops'), ('classify', 'classify_crops')]
)
def test_the_stages_over_the_boxes_take_it_as_their_box_source(
    kind: ChoiceKind, stage: str, branch: str
) -> None:
    choice = resolve_choice(kind, stages={'obb', stage}, allowed=ALL)
    assert engine_branches(choice) == ('obb', branch)


def test_its_words_are_served() -> None:
    assert words.STAGE_LABELS['obb'] == 'Rotated boxes'
    assert 'rotated' in words.STAGE_DESCRIPTIONS['obb']
    assert FEATURE_NEEDS['rotated_boxes'] == ('obb',)
    assert words.FEATURE_LABELS['rotated_boxes'] == 'Rotated boxes'
    assert 'rotated boxes' in words.FEATURE_OFF_SENTENCES['rotated_boxes'].lower()
    assert 'rotated boxes' in words.PRESET_DESCRIPTIONS['full']
    assert 'rotated boxes' in words.STAGE_DESCRIPTIONS['classify']


def test_a_sent_video_still_runs_no_rotated_box_pass() -> None:
    """The still's boxes are its items; a second model pass would add another box per object."""
    assert STILL_PHOTO_STAGES.obb is False
