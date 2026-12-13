"""`plates` in the video family (plan 15 section 4.1): a switched stage that needs a detector with a vehicle class."""

from __future__ import annotations

from typing import Any

import pytest
from _switch_sets import ALL, NONE

from src.domain.stage_choice import ChoiceError
from src.domain.video_choice import (
    NEEDS_KEPT_STILLS,
    VIDEO,
    VIDEO_STAGES,
    VideoFacts,
    VideoStage,
    can_read_plates,
    reanalysis_plan,
    resolve_video_choice,
    still_branches,
    stored_video_choice,
    stored_video_form,
    unrunnable,
)


DEFAULT = 'yolo26_small_trt'
FACTS = VideoFacts(
    default_detector=DEFAULT,
    detectors={DEFAULT: ('person', 'car', 'traffic light'), 'plate_det': ('plate',)},
    not_detect=frozenset(),
    pose_installed=False,
    segmenter_configured=False,
)


def _refusal(**kw: object) -> tuple[str, str | None]:
    with pytest.raises(ChoiceError) as err:
        resolve_video_choice(allowed=ALL, facts=FACTS, **kw)  # type: ignore[arg-type]
    return err.value.reason, err.value.stage


def test_plates_is_a_switched_stage_that_needs_detect_and_is_in_no_preset() -> None:
    assert 'plates' in VIDEO_STAGES
    assert VIDEO.switched['plates'] == 'plates'
    assert VIDEO.requires['plates'] == ('detect',)
    assert all('plates' not in stages for stages in VIDEO.presets.values() if stages)
    assert 'plates' in VIDEO.built


def test_plates_do_not_ask_for_kept_stills_or_another_still_branch() -> None:
    """The analysis keeps one still per vehicle track whatever `keep_stills` says (section 4.4)."""
    assert 'plates' not in NEEDS_KEPT_STILLS
    with_plates = resolve_video_choice(
        stages=['detect', 'plates'], allowed=ALL, facts=FACTS, keep_stills=False
    )
    without = resolve_video_choice(stages=['detect'], allowed=ALL, facts=FACTS, keep_stills=False)
    assert still_branches(with_plates) == still_branches(without)


def test_a_write_naming_plates_with_a_detector_without_a_vehicle_is_refused() -> None:
    assert _refusal(stages=['detect', 'plates'], detector='plate_det') == (
        'no_vehicle_class',
        'plates',
    )


def test_classes_narrowed_to_no_vehicle_refuse_plates_and_one_vehicle_keeps_them() -> None:
    assert _refusal(stages=['detect', 'plates'], classes=['person']) == (
        'no_vehicle_class',
        'plates',
    )
    kept = resolve_video_choice(
        stages=['detect', 'plates'], classes=['car', 'person'], allowed=ALL, facts=FACTS
    )
    assert 'plates' in kept.stages


def test_plates_need_detect_and_their_switch() -> None:
    assert _refusal(stages=['plates']) == ('missing_dependency', 'detect')
    with pytest.raises(ChoiceError) as err:
        resolve_video_choice(stages=['detect', 'plates'], allowed=NONE, facts=FACTS)
    assert (err.value.reason, err.value.stage) == ('plates_disabled', 'plates')


def test_a_preset_never_names_plates_and_is_still_that_preset_with_them_read_on() -> None:
    written = resolve_video_choice(preset='full', allowed=ALL, facts=FACTS)
    assert 'plates' not in written.stages
    assert stored_video_form(written)['stages'].keys().isdisjoint({'plates', 'faces'})
    read = stored_video_choice(stored_video_form(written), allowed=ALL, on=ALL, facts=FACTS)
    assert 'plates' in read.stages
    assert read.preset == 'full'


def test_a_stored_document_without_a_plates_key_reads() -> None:
    doc: dict[str, Any] = {
        'preset': 'custom',
        'stages': {
            'detect': True,
            'embed_frame': False,
            'ocr': False,
            'pose': False,
            'open_vocab': False,
        },
        'detector': None,
        'classes': [],
        'sample_every_s': 2.0,
        'keep_stills': False,
    }
    assert 'plates' not in doc['stages']
    on = stored_video_choice(doc, allowed=ALL, on=ALL, facts=FACTS)
    assert on.stages == {'detect', 'faces', 'plates'}
    off = stored_video_choice(doc, allowed=ALL, on=frozenset({'faces'}), facts=FACTS)
    assert off.stages == {'detect', 'faces'}


def test_a_read_does_not_add_plates_without_detect_or_without_a_vehicle() -> None:
    base: dict[str, Any] = {
        'preset': 'custom',
        'stages': {
            'detect': False,
            'embed_frame': True,
            'ocr': False,
            'pose': False,
            'open_vocab': False,
        },
        'detector': None,
        'classes': [],
        'sample_every_s': 2.0,
        'keep_stills': False,
    }
    assert 'plates' not in stored_video_choice(base, allowed=ALL, on=ALL).stages
    detecting = {**base, 'stages': {**base['stages'], 'detect': True}}
    narrowed = {**detecting, 'classes': ['person']}
    assert 'plates' not in stored_video_choice(narrowed, allowed=ALL, on=ALL).stages
    plate_only = {**detecting, 'detector': 'plate_det'}
    assert 'plates' in stored_video_choice(plate_only, allowed=ALL, on=ALL).stages  # classes alone
    assert 'plates' not in stored_video_choice(plate_only, allowed=ALL, on=ALL, facts=FACTS).stages
    assert (
        'plates'
        not in stored_video_choice(None, allowed=ALL, on=ALL, facts=_without_vehicles()).stages
    )
    assert 'plates' in stored_video_choice(None, allowed=ALL, on=ALL, facts=FACTS).stages


def _without_vehicles() -> VideoFacts:
    return VideoFacts(
        default_detector=DEFAULT,
        detectors={DEFAULT: ('person',)},
        not_detect=frozenset(),
        pose_installed=False,
        segmenter_configured=False,
    )


def test_can_read_plates_by_kept_classes_and_the_detectors_classes() -> None:
    assert can_read_plates(None, (), None)
    assert can_read_plates(None, ('car',), FACTS)
    assert not can_read_plates(None, ('person',), FACTS)
    assert not can_read_plates('plate_det', (), FACTS)
    assert not can_read_plates('gone', (), FACTS)


def test_the_page_says_why_a_detector_without_a_vehicle_cannot_read_plates() -> None:
    assert unrunnable(FACTS, detector='plate_det', allowed=ALL)['plates'] == 'no_vehicle_class'
    assert 'plates' not in unrunnable(FACTS, detector=None, allowed=ALL)
    assert unrunnable(FACTS, detector=None, allowed=NONE)['plates'] == 'plates_disabled'


def test_a_reanalysis_that_replaces_the_detector_for_a_stored_plate_run_says_the_loss() -> None:
    asked = resolve_video_choice(
        stages=['detect'], detector='plate_det', allowed=ALL, facts=FACTS, keep_stills=False
    )
    run, losses = reanalysis_plan(
        asked, frozenset({'detect', 'plates'}), None, allowed=ALL, facts=FACTS
    )
    assert 'plates' not in run.stages
    assert ('stage_not_runnable', 'plates') in {(loss.kind, loss.stage) for loss in losses}


def test_the_features_of_plates_and_following_say_what_they_need() -> None:
    from src.domain.stage_choice import effects

    detect: frozenset[VideoStage] = frozenset({'detect'})
    states = {e.feature: (e.available, e.needs) for e in effects(VIDEO, detect)}
    assert states['video_plates'] == (False, ('plates',))
    assert states['video_following'] == (True, ('detect',))
    both: frozenset[VideoStage] = frozenset({'detect', 'plates'})
    on = {e.feature: e.available for e in effects(VIDEO, both)}
    assert on['video_plates'] is True


def test_the_served_row_of_plates_says_why_it_cannot_run_and_where_it_is_switched() -> None:
    from src.domain.processing_words import PLATES_SWITCH_NOTE
    from src.services.curation.processing_view_video import build_video_view

    choice = resolve_video_choice(
        stages=['detect'], detector='plate_det', allowed=ALL, facts=FACTS, keep_stills=False
    )
    view = build_video_view(
        choice, FACTS, revision=1, allowed=ALL, faces_off_sentence=None, photo_stages=None
    )
    row = next(r for r in view.stage_rows if r.stage == 'plates')
    assert row.available is False
    assert row.unavailable_reason == (
        'Plates need a detector that finds cars, trucks, buses or motorcycles.'
    )
    assert row.note == PLATES_SWITCH_NOTE
    assert row.needs == ['detect']
