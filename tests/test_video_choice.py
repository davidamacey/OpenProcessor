"""The video choice (plan 13, card VC1): the presets, every refusal, the stored document, what the engine and the
still plan are told, and what a re-analysis may do to the outputs already stored. Pure rules, no I/O."""

from __future__ import annotations

from typing import get_args

import pytest
from _switch_sets import ALL, NONE, faces_switch

from src.domain import processing_words as words
from src.domain.stage_choice import ChoiceError
from src.domain.video_choice import (
    SAMPLE_INTERVALS_S,
    VIDEO,
    VIDEO_STAGES,
    EngineTasks,
    VideoChoice,
    VideoFacts,
    VideoPresetName,
    VideoStage,
    analysed_form,
    analysed_video_choice,
    engine_class_labels,
    engine_tasks,
    is_fixed_set,
    narrow_video,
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
    detectors={
        DEFAULT: ('person', 'car', 'traffic light'),
        'plate_det': ('plate',),
    },
    not_detect=frozenset({'pose_model'}),
    pose_installed=False,
    segmenter_configured=False,
)
_POSE_FACTS = VideoFacts(
    default_detector=DEFAULT,
    detectors=FACTS.detectors,
    not_detect=FACTS.not_detect,
    pose_installed=True,
    segmenter_configured=False,
)
_SEGMENTER_FACTS = VideoFacts(
    default_detector=DEFAULT,
    detectors=FACTS.detectors,
    not_detect=FACTS.not_detect,
    pose_installed=False,
    segmenter_configured=True,
)
FULL: frozenset[VideoStage] = frozenset({'detect', 'faces', 'embed_frame', 'ocr'})


def _resolve(**kw) -> VideoChoice:
    kw.setdefault('allowed', faces_switch(True))
    kw.setdefault('facts', FACTS)
    return resolve_video_choice(**kw)


def _refusal(**kw) -> tuple[str, str | None]:
    with pytest.raises(ChoiceError) as err:
        _resolve(**kw)
    return err.value.reason, err.value.stage


def _stored(stages: dict[str, bool] | None = None, **extra) -> dict:
    stages = stages or {
        'detect': True,
        'embed_frame': True,
        'ocr': True,
        'pose': False,
        'open_vocab': False,
    }
    return {
        'preset': 'custom',
        'stages': stages,
        'detector': None,
        'classes': [],
        'sample_every_s': 2.0,
        'keep_stills': False,
        **extra,
    }


class TestFamily:
    def test_the_vocabulary_and_the_built_stages(self) -> None:
        assert VIDEO_STAGES == (
            'detect',
            'faces',
            'embed_frame',
            'ocr',
            'plates',
            'pose',
            'open_vocab',
        )
        assert VIDEO.built == FULL | {'plates', 'pose', 'open_vocab'}
        assert VIDEO.allowed == frozenset(VIDEO_STAGES)

    def test_label_objects_is_a_preset_of_detect_alone(self) -> None:
        assert set(VIDEO.presets) == {'full', 'find_in_videos', 'label_objects'}
        assert set(get_args(VideoPresetName)) == {
            'full',
            'find_in_videos',
            'label_objects',
            'custom',
        }
        assert VIDEO.presets['label_objects'] == frozenset({'detect'})

    def test_every_stage_preset_feature_and_refusal_has_its_words(self) -> None:
        for stage in VIDEO_STAGES:
            assert words.VIDEO.stage_labels[stage]
            assert words.VIDEO.stage_descriptions[stage]
        for preset in get_args(VideoPresetName):
            assert words.VIDEO.preset_labels[preset]
            assert words.VIDEO.preset_descriptions[preset]
        assert set(words.VIDEO.feature_labels) == set(VIDEO.feature_needs)
        assert set(words.VIDEO.feature_off_sentences) == set(VIDEO.feature_needs)


class TestResolve:
    def test_full_is_today_and_find_in_videos_has_no_detector(self) -> None:
        full = _resolve(preset='full')
        assert (full.preset, full.stages) == ('full', FULL)
        assert (full.detector, full.classes, full.sample_every_s, full.keep_stills) == (
            None,
            (),
            2.0,
            False,
        )
        assert _resolve(preset='find_in_videos').stages == frozenset(
            {'faces', 'embed_frame', 'ocr'}
        )

    def test_a_preset_leaves_faces_out_while_the_ceiling_is_off_and_a_set_is_refused(self) -> None:
        assert _resolve(preset='full', allowed=faces_switch(False)).stages == FULL - {'faces'}
        assert _resolve(preset='full', allowed=faces_switch(False)).preset == 'full'
        assert _refusal(stages=['detect', 'faces'], allowed=faces_switch(False)) == (
            'faces_disabled',
            'faces',
        )

    def test_a_set_equal_to_a_preset_is_stored_under_its_name_any_other_under_custom(self) -> None:
        assert _resolve(stages=['faces', 'embed_frame', 'ocr']).preset == 'find_in_videos'
        assert _resolve(stages=['ocr']).preset == 'custom'

    def test_an_empty_set_is_allowed(self) -> None:
        assert _resolve(stages=[]).stages == frozenset()

    def test_custom_is_not_a_preset_to_pick(self) -> None:
        assert _refusal(preset='custom') == ('preset_not_supported', 'custom')

    def test_an_unknown_stage_is_refused_by_name(self) -> None:
        assert _refusal(stages=['detect', 'zzz']) == ('stage_not_supported', 'zzz')

    def test_prompts_need_the_stills_kept_and_a_segmenter(self) -> None:
        assert _refusal(stages=['ocr', 'open_vocab']) == ('missing_dependency', 'keep_stills')
        assert _refusal(stages=['open_vocab'], keep_stills=True) == ('model_missing', 'open_vocab')
        choice = _resolve(stages=['open_vocab'], keep_stills=True, facts=_SEGMENTER_FACTS)
        assert (choice.stages, choice.keep_stills) == (frozenset({'open_vocab'}), True)

    def test_label_objects_is_detect_with_the_stills_kept_and_the_preset_sets_them(self) -> None:
        choice = _resolve(preset='label_objects')
        assert (choice.preset, choice.stages, choice.keep_stills) == (
            'label_objects',
            frozenset({'detect'}),
            True,
        )
        # the same set asked as a set, with the stills kept, is the same preset
        assert _resolve(stages=['detect'], keep_stills=True).preset == 'label_objects'

    def test_label_objects_with_the_stills_stated_off_is_refused_never_switched_on(self) -> None:
        assert _refusal(preset='label_objects', keep_stills=False) == (
            'missing_dependency',
            'keep_stills',
        )
        assert _resolve(preset='label_objects', keep_stills=True).keep_stills is True
        assert _resolve(preset='full', keep_stills=False).keep_stills is False

    def test_detect_alone_with_the_stills_off_is_custom_never_label_objects(self) -> None:
        choice = _resolve(stages=['detect'])
        assert (choice.preset, choice.keep_stills) == ('custom', False)

    def test_pose_keeps_stills_and_a_set_with_it_and_the_stills_off_is_refused(self) -> None:
        assert _refusal(stages=['pose']) == ('missing_dependency', 'keep_stills')
        assert _refusal(stages=['detect', 'pose']) == ('missing_dependency', 'keep_stills')
        choice = _resolve(stages=['detect', 'pose'], keep_stills=True, facts=_POSE_FACTS)
        assert (choice.preset, choice.keep_stills) == ('custom', True)

    def test_the_refusal_for_the_stills_says_what_to_turn_on(self) -> None:
        sentence = words.refusal('missing_dependency', 'keep_stills', words.VIDEO)
        assert sentence == 'Keeping stills for labeling must be on first.'

    def test_pose_needs_its_model_after_the_stills_rule(self) -> None:
        assert _refusal(stages=['pose'], keep_stills=True) == ('model_missing', 'pose')

    @pytest.mark.parametrize('interval', [0.0, 3.0, -1.0, 2.5, 60.0])
    def test_an_interval_that_is_not_offered_is_refused(self, interval: float) -> None:
        assert _refusal(preset='full', sample_every_s=interval)[0] == 'bad_interval'

    @pytest.mark.parametrize('interval', SAMPLE_INTERVALS_S)
    def test_every_offered_interval_is_accepted(self, interval: float) -> None:
        assert _resolve(preset='full', sample_every_s=interval).sample_every_s == interval

    def test_a_named_detector_must_be_installed_and_a_box_detector(self) -> None:
        assert _resolve(preset='full', detector='plate_det').detector == 'plate_det'
        assert _refusal(preset='full', detector='nothing_here') == ('model_missing', 'detect')
        assert _refusal(preset='full', detector='pose_model') == (
            'detector_not_detect',
            'pose_model',
        )

    def test_a_default_detector_that_is_not_installed_is_model_missing(self) -> None:
        gone = VideoFacts(
            DEFAULT, {}, frozenset(), pose_installed=False, segmenter_configured=False
        )
        with pytest.raises(ChoiceError) as err:
            _resolve(preset='full', facts=gone)
        assert (err.value.reason, err.value.stage) == ('model_missing', 'detect')
        assert _resolve(preset='find_in_videos', facts=gone).stages  # no detect: nothing missing

    def test_classes_are_names_normalized_sorted_and_checked_against_the_detector(self) -> None:
        choice = _resolve(preset='full', classes=['Traffic Light', 'car', 'car'])
        assert choice.classes == ('car', 'traffic_light')
        assert _refusal(preset='full', classes=['car', 'dog']) == ('unknown_class', 'dog')
        assert _refusal(preset='full', classes=['  '])[0] == 'unknown_class'
        # a class belongs to the detector asked for, never to another model's vocabulary
        assert _refusal(preset='full', detector='plate_det', classes=['car']) == (
            'unknown_class',
            'car',
        )

    def test_a_detector_and_classes_are_ignored_while_detect_is_off(self) -> None:
        choice = _resolve(preset='find_in_videos', detector='nothing_here', classes=['dog'])
        assert (choice.detector, choice.classes) == (None, ())

    def test_exactly_one_of_preset_and_stages(self) -> None:
        with pytest.raises(ValueError, match='exactly one'):
            _resolve()
        with pytest.raises(ValueError, match='exactly one'):
            _resolve(preset='full', stages=['ocr'])


class TestUnrunnable:
    def test_each_stage_says_why_this_server_cannot_run_it(self) -> None:
        assert unrunnable(FACTS, detector=None, allowed=ALL) == {
            'pose': 'model_missing',
            'open_vocab': 'model_missing',
        }
        assert unrunnable(FACTS, detector='nothing_here', allowed=NONE) == {
            'detect': 'model_missing',
            'faces': 'faces_disabled',
            'plates': 'plates_disabled',
            'pose': 'model_missing',
            'open_vocab': 'model_missing',
        }
        assert unrunnable(_POSE_FACTS, detector=None, allowed=ALL) == {
            'open_vocab': 'model_missing'
        }
        assert unrunnable(_SEGMENTER_FACTS, detector=None, allowed=ALL) == {'pose': 'model_missing'}


class TestStored:
    def test_no_document_reads_as_full_with_the_default_detector_and_interval(self) -> None:
        choice = stored_video_choice(None, allowed=faces_switch(True), on=faces_switch(True))
        assert (choice.preset, choice.stages) == ('full', FULL)
        assert (choice.detector, choice.classes, choice.sample_every_s, choice.keep_stills) == (
            None,
            (),
            2.0,
            False,
        )

    def test_faces_come_from_the_library_and_the_deployment_never_from_the_document(self) -> None:
        for library, deployment, faces in (
            (True, True, True),
            (True, False, False),
            (False, True, False),
        ):
            choice = stored_video_choice(
                None, allowed=faces_switch(deployment), on=faces_switch(library)
            )
            assert ('faces' in choice.stages) is faces
        doc = _stored()
        assert 'faces' not in doc['stages']
        assert (
            stored_video_choice(doc, allowed=faces_switch(True), on=faces_switch(True)).stages
            == FULL
        )
        assert stored_video_choice(
            doc, allowed=faces_switch(True), on=faces_switch(False)
        ).stages == FULL - {'faces'}

    def test_what_is_written_reads_back_as_the_same_choice(self) -> None:
        wrote = _resolve(
            stages=['detect', 'ocr'],
            detector='plate_det',
            classes=['plate'],
            sample_every_s=5.0,
            keep_stills=True,
        )
        form = stored_video_form(wrote)
        assert 'faces' not in form['stages']
        assert 'plates' not in form['stages']
        assert set(form['stages']) == set(VIDEO_STAGES) - {'faces', 'plates'}
        assert form['classes'] == ['plate']
        read = stored_video_choice(form, allowed=faces_switch(True), on=faces_switch(True))
        assert read == VideoChoice(
            'custom', frozenset({'detect', 'ocr', 'faces'}), 'plate_det', ('plate',), 5.0, True
        )

    def test_the_stored_preset_is_not_trusted(self) -> None:
        doc = _stored(preset='find_in_videos')
        assert (
            stored_video_choice(doc, allowed=faces_switch(True), on=faces_switch(False)).preset
            == 'full'
        )

    @pytest.mark.parametrize(
        'document',
        [
            [],
            'full',
            {},
            {'preset': 'custom', 'stages': {}},
            {**_stored(), 'extra': 1},
            {k: v for k, v in _stored().items() if k != 'classes'},
            {**_stored(), 'preset': 'nonsense'},
            {**_stored(), 'stages': 'all'},
            {**_stored(), 'stages': {'detect': True}},
            {**_stored(), 'detector': 7},
            {**_stored(), 'classes': 'car'},
            {**_stored(), 'classes': [1]},
            {**_stored(), 'sample_every_s': '2'},
            {**_stored(), 'sample_every_s': True},
            {**_stored(), 'keep_stills': 'yes'},
            _stored(
                {
                    'detect': False,
                    'embed_frame': True,
                    'ocr': True,
                    'pose': False,
                    'open_vocab': False,
                },
                detector='x',
            ),
            _stored(
                {
                    'detect': False,
                    'embed_frame': True,
                    'ocr': True,
                    'pose': False,
                    'open_vocab': False,
                },
                classes=['car'],
            ),
        ],
    )
    def test_a_document_of_the_wrong_shape_is_refused_never_repaired(self, document) -> None:
        with pytest.raises(ChoiceError) as err:
            stored_video_choice(document, allowed=faces_switch(True), on=faces_switch(True))
        assert err.value.reason == 'stored_malformed'

    def test_a_stage_the_vocabulary_lacks_and_a_bad_interval_are_named(
        self,
    ) -> None:
        bad = _stored({**_stored()['stages'], 'warp': True})
        with pytest.raises(ChoiceError) as err:
            stored_video_choice(bad, allowed=faces_switch(True), on=faces_switch(True))
        assert (err.value.reason, err.value.stage) == ('stage_not_supported', 'warp')
        with pytest.raises(ChoiceError) as err:
            stored_video_choice(
                _stored(sample_every_s=3.0), allowed=faces_switch(True), on=faces_switch(True)
            )
        assert err.value.reason == 'bad_interval'

    def test_a_stored_pose_set_with_the_stills_off_is_refused_and_with_them_on_it_reads(
        self,
    ) -> None:
        pose = {**_stored()['stages'], 'pose': True}
        with pytest.raises(ChoiceError) as err:
            stored_video_choice(_stored(pose), allowed=faces_switch(True), on=faces_switch(True))
        assert (err.value.reason, err.value.stage) == ('missing_dependency', 'keep_stills')
        read = stored_video_choice(
            _stored(pose, keep_stills=True), allowed=faces_switch(True), on=faces_switch(True)
        )
        assert 'pose' in read.stages

    def test_a_stored_label_objects_reads_as_the_preset_only_with_the_stills_kept(self) -> None:
        only = {
            'detect': True,
            'embed_frame': False,
            'ocr': False,
            'pose': False,
            'open_vocab': False,
        }
        on = stored_video_choice(
            _stored(only, keep_stills=True), allowed=faces_switch(True), on=faces_switch(False)
        )
        off = stored_video_choice(_stored(only), allowed=faces_switch(True), on=faces_switch(False))
        assert (on.preset, off.preset) == ('label_objects', 'custom')

    def test_a_stored_choice_whose_model_is_gone_still_reads(self) -> None:
        gone = _stored(detector='removed_model')
        choice = stored_video_choice(gone, allowed=faces_switch(True), on=faces_switch(True))
        assert choice.detector == 'removed_model'


class TestNarrow:
    def test_a_file_may_drop_stages_and_never_add_one(self) -> None:
        library = _resolve(preset='full', detector='plate_det', classes=['plate'])
        narrowed = narrow_video(library, {'ocr': False})
        assert narrowed.stages == FULL - {'ocr'}
        assert narrowed.preset == 'custom'
        assert (narrowed.detector, narrowed.classes) == ('plate_det', ('plate',))
        assert narrow_video(library, {'ocr': True}) == library
        off = _resolve(preset='find_in_videos')
        with pytest.raises(ChoiceError) as err:
            narrow_video(off, {'detect': True})
        assert (err.value.reason, err.value.stage) == ('stage_not_in_choice', 'detect')
        with pytest.raises(ChoiceError) as err:
            narrow_video(off, {'zzz': False})
        assert err.value.reason == 'stage_not_supported'

    def test_narrowing_to_detect_alone_names_label_objects_only_while_the_stills_are_kept(
        self,
    ) -> None:
        kept = _resolve(preset='full', keep_stills=True)
        loose = _resolve(preset='full')
        drop = {'faces': False, 'embed_frame': False, 'ocr': False}
        assert narrow_video(kept, drop).preset == 'label_objects'
        assert narrow_video(loose, drop).preset == 'custom'

    def test_dropping_detect_drops_the_detector_and_the_classes(self) -> None:
        library = _resolve(preset='full', detector='plate_det', classes=['plate'])
        narrowed = narrow_video(library, {'detect': False})
        assert (narrowed.detector, narrowed.classes) == (None, ())


class TestWhatTheEngineAndTheStillsAreTold:
    @pytest.mark.parametrize(
        ('preset', 'object_model', 'faces', 'branches'),
        [
            (
                'full',
                DEFAULT,
                True,
                ('embed_frame', 'faces', 'face_embed', 'ocr', 'signals'),
            ),
            (
                'find_in_videos',
                None,
                True,
                ('embed_frame', 'faces', 'face_embed', 'ocr', 'signals'),
            ),
        ],
    )
    def test_every_preset(self, preset, object_model, faces, branches) -> None:
        choice = _resolve(preset=preset)
        tasks = engine_tasks(choice, default_detector=DEFAULT)
        assert (tasks.object_model, tasks.faces, tasks.classes, tasks.sample_every_s) == (
            object_model,
            faces,
            (),
            2.0,
        )
        assert still_branches(choice) == branches

    def test_a_named_detector_classes_and_interval_reach_the_engine(self) -> None:
        choice = _resolve(
            stages=['detect'], detector='plate_det', classes=['plate'], sample_every_s=10.0
        )
        tasks = engine_tasks(choice, default_detector=DEFAULT)
        assert (tasks.object_model, tasks.classes, tasks.faces, tasks.sample_every_s) == (
            'plate_det',
            ('plate',),
            False,
            10.0,
        )

    def test_the_quality_signals_run_on_every_still_even_with_nothing_chosen(self) -> None:
        assert still_branches(_resolve(stages=[])) == ('signals',)
        assert still_branches(_resolve(stages=['ocr'])) == ('ocr', 'signals')

    def test_pose_is_a_branch_of_the_still_and_label_objects_runs_only_the_signals(self) -> None:
        pose = _resolve(stages=['pose'], keep_stills=True, facts=_POSE_FACTS)
        assert still_branches(pose) == ('pose', 'signals')
        assert still_branches(_resolve(preset='label_objects')) == ('signals',)

    def test_faces_off_leaves_the_face_branches_and_the_face_task_out(self) -> None:
        choice = _resolve(preset='full', allowed=faces_switch(False))
        assert 'faces' not in still_branches(choice)
        assert engine_tasks(choice, default_detector=DEFAULT).faces is False


def _asked(*stages: str, **kw) -> VideoChoice:
    return _resolve(stages=list(stages), **kw)


def _kinds(losses) -> list[tuple[str, str]]:
    return [(loss.kind, loss.stage) for loss in losses]


class TestReanalysis:
    def test_a_run_that_would_run_pose_with_the_stills_off_is_refused_not_switched_on(self) -> None:
        with pytest.raises(ChoiceError) as err:
            reanalysis_plan(
                _asked('ocr'),
                FULL | {'pose'},
                None,
                allowed=faces_switch(True),
                facts=_POSE_FACTS,
            )
        assert (err.value.reason, err.value.stage) == ('missing_dependency', 'keep_stills')
        run, _ = reanalysis_plan(
            _asked('ocr', keep_stills=True),
            FULL | {'pose'},
            None,
            allowed=faces_switch(True),
            facts=_POSE_FACTS,
        )
        assert 'pose' in run.stages
        assert run.keep_stills

    def test_a_reanalysis_that_ends_as_detect_alone_is_label_objects_only_with_the_stills_on(
        self,
    ) -> None:
        only, _ = reanalysis_plan(
            _asked('detect', keep_stills=True), None, None, allowed=faces_switch(True), facts=FACTS
        )
        bare, _ = reanalysis_plan(
            _asked('detect'), None, None, allowed=faces_switch(True), facts=FACTS
        )
        assert (only.preset, bare.preset) == ('label_objects', 'custom')

    def test_ocr_asked_after_a_full_analysis_runs_all_four_stages_and_loses_nothing(self) -> None:
        run, losses = reanalysis_plan(
            _asked('ocr'), FULL, None, allowed=faces_switch(True), facts=FACTS
        )
        assert run.stages == FULL
        assert run.preset == 'full'
        assert losses == ()

    def test_a_video_never_analysed_runs_exactly_what_is_asked(self) -> None:
        asked = _asked('ocr')
        assert reanalysis_plan(asked, None, None, allowed=faces_switch(True), facts=FACTS) == (
            asked,
            (),
        )

    def test_the_detector_that_ran_is_the_stored_one_when_the_default_has_changed_since(
        self,
    ) -> None:
        ran: dict[str, object] = {
            'detector': None,
            'classes': [],
            'models': {'object': 'plate_det'},
        }
        # the video ran on plate_det (the default then); asking for today's default replaces it
        _, losses = reanalysis_plan(
            _asked('detect', detector=DEFAULT), FULL, ran, allowed=faces_switch(True), facts=FACTS
        )
        assert _kinds(losses) == [('detector_replaced', 'detect')]
        # a bare re-analysis keeps the detector that ran, not today's default
        kept, none = reanalysis_plan(
            _asked('ocr'), FULL, ran, allowed=faces_switch(True), facts=FACTS
        )
        assert none == ()
        assert kept.detector == 'plate_det'

    def test_a_run_started_continues_with_the_detector_that_ran(self) -> None:
        ran = _stored(models={'object': 'plate_det'})
        back = analysed_video_choice(['detect', 'ocr'], ran, 10.0)
        assert back.detector == 'plate_det'

    def test_a_new_detector_for_a_stored_detect_is_a_loss_and_a_same_one_is_not(self) -> None:
        stored: dict[str, object] = {'detector': None, 'classes': []}
        run, losses = reanalysis_plan(
            _asked('detect', detector='plate_det'),
            FULL,
            stored,
            allowed=faces_switch(True),
            facts=FACTS,
        )
        assert _kinds(losses) == [('detector_replaced', 'detect')]
        assert run.detector == 'plate_det'
        # naming the detector the video already used (the default, stored as None) replaces nothing
        _, none = reanalysis_plan(
            _asked('detect', detector=DEFAULT),
            FULL,
            stored,
            allowed=faces_switch(True),
            facts=FACTS,
        )
        assert none == ()

    def test_an_ask_without_detect_keeps_the_stored_detector_and_classes(self) -> None:
        stored = {'detector': 'plate_det', 'classes': ['plate']}
        run, losses = reanalysis_plan(
            _asked('ocr'), FULL, stored, allowed=faces_switch(True), facts=FACTS
        )
        assert (run.detector, run.classes, losses) == ('plate_det', ('plate',), ())

    def test_classes_narrower_than_the_stored_ones_are_a_loss_wider_ones_are_not(self) -> None:
        stored = {'detector': None, 'classes': ['car', 'person']}
        _, narrower = reanalysis_plan(
            _asked('detect', classes=['car']), FULL, stored, allowed=faces_switch(True), facts=FACTS
        )
        assert _kinds(narrower) == [('classes_narrowed', 'detect')]
        _, wider = reanalysis_plan(
            _asked('detect', classes=['car', 'person', 'traffic light']),
            FULL,
            stored,
            allowed=faces_switch(True),
            facts=FACTS,
        )
        assert wider == ()
        _, everything = reanalysis_plan(
            _asked('detect'), FULL, stored, allowed=faces_switch(True), facts=FACTS
        )
        assert everything == ()
        # stored: every class; asked: some of them
        _, some = reanalysis_plan(
            _asked('detect', classes=['car']),
            FULL,
            {'detector': None, 'classes': []},
            allowed=faces_switch(True),
            facts=FACTS,
        )
        assert _kinds(some) == [('classes_narrowed', 'detect')]

    def test_faces_now_off_is_a_loss_and_the_run_has_no_faces(self) -> None:
        run, losses = reanalysis_plan(
            _asked('ocr', allowed=faces_switch(False)),
            FULL,
            None,
            allowed=faces_switch(False),
            facts=FACTS,
        )
        assert _kinds(losses) == [('faces_off', 'faces')]
        assert run.stages == FULL - {'faces'}

    def test_a_stored_stage_whose_model_is_gone_is_a_loss_and_not_run(self) -> None:
        gone = VideoFacts(
            DEFAULT, {}, frozenset(), pose_installed=False, segmenter_configured=False
        )
        run, losses = reanalysis_plan(
            _asked('ocr'), FULL, None, allowed=faces_switch(True), facts=gone
        )
        assert _kinds(losses) == [('stage_not_runnable', 'detect')]
        assert 'detect' not in run.stages
        assert (run.detector, run.classes) == (None, ())

    def test_a_video_analysed_before_choices_were_recorded_has_the_default_detector(self) -> None:
        # analysed_choice is NULL: the detector was the default, so naming it replaces nothing
        _, none = reanalysis_plan(
            _asked('detect', detector=DEFAULT), FULL, None, allowed=faces_switch(True), facts=FACTS
        )
        assert none == ()
        _, replaced = reanalysis_plan(
            _asked('detect', detector='plate_det'),
            FULL,
            None,
            allowed=faces_switch(True),
            facts=FACTS,
        )
        assert _kinds(replaced) == [('detector_replaced', 'detect')]

    def test_the_interval_is_the_asked_one_and_is_not_a_loss(self) -> None:
        run, losses = reanalysis_plan(
            _asked('ocr', sample_every_s=10.0),
            FULL,
            {'detector': None, 'classes': []},
            allowed=faces_switch(True),
            facts=FACTS,
        )
        assert (run.sample_every_s, losses) == (10.0, ())

    def test_losses_come_in_stage_order(self) -> None:
        stored = {'detector': None, 'classes': ['car']}
        _, losses = reanalysis_plan(
            _asked('detect', detector='plate_det'),
            FULL,
            stored,
            allowed=faces_switch(False),
            facts=FACTS,
        )
        assert _kinds(losses) == [('detector_replaced', 'detect'), ('faces_off', 'faces')]
        assert [loss.stage for loss in losses] == sorted(
            (loss.stage for loss in losses), key=VIDEO_STAGES.index
        )


class TestReanalysisFollowsTheDetectorItKeeps:
    def test_classes_follow_the_detector_so_a_default_detector_ask_never_filters_a_kept_one(
        self,
    ) -> None:
        # the library default (full, the default detector, class car) is asked for a video analyzed with the plate
        # detector: the video keeps that detector, and the ask's `car` is not a class of it
        stored = {'detector': 'plate_det', 'classes': ['plate']}
        run, losses = reanalysis_plan(
            _asked('detect', 'faces', 'embed_frame', 'ocr', classes=['car']),
            FULL,
            stored,
            allowed=faces_switch(True),
            facts=FACTS,
        )
        assert (run.detector, run.classes, losses) == ('plate_det', ('plate',), ())

    def test_the_asked_classes_apply_when_the_detector_is_the_one_they_were_checked_against(
        self,
    ) -> None:
        run, _ = reanalysis_plan(
            _asked('detect', classes=['car']),
            FULL,
            {'detector': None, 'classes': []},
            allowed=faces_switch(True),
            facts=FACTS,
        )
        assert (run.detector, run.classes) == (None, ('car',))

    def test_a_kept_detector_that_is_gone_is_replaced_by_the_default_and_said(self) -> None:
        stored = {'detector': 'removed_model', 'classes': ['plate']}
        run, losses = reanalysis_plan(
            _asked('detect', classes=['car']), FULL, stored, allowed=faces_switch(True), facts=FACTS
        )
        assert (run.detector, run.classes) == (None, ('car',))
        assert _kinds(losses) == [('detector_replaced', 'detect')]

    def test_a_kept_detector_that_is_gone_is_a_loss_when_the_ask_does_not_run_detect(self) -> None:
        stored = {'detector': 'removed_model', 'classes': []}
        run, losses = reanalysis_plan(
            _asked('ocr'), FULL, stored, allowed=faces_switch(True), facts=FACTS
        )
        assert 'detect' not in run.stages
        assert _kinds(losses) == [('stage_not_runnable', 'detect')]

    def test_a_video_that_never_ran_detect_takes_the_asked_detector_without_a_loss(self) -> None:
        run, losses = reanalysis_plan(
            _asked('detect', detector='plate_det'),
            frozenset({'ocr'}),
            {'detector': None, 'classes': []},
            allowed=faces_switch(True),
            facts=FACTS,
        )
        assert (run.detector, losses) == ('plate_det', ())

    @pytest.mark.parametrize(
        'stored',
        [
            {'detector': 7, 'classes': []},
            {'detector': None, 'classes': 'car'},
            {'detector': None, 'classes': [1]},
            {'detector': '', 'classes': []},
        ],
    )
    def test_an_analysed_choice_of_the_wrong_shape_is_refused_not_guessed(self, stored) -> None:
        with pytest.raises(ChoiceError) as err:
            reanalysis_plan(_asked('ocr'), FULL, stored, allowed=faces_switch(True), facts=FACTS)
        assert err.value.reason == 'stored_malformed'


class TestStoredNames:
    @pytest.mark.parametrize('detector', ['', ' '])
    def test_an_empty_detector_name_is_not_a_name(self, detector: str) -> None:
        stages = {
            'detect': True,
            'embed_frame': True,
            'ocr': True,
            'pose': False,
            'open_vocab': False,
        }
        with pytest.raises(ChoiceError) as err:
            stored_video_choice(
                _stored(stages, detector=detector),
                allowed=faces_switch(True),
                on=faces_switch(True),
            )
        assert err.value.reason == 'stored_malformed'

    @pytest.mark.parametrize('name', ['Car', 'traffic light', 'car ', '', '__x'])
    def test_a_class_that_is_not_a_normalized_name_is_refused(self, name: str) -> None:
        stages = {
            'detect': True,
            'embed_frame': True,
            'ocr': True,
            'pose': False,
            'open_vocab': False,
        }
        with pytest.raises(ChoiceError) as err:
            stored_video_choice(
                _stored(stages, classes=[name]), allowed=faces_switch(True), on=faces_switch(True)
            )
        assert err.value.reason == 'stored_malformed'


class TestWhatARunIsToldAndRecords:
    """Plan 13, card VC6: the labels the engine filters on, the record a run's first window stores, and the run
    already started that reads it back."""

    def test_the_engine_is_told_the_detectors_own_labels_not_the_normalized_names(self) -> None:
        assert engine_class_labels(
            ('traffic_light', 'car'), ('person', 'car', 'traffic light')
        ) == (
            'traffic light',
            'car',
        )

    def test_a_class_the_detector_has_no_label_for_is_refused(self) -> None:
        with pytest.raises(ChoiceError) as raised:
            engine_class_labels(('plate',), ('person', 'car'))
        assert (raised.value.reason, raised.value.stage) == ('unknown_class', 'plate')

    def test_the_record_is_the_stored_form_and_the_model_that_ran(self) -> None:
        choice = _resolve(preset='full', classes=['car'], sample_every_s=5.0)
        tasks = engine_tasks(choice, default_detector=DEFAULT)
        record = analysed_form(choice, tasks)
        assert record == {**stored_video_form(choice), 'models': {'object': DEFAULT}}
        off = _resolve(stages=['ocr'])
        assert analysed_form(off, engine_tasks(off, default_detector=DEFAULT))['models'] == {
            'object': None
        }

    def test_a_run_started_reads_back_the_choice_its_first_window_stored(self) -> None:
        choice = _resolve(
            stages=['detect', 'ocr'], detector='plate_det', classes=['plate'], sample_every_s=10.0
        )
        tasks = engine_tasks(choice, default_detector=DEFAULT)
        record = analysed_form(choice, tasks)
        back = analysed_video_choice(sorted(choice.stages), record, 10.0)
        assert (back.stages, back.detector, back.classes, back.sample_every_s) == (
            choice.stages,
            'plate_det',
            ('plate',),
            10.0,
        )

    def test_a_run_record_reads_back_as_label_objects_only_with_the_stills_kept(self) -> None:
        for keep, name in ((True, 'label_objects'), (False, 'custom')):
            choice = _resolve(stages=['detect'], keep_stills=keep)
            record = analysed_form(choice, engine_tasks(choice, default_detector=DEFAULT))
            assert analysed_video_choice(['detect'], record, 2.0).preset == name

    def test_a_run_record_with_pose_and_the_stills_off_is_not_a_choice(self) -> None:
        with pytest.raises(ChoiceError) as raised:
            analysed_video_choice(['pose'], {'keep_stills': False}, 2.0)
        assert (raised.value.reason, raised.value.stage) == ('missing_dependency', 'keep_stills')

    @pytest.mark.parametrize(
        ('stages', 'record', 'step', 'reason'),
        [
            (['nonsense'], None, 2.0, 'stage_not_supported'),
            (['ocr'], None, 3.0, 'bad_interval'),
            (['ocr'], {'keep_stills': 'yes'}, 2.0, 'stored_malformed'),
            (['ocr'], {'detector': ''}, 2.0, 'stored_malformed'),
        ],
    )
    def test_a_record_that_is_not_a_choice_is_refused(
        self, stages: list[str], record: dict[str, object] | None, step: float, reason: str
    ) -> None:
        with pytest.raises(ChoiceError) as raised:
            analysed_video_choice(stages, record, step)
        assert raised.value.reason == reason

    def test_only_the_default_detector_on_every_class_is_the_fixed_set(self) -> None:
        def tasks(**kw: object) -> EngineTasks:
            return engine_tasks(_resolve(**kw), default_detector=DEFAULT)

        assert is_fixed_set(tasks(preset='full'), DEFAULT)
        assert not is_fixed_set(tasks(preset='full', classes=['car']), DEFAULT)
        assert not is_fixed_set(tasks(preset='full', detector='plate_det'), DEFAULT)
        assert not is_fixed_set(tasks(preset='find_in_videos'), DEFAULT)
