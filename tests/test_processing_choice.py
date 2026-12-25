"""The processing choice (plan 10, card P1): presets per kind, every refusal, the stored document and
the engine plan a choice gives. Pure rules, no I/O."""

from __future__ import annotations

from itertools import combinations
from typing import get_args

import pytest
from _switch_sets import ALL, NONE, faces_switch

from src.config.projects import ProjectKind
from src.domain import processing_words as words, stage_choice
from src.domain.processing_choice import (
    FAMILIES,
    FEATURE_NEEDS,
    KIND_ALLOWED,
    KINDS,
    PRESET_STAGES,
    PRESETS,
    STAGE_REQUIRES,
    STAGE_REQUIRES_ANY,
    STAGES,
    ChoiceKind,
    PresetName,
    ProcessingChoice,
    ProcessingStage,
    engine_branches,
    ingest_plan,
    narrow,
    resolve_choice,
    stored_choice,
    stored_form,
)
from src.domain.processing_plan import ALLOWED, PlanRequest, RouteKey, resolve
from src.domain.stage_choice import ChoiceError, ChoiceErrorReason, Switch
from tests._fake_args import fake_as


def _effects(choice: ProcessingChoice):
    return stage_choice.effects(FAMILIES[choice.kind], choice.stages)


def _set(name: PresetName, kind: ChoiceKind) -> frozenset[ProcessingStage]:
    chosen = PRESET_STAGES[name][kind]
    assert chosen is not None
    return chosen


_STORED_KEYS = [s for s in STAGES if s not in FAMILIES['library'].switched]
NAMED = tuple(p for p in PRESETS if p != 'custom')
SUPPORTED = [
    (kind, name) for kind in KINDS for name in NAMED if PRESET_STAGES[name][kind] is not None
]


def _refused(kind: ChoiceKind, **kw) -> ChoiceError:
    kw.setdefault('allowed', ALL)
    with pytest.raises(ChoiceError) as err:
        resolve_choice(kind, **kw)
    return err.value


def _reason(kind: ChoiceKind, stages: set[str], *, allowed: frozenset[Switch] = ALL) -> tuple:
    err = _refused(kind, stages=stages, allowed=allowed)
    return err.reason, err.stage


class TestVocabulary:
    def test_the_kind_vocabulary_is_the_project_kind(self) -> None:
        # declared here because the frame-engine image has no src.config; pinned equal
        assert set(KINDS) == set(get_args(ProjectKind))

    def test_every_dependency_names_known_stages(self) -> None:
        for stage, needs in STAGE_REQUIRES.items():
            assert stage in STAGES
            assert set(needs) <= set(STAGES)
            assert stage not in needs
        for stage, group in STAGE_REQUIRES_ANY.items():
            assert stage in STAGES
            assert set(group) <= set(STAGES)
            assert stage not in group

    def test_a_workspace_allows_a_subset_of_a_library(self) -> None:
        # ``face_traits`` is the one stage only a workspace holds: its own opt-in to the faces its filters read
        assert KIND_ALLOWED['workspace'] - {'face_traits'} < KIND_ALLOWED['library']
        assert KIND_ALLOWED['library'] == set(STAGES) - {'face_traits'}
        assert KIND_ALLOWED['workspace'] & {'face_traits'} == {'face_traits'}

    def test_every_word_exists(self) -> None:
        assert set(words.STAGE_LABELS) == set(words.STAGE_DESCRIPTIONS) == set(STAGES)
        assert set(words.PRESET_LABELS) == set(words.PRESET_DESCRIPTIONS) == set(PRESETS)
        assert set(words.FEATURE_LABELS) == set(words.FEATURE_OFF_SENTENCES) == set(FEATURE_NEEDS)
        assert set(words.REFUSAL_SENTENCES) == set(get_args(ChoiceErrorReason))

    def test_the_words_of_a_missing_stage_carry_its_label(self) -> None:
        text = words.refusal('missing_dependency', 'embed_crops')
        assert text == 'Object vectors must be on first.'


class TestPresets:
    @pytest.mark.parametrize('kind', KINDS)
    @pytest.mark.parametrize('name', NAMED)
    def test_every_preset_resolves_or_is_refused_for_its_reason(
        self, kind: ChoiceKind, name: PresetName
    ) -> None:
        wanted = PRESET_STAGES[name][kind]
        if wanted is None:
            assert (_refused(kind, preset=name).reason) == 'preset_not_supported'
            return
        choice = resolve_choice(kind, preset=name, allowed=faces_switch(True))
        assert (choice.preset, choice.stages) == (name, wanted)

    def test_photo_library_is_vectors_faces_text_duplicates_and_previews(self) -> None:
        assert _set('photo_library', 'library') == {
            'embed_frame',
            'faces',
            'ocr',
            'near_duplicates',
            'previews',
        }

    def test_photo_library_on_a_workspace_is_refused(self) -> None:
        err = _refused('workspace', preset='photo_library')
        assert (err.reason, err.stage) == ('preset_not_supported', 'photo_library')

    def test_custom_is_not_a_set_to_pick(self) -> None:
        assert _refused('library', preset='custom').reason == 'preset_not_supported'

    def test_full_leaves_out_previews_and_a_workspace_has_no_faces_text_or_signals(self) -> None:
        assert 'previews' not in _set('full', 'library')
        assert _set('full', 'workspace') == {
            'detect',
            'region',
            'embed_crops',
            'embed_frame',
            'near_duplicates',
            'clustering',
        }

    @pytest.mark.parametrize(('kind', 'name'), SUPPORTED)
    def test_a_stage_set_equal_to_a_preset_stores_that_preset_else_custom(
        self, kind: ChoiceKind, name: PresetName
    ) -> None:
        wanted = PRESET_STAGES[name][kind]
        assert wanted is not None
        assert resolve_choice(kind, stages=wanted, allowed=faces_switch(True)).preset == name

    def test_a_set_that_is_no_preset_is_custom(self) -> None:
        choice = resolve_choice('library', stages={'detect', 'ocr'}, allowed=faces_switch(True))
        assert choice.preset == 'custom'

    @pytest.mark.parametrize('faces_enabled', [True, False])
    def test_presets_of_one_kind_are_distinct_sets(self, faces_enabled: bool) -> None:
        for kind in KINDS:
            sets = [
                stage_choice.preset_stages(FAMILIES[kind], n, allowed=faces_switch(faces_enabled))
                for n in NAMED
            ]
            named = [s for s in sets if s is not None]
            assert len(set(named)) == len(named)

    def test_the_set_is_not_changed_to_fit_the_preset_name(self) -> None:
        stages = set(_set('full', 'library'))
        stages.discard('signals')
        assert (
            resolve_choice('library', stages=stages, allowed=faces_switch(True)).preset == 'custom'
        )

    def test_preset_named_matches_only_an_exact_set(self) -> None:
        def named(stages: set[ProcessingStage]) -> str:
            return stage_choice.preset_named(FAMILIES['library'], frozenset(stages))

        assert named({'detect', 'region'}) == 'detect_and_label'
        assert named({'detect'}) == 'custom'
        assert named(set()) == 'custom'


class TestPoseAndPromptStages:
    """Plan 13 card VC5: ``pose`` (an engine branch) and ``open_vocab`` (the segmenter pass after the
    ingest) are photo stages of both kinds, need nothing and are in no preset."""

    @pytest.mark.parametrize('kind', KINDS)
    @pytest.mark.parametrize('stage', ['pose', 'open_vocab', 'classify'])
    def test_both_kinds_hold_the_stage_and_no_preset_sets_it(
        self, kind: ChoiceKind, stage: str
    ) -> None:
        assert stage in STAGES
        assert stage in KIND_ALLOWED[kind]
        for name in NAMED:
            assert stage not in (PRESET_STAGES[name][kind] or set()), name

    @pytest.mark.parametrize('kind', KINDS)
    @pytest.mark.parametrize('stage', ['pose', 'open_vocab'])
    def test_the_stage_needs_nothing(self, kind: ChoiceKind, stage: str) -> None:
        assert stage not in STAGE_REQUIRES
        choice = resolve_choice(kind, stages={stage}, allowed=faces_switch(True))
        assert choice.stages == {stage}
        assert choice.preset == 'custom'

    def test_pose_is_the_engine_branch_of_the_same_name_and_open_vocab_is_none(self) -> None:
        pose = resolve_choice('library', stages={'detect', 'pose'}, allowed=faces_switch(True))
        assert engine_branches(pose) == ('detect', 'pose')
        prompts = resolve_choice('library', stages={'open_vocab'}, allowed=faces_switch(True))
        assert engine_branches(prompts) == ()

    def test_the_plan_of_a_pose_choice_is_one_a_route_accepts(self) -> None:
        kinds: tuple[tuple[ChoiceKind, RouteKey], ...] = (
            ('library', 'library_ingest'),
            ('workspace', 'curation_ingest'),
        )
        for kind, route in kinds:
            choice = resolve_choice(kind, stages={'detect', 'pose'}, allowed=faces_switch(True))
            plan = ingest_plan(choice)
            assert plan.route == route
            assert resolve(route, PlanRequest(plan.branches), faces_enabled=True) == plan

    def test_a_stored_document_without_the_two_keys_is_malformed_not_repaired(self) -> None:
        old = {
            'preset': 'full',
            'stages': {
                s: True for s in STAGES if s not in ('pose', 'open_vocab', 'faces', 'previews')
            }
            | {'previews': False},
        }
        with pytest.raises(ChoiceError) as err:
            stored_choice('library', old, allowed=faces_switch(True), on=faces_switch(False))
        assert err.value.reason == 'stored_malformed'

    def test_the_stored_form_carries_both_keys(self) -> None:
        choice = resolve_choice(
            'library', stages={'pose', 'open_vocab'}, allowed=faces_switch(True)
        )
        stages = stored_form(choice)['stages']
        assert (stages['pose'], stages['open_vocab']) == (True, True)
        full = stored_form(resolve_choice('library', preset='full', allowed=faces_switch(True)))[
            'stages'
        ]
        assert (full['pose'], full['open_vocab']) == (False, False)

    def test_a_run_cannot_turn_on_a_stage_the_project_has_off(self) -> None:
        full = resolve_choice('library', preset='full', allowed=faces_switch(True))
        for stage in ('pose', 'open_vocab'):
            with pytest.raises(ChoiceError) as err:
                narrow(full, {stage: True})
            assert (err.value.reason, err.value.stage) == ('stage_not_in_choice', stage)

    def test_the_two_features_work_only_with_their_stage(self) -> None:
        assert FEATURE_NEEDS['poses'] == ('pose',)
        assert FEATURE_NEEDS['prompt_objects'] == ('open_vocab',)
        states = {
            e.feature: e.available
            for e in _effects(resolve_choice('library', preset='full', allowed=faces_switch(True)))
        }
        assert not states['poses']
        assert not states['prompt_objects']
        on = resolve_choice('library', stages={'pose', 'open_vocab'}, allowed=faces_switch(True))
        states = {e.feature: e.available for e in _effects(on)}
        assert states['poses']
        assert states['prompt_objects']

    def test_the_words_name_both(self) -> None:
        assert words.STAGE_LABELS['pose'] == 'Poses'
        assert words.refusal('missing_dependency', 'pose') == 'Poses must be on first.'


class TestRefusals:
    def test_the_dependency_table_is_the_plans(self) -> None:
        assert dict(STAGE_REQUIRES) == {
            'region': ('detect',),
            'face_traits': ('detect',),
            'plates': ('detect',),
            'clustering': ('embed_crops',),
            'near_duplicates': ('embed_frame',),
        }
        assert dict(STAGE_REQUIRES_ANY) == {
            'embed_crops': ('detect', 'pose'),
            'classify': ('detect', 'pose'),
        }

    @pytest.mark.parametrize(
        ('stage', 'missing'),
        [
            ('region', 'detect'),
            ('plates', 'detect'),
            ('embed_crops', 'detect'),
            ('clustering', 'embed_crops'),
            ('near_duplicates', 'embed_frame'),
        ],
    )
    def test_every_dependency_edge_is_refused_and_names_the_missing_stage(
        self, stage: ProcessingStage, missing: str
    ) -> None:
        err = _refused('library', stages={stage}, allowed=ALL)
        assert (err.reason, err.stage) == ('missing_dependency', missing)

    def test_embed_crops_needs_detect_or_pose(self) -> None:
        assert _reason('library', {'embed_crops'}) == ('missing_dependency', 'detect')
        assert resolve_choice(
            'library', stages={'pose', 'embed_crops'}, allowed=faces_switch(True)
        ).stages == {
            'pose',
            'embed_crops',
        }
        assert resolve_choice(
            'library', stages={'detect', 'embed_crops'}, allowed=faces_switch(True)
        )
        assert resolve_choice(
            'library', stages={'pose', 'embed_crops', 'clustering'}, allowed=faces_switch(True)
        )

    def test_a_stored_pose_only_crop_choice_reads_and_one_with_neither_is_refused(self) -> None:
        keys = dict.fromkeys(_STORED_KEYS, False)
        ok = stored_choice(
            'library',
            {'preset': 'custom', 'stages': {**keys, 'pose': True, 'embed_crops': True}},
            allowed=faces_switch(True),
            on=faces_switch(False),
        )
        assert ok.stages == {'pose', 'embed_crops'}
        with pytest.raises(ChoiceError) as err:
            stored_choice(
                'library',
                {'preset': 'custom', 'stages': {**keys, 'embed_crops': True}},
                allowed=faces_switch(True),
                on=faces_switch(False),
            )
        assert (err.value.reason, err.value.stage) == ('missing_dependency', 'detect')

    def test_nothing_is_added_to_make_a_set_valid(self) -> None:
        assert _reason('library', {'embed_crops'}) == ('missing_dependency', 'detect')
        assert _reason('library', {'clustering', 'detect'}) == ('missing_dependency', 'embed_crops')
        assert _reason('library', {'near_duplicates'}) == ('missing_dependency', 'embed_frame')
        assert _reason('library', {'region'}) == ('missing_dependency', 'detect')

    @pytest.mark.parametrize('stage', ['faces', 'ocr', 'signals', 'previews'])
    def test_a_workspace_refuses_the_stages_it_has_no_store_for(self, stage: str) -> None:
        assert _reason('workspace', {stage}) == ('stage_not_supported', stage)

    def test_an_unknown_stage_is_not_supported(self) -> None:
        assert _reason('library', {'teleport'}) == ('stage_not_supported', 'teleport')

    def test_faces_with_the_deployment_switch_off(self) -> None:
        assert _reason('library', {'faces'}, allowed=faces_switch(False)) == (
            'faces_disabled',
            'faces',
        )

    @pytest.mark.parametrize('name', ['full', 'photo_library'])
    def test_a_preset_means_its_stages_this_server_can_run(self, name: PresetName) -> None:
        # faces off for the server: the preset leaves faces out and keeps its name
        choice = resolve_choice('library', preset=name, allowed=faces_switch(False))
        assert choice.stages == _set(name, 'library') - {'faces', 'expressions'}
        assert choice.preset == name

    def test_a_stage_set_naming_faces_is_still_refused_not_trimmed(self) -> None:
        stages = set(_set('full', 'library'))
        err = _refused('library', stages=stages, allowed=faces_switch(False))
        assert (err.reason, err.stage) == ('faces_disabled', 'faces')

    def test_a_default_library_reads_as_full_on_a_server_with_faces_off(self) -> None:
        choice = stored_choice('library', None, allowed=faces_switch(False), on=faces_switch(True))
        assert (choice.preset, choice.stages) == (
            'full',
            _set('full', 'library') - {'faces', 'expressions'},
        )

    def test_a_preset_without_faces_does_not_care_about_the_switch(self) -> None:
        choice = resolve_choice('library', preset='detect_and_label', allowed=faces_switch(False))
        assert choice.stages == {'detect', 'region'}

    def test_the_kind_is_checked_before_the_switch_and_the_switch_before_the_needs(self) -> None:
        # a workspace asking for faces: the kind refuses first
        assert (
            _reason('workspace', {'faces'}, allowed=faces_switch(False))[0] == 'stage_not_supported'
        )
        # faces off and a missing need: the switch is the earlier rule
        assert _reason('library', {'faces', 'embed_crops'}, allowed=faces_switch(False))[0] == (
            'faces_disabled'
        )

    def test_exactly_one_of_preset_and_stages(self) -> None:
        with pytest.raises(ValueError, match='exactly one'):
            resolve_choice('library', allowed=faces_switch(True))
        with pytest.raises(ValueError, match='exactly one'):
            resolve_choice('library', preset='full', stages=set(), allowed=faces_switch(True))

    def test_an_empty_set_is_a_valid_bare_store(self) -> None:
        choice = resolve_choice('library', stages=set(), allowed=faces_switch(True))
        assert (choice.preset, choice.stages) == ('custom', frozenset())

    @pytest.mark.parametrize('kind', KINDS)
    def test_over_every_subset_a_choice_is_refused_or_closed_under_its_needs(
        self, kind: ChoiceKind
    ) -> None:
        accepted = 0
        for size in range(len(STAGES) + 1):
            for subset in combinations(STAGES, size):
                try:
                    choice = resolve_choice(kind, stages=subset, allowed=faces_switch(True))
                except ChoiceError:
                    continue
                accepted += 1
                assert choice.stages == set(subset) <= KIND_ALLOWED[kind]
                for stage in choice.stages:
                    assert set(STAGE_REQUIRES.get(stage, ())) <= choice.stages
                    group = STAGE_REQUIRES_ANY.get(stage, ())
                    assert not group or choice.stages & set(group)
        assert accepted > 0


class TestStoredChoice:
    def _stored(self, kind: ChoiceKind, **stages: bool) -> dict:
        keys = _STORED_KEYS
        return {'preset': 'custom', 'stages': {s: stages.get(s, False) for s in keys}}

    def test_no_stored_choice_reads_as_full(self) -> None:
        library = stored_choice('library', None, allowed=faces_switch(True), on=faces_switch(True))
        assert (library.preset, library.stages) == ('full', _set('full', 'library'))
        workspace = stored_choice('workspace', None, allowed=faces_switch(True), on=NONE)
        assert (workspace.preset, workspace.stages) == ('full', _set('full', 'workspace'))

    def test_a_library_takes_faces_from_its_setting_not_from_the_document(self) -> None:
        stored = stored_form(resolve_choice('library', preset='full', allowed=faces_switch(True)))
        assert 'faces' not in stored['stages']
        on = stored_choice('library', stored, allowed=faces_switch(True), on=faces_switch(True))
        off = stored_choice('library', stored, allowed=faces_switch(True), on=faces_switch(False))
        assert 'faces' in on.stages
        assert 'faces' not in off.stages
        # switched stages are ignored in the name: the library's face setting never makes it `custom`
        assert (on.preset, off.preset) == ('full', 'full')

    def test_the_default_without_faces_is_full_minus_faces(self) -> None:
        off = stored_choice('library', None, allowed=faces_switch(True), on=faces_switch(False))
        assert off.stages == _set('full', 'library') - {'faces', 'expressions'}

    @pytest.mark.parametrize(('kind', 'name'), SUPPORTED)
    def test_a_written_choice_reads_back_the_same(self, kind: ChoiceKind, name: PresetName) -> None:
        written = resolve_choice(kind, preset=name, allowed=faces_switch(True))
        faces = None if kind == 'workspace' else 'faces' in written.stages
        assert (
            stored_choice(
                kind, stored_form(written), allowed=faces_switch(True), on=faces_switch(faces)
            )
            == written
        )

    def test_a_set_that_breaks_a_dependency_is_refused_never_repaired(self) -> None:
        stored = self._stored('library', embed_crops=True)  # needs detect
        with pytest.raises(ChoiceError) as err:
            stored_choice('library', stored, allowed=faces_switch(True), on=faces_switch(False))
        assert (err.value.reason, err.value.stage) == ('missing_dependency', 'detect')

    def test_a_set_the_kind_does_not_allow_is_refused(self) -> None:
        stored = self._stored('workspace', ocr=True)
        with pytest.raises(ChoiceError) as err:
            stored_choice('workspace', stored, allowed=faces_switch(True), on=NONE)
        assert (err.value.reason, err.value.stage) == ('stage_not_supported', 'ocr')

    def test_a_workspace_has_no_switch_to_turn_on(self) -> None:
        # the plates switch is a library's; a workspace's only switch is faces (see the next test)
        with pytest.raises(ValueError, match='faces switch'):
            stored_choice('workspace', None, allowed=ALL, on=ALL)

    def test_a_workspace_has_only_the_faces_switch_and_never_reads_a_faces_stage(self) -> None:
        choice = stored_choice('workspace', None, allowed=faces_switch(True), on=faces_switch(True))
        assert 'faces' not in choice.stages

    @pytest.mark.parametrize(
        'stored',
        [
            {},
            {'preset': 'full'},
            {'stages': {}},
            {'preset': 'nonsense', 'stages': {}},
            {'preset': 'custom', 'stages': 'detect'},
            {'preset': 'custom', 'stages': {'detect': True}},  # keys missing
            {'preset': 'custom', 'stages': {}, 'extra': 1},
        ],
    )
    def test_a_document_of_the_wrong_shape_is_refused(self, stored: dict) -> None:
        with pytest.raises(ChoiceError) as err:
            stored_choice('library', stored, allowed=faces_switch(True), on=faces_switch(True))
        assert err.value.reason == 'stored_malformed'

    @pytest.mark.parametrize('stored', [['detect'], 'full', 3, True])
    def test_a_document_that_is_not_an_object_is_refused(self, stored: object) -> None:
        with pytest.raises(ChoiceError) as err:
            stored_choice(
                'library', fake_as(dict, stored), allowed=faces_switch(True), on=faces_switch(True)
            )
        assert err.value.reason == 'stored_malformed'

    def test_a_non_bool_value_is_refused(self) -> None:
        stored = self._stored('library')
        stored['stages']['detect'] = 1
        with pytest.raises(ChoiceError) as err:
            stored_choice('library', stored, allowed=faces_switch(True), on=faces_switch(True))
        assert err.value.reason == 'stored_malformed'

    def test_a_stored_faces_key_in_a_library_is_refused(self) -> None:
        stored = self._stored('library')
        stored['stages']['faces'] = True
        with pytest.raises(ChoiceError) as err:
            stored_choice('library', stored, allowed=faces_switch(True), on=faces_switch(True))
        assert err.value.reason == 'stored_malformed'

    def test_an_unknown_stage_key_is_refused_naming_it(self) -> None:
        stored = self._stored('library')
        stored['stages']['teleport'] = True
        with pytest.raises(ChoiceError) as err:
            stored_choice('library', stored, allowed=faces_switch(True), on=faces_switch(True))
        assert (err.value.reason, err.value.stage) == ('stage_not_supported', 'teleport')

    @pytest.mark.parametrize('stored_full', [True, False])
    def test_the_deployment_switch_keeps_faces_out_of_what_runs_and_never_invalidates(
        self, stored_full: bool
    ) -> None:
        # a library whose own setting wants faces, on a server with faces off: faces never runs,
        # and the stored choice stays valid for the day the server turns faces on
        stored = (
            stored_form(resolve_choice('library', preset='full', allowed=faces_switch(True)))
            if stored_full
            else None
        )
        off = stored_choice('library', stored, allowed=faces_switch(False), on=faces_switch(True))
        assert 'faces' not in off.stages
        assert {'faces', 'face_embed'}.isdisjoint(ingest_plan(off).branches)
        people = next(e for e in _effects(off) if e.feature == 'people')
        assert not people.available
        on = stored_choice('library', stored, allowed=faces_switch(True), on=faces_switch(True))
        assert 'faces' in on.stages


class TestEnginePlan:
    @pytest.mark.parametrize('kind', KINDS)
    def test_every_valid_set_gives_a_plan_its_route_accepts(self, kind: ChoiceKind) -> None:
        checked = 0
        for size in range(len(STAGES) + 1):
            for subset in combinations(STAGES, size):
                try:
                    choice = resolve_choice(kind, stages=subset, allowed=faces_switch(True))
                except ChoiceError:
                    continue
                plan = ingest_plan(choice)
                assert set(plan.branches) <= ALLOWED[plan.route]
                if plan.branches:
                    again = resolve(plan.route, PlanRequest(plan.branches), faces_enabled=True)
                    assert again == plan
                checked += 1
        assert checked > 0

    def test_faces_gives_both_face_branches(self) -> None:
        choice = resolve_choice('library', stages={'faces'}, allowed=faces_switch(True))
        assert engine_branches(choice) == ('faces', 'face_embed')

    def test_stages_that_gate_python_steps_are_not_engine_branches(self) -> None:
        choice = resolve_choice(
            'library',
            stages={'detect', 'region', 'embed_crops', 'clustering', 'near_duplicates', 'previews'}
            | {'embed_frame'},
            allowed=faces_switch(True),
        )
        assert engine_branches(choice) == ('detect', 'embed_frame', 'embed_crops')

    def test_the_full_library_runs_every_branch_of_a_library_ingest(self) -> None:
        choice = resolve_choice('library', preset='full', allowed=faces_switch(True))
        # ``pose`` and ``obb`` are engine branches that no preset sets (plan 13 section 4.6)
        assert set(engine_branches(choice)) == ALLOWED['library_ingest'] - {
            'region',
            'pose',
            'obb',
            'classify_crops',
        }
        every = resolve_choice(
            'library', stages=set(STAGES) - {'previews', 'face_traits'}, allowed=ALL
        )
        # ``obb`` has no stage yet: the next commit of this lane adds it
        assert set(engine_branches(every)) == ALLOWED['library_ingest'] - {'region', 'obb'}

    def test_a_choice_with_no_engine_branch_is_a_bare_store_plan(self) -> None:
        for stages in (set(), {'previews'}):
            choice = resolve_choice('library', stages=stages, allowed=faces_switch(True))
            assert engine_branches(choice) == ()
            plan = ingest_plan(choice)
            assert (plan.route, plan.branches) == ('library_ingest', ())

    def test_the_route_follows_the_kind(self) -> None:
        library = resolve_choice('library', preset='detect_and_label', allowed=faces_switch(True))
        workspace = resolve_choice(
            'workspace', preset='detect_and_label', allowed=faces_switch(True)
        )
        assert ingest_plan(library).route == 'library_ingest'
        assert ingest_plan(workspace).route == 'curation_ingest'
        assert ingest_plan(workspace).branches == ('detect',)


class TestEffects:
    def _states(self, choice: ProcessingChoice) -> dict[str, bool]:
        return {e.feature: e.available for e in _effects(choice)}

    def test_everything_works_under_full(self) -> None:
        """Everything but the features whose stages no preset sets."""
        choice = stored_choice('library', None, allowed=ALL, on=ALL)
        states = self._states(choice)
        assert {f for f, ok in states.items() if not ok} == {
            'classification',
            'poses',
            'prompt_objects',
        }
        assert set(states) == set(FEATURE_NEEDS)

    def test_detect_and_label_loses_everything_but_objects_and_plates(self) -> None:
        written = resolve_choice('library', preset='detect_and_label', allowed=ALL)
        choice = stored_choice('library', stored_form(written), allowed=ALL, on=ALL)
        on = {f for f, ok in self._states(choice).items() if ok}
        # faces and plates are switched on beside the preset, so people and plates work too
        assert on == {'objects', 'plates', 'people'}

    def test_photo_library_has_no_objects_and_no_clusters(self) -> None:
        states = self._states(
            resolve_choice('library', preset='photo_library', allowed=faces_switch(True))
        )
        assert all(states[f] for f in ('search_by_meaning', 'people', 'text_search'))
        assert states['near_duplicate_stacks']
        assert not any(states[f] for f in ('objects', 'clusters', 'assist_loop', 'plates'))
        assert not states['colours_culling']

    def test_a_feature_needing_two_stages_needs_both(self) -> None:
        choice = resolve_choice(
            'library', stages={'detect', 'embed_crops'}, allowed=faces_switch(True)
        )
        assert not self._states(choice)['clusters']

    def test_a_workspace_is_offered_only_the_features_it_can_run(self) -> None:
        choice = resolve_choice('workspace', preset='full', allowed=faces_switch(True))
        offered = set(self._states(choice))
        assert not {'people', 'text_search'} & offered
        assert offered == {
            f for f, n in FEATURE_NEEDS.items() if set(n) <= KIND_ALLOWED['workspace']
        }

    def test_each_effect_carries_its_stages(self) -> None:
        choice = resolve_choice('library', preset='full', allowed=faces_switch(True))
        for e in _effects(choice):
            assert e.needs == FEATURE_NEEDS[e.feature]


def test_needed_by_is_the_inverse_of_the_needs_table() -> None:
    assert stage_choice.needed_by(FAMILIES['library'], 'detect') == (
        'classify',
        'region',
        'embed_crops',
        'plates',
    )
    assert stage_choice.needed_by(FAMILIES['library'], 'pose') == ('classify', 'embed_crops')
    assert stage_choice.needed_by(FAMILIES['library'], 'embed_crops') == ('clustering',)
    assert stage_choice.needed_by(FAMILIES['library'], 'embed_frame') == ('near_duplicates',)
    # the blink and smile scores need the faces switch's stage
    assert stage_choice.needed_by(FAMILIES['library'], 'faces') == ('expressions',)
    assert stage_choice.needed_by(FAMILIES['library'], 'expressions') == ()


class TestNarrow:
    """A run may only narrow the project's choice."""

    FULL = resolve_choice('library', preset='full', allowed=faces_switch(True))

    def test_an_empty_override_changes_nothing(self) -> None:
        narrowed = narrow(self.FULL, {})
        assert narrowed.choice == self.FULL
        assert narrowed.dropped == ()

    def test_a_false_drops_the_stage(self) -> None:
        narrowed = narrow(self.FULL, {'ocr': False})
        assert narrowed.choice.stages == self.FULL.stages - {'ocr'}
        assert narrowed.choice.preset == 'custom'
        assert narrowed.dropped == ('ocr',)

    def test_a_false_drops_every_stage_that_needs_it_and_reports_them(self) -> None:
        narrowed = narrow(self.FULL, {'detect': False})
        assert narrowed.dropped == ('detect', 'region', 'embed_crops', 'clustering')
        assert not narrowed.choice.stages & set(narrowed.dropped)

    def test_a_crop_stage_keeps_running_while_either_of_its_boxes_stage_is_on(self) -> None:
        both = resolve_choice(
            'library', stages=set(self.FULL.stages) | {'pose'}, allowed=faces_switch(True)
        )
        no_detect = narrow(both, {'detect': False})
        assert no_detect.dropped == ('detect', 'region')
        assert {'pose', 'embed_crops', 'clustering'} <= no_detect.choice.stages
        no_both = narrow(no_detect.choice, {'pose': False})
        assert no_both.dropped == ('pose', 'embed_crops', 'clustering')

    def test_the_drop_follows_a_chain(self) -> None:
        """clustering needs embed_crops which needs detect: the closure goes the whole way."""
        assert narrow(self.FULL, {'embed_crops': False}).dropped == (
            'embed_crops',
            'clustering',
        )
        assert narrow(self.FULL, {'embed_frame': False}).dropped == (
            'embed_frame',
            'near_duplicates',
        )

    def test_a_true_for_a_stage_the_choice_has_on_is_a_no_op(self) -> None:
        assert narrow(self.FULL, {'faces': True}).choice == self.FULL

    def test_a_true_for_a_stage_the_choice_has_off_is_refused(self) -> None:
        photo_library = resolve_choice(
            'library', preset='photo_library', allowed=faces_switch(True)
        )
        with pytest.raises(ChoiceError) as err:
            narrow(photo_library, {'detect': True})
        assert (err.value.reason, err.value.stage) == ('stage_not_in_choice', 'detect')

    def test_a_false_for_a_stage_already_off_drops_nothing(self) -> None:
        photo_library = resolve_choice(
            'library', preset='photo_library', allowed=faces_switch(True)
        )
        narrowed = narrow(photo_library, {'detect': False})
        assert narrowed.choice == photo_library
        assert narrowed.dropped == ()

    def test_an_unknown_stage_is_refused(self) -> None:
        with pytest.raises(ChoiceError) as err:
            narrow(self.FULL, {'sharpen': False})
        assert (err.value.reason, err.value.stage) == ('stage_not_supported', 'sharpen')

    def test_the_narrowed_choice_still_obeys_the_needs_table(self) -> None:
        for stage in STAGES:
            narrowed = narrow(self.FULL, {stage: False}).choice
            for kept in narrowed.stages:
                assert set(STAGE_REQUIRES.get(kept, ())) <= narrowed.stages
                group = STAGE_REQUIRES_ANY.get(kept, ())
                assert not group or narrowed.stages & set(group)

    def test_the_stored_choice_is_never_changed(self) -> None:
        narrow(self.FULL, {'detect': False})
        assert 'detect' in self.FULL.stages
