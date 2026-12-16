"""`face_traits` in the photo family (plan 17 section 3.6, card F7a): a workspace's own opt-in to the faces the filters
read. Stored like any stage, in no preset, kept by a read only while the deployment's faces switch is on, with the
branches `faces` and `expressions` and never `face_embed`."""

from __future__ import annotations

import pytest
from _switch_sets import ALL, NONE

from src.domain.processing_choice import (
    KIND_ALLOWED,
    PRESET_STAGES,
    STAGE_REQUIRES,
    SWITCH_NEEDS,
    engine_branches,
    ingest_plan,
    narrow,
    resolve_choice,
    stored_choice,
    stored_form,
)
from src.domain.processing_plan import PlanError, PlanRequest, resolve
from src.domain.stage_choice import ChoiceError, Switch


FACES: frozenset[Switch] = frozenset({'faces'})
WORKSPACE_STAGES = ('detect', 'face_traits')


def test_face_traits_is_a_workspace_stage_that_needs_detect_and_the_faces_switch() -> None:
    assert 'face_traits' in KIND_ALLOWED['workspace']
    assert 'face_traits' not in KIND_ALLOWED['library']
    assert STAGE_REQUIRES['face_traits'] == ('detect',)
    assert SWITCH_NEEDS['face_traits'] == 'faces'


def test_face_traits_is_in_no_preset_so_it_is_off_until_a_person_stores_it() -> None:
    assert all(
        'face_traits' not in (stages or ())
        for by_kind in PRESET_STAGES.values()
        for stages in by_kind.values()
    )
    full = resolve_choice('workspace', preset='full', allowed=FACES)
    assert 'face_traits' not in full.stages


def test_a_write_naming_face_traits_is_refused_while_the_server_has_faces_off() -> None:
    with pytest.raises(ChoiceError) as err:
        resolve_choice('workspace', stages=WORKSPACE_STAGES, allowed=NONE)
    assert (err.value.reason, err.value.stage) == ('faces_disabled', 'face_traits')


def test_a_write_naming_face_traits_needs_detect() -> None:
    with pytest.raises(ChoiceError) as err:
        resolve_choice('workspace', stages={'face_traits'}, allowed=FACES)
    assert (err.value.reason, err.value.stage) == ('missing_dependency', 'detect')


def test_a_library_refuses_face_traits_as_a_stage() -> None:
    with pytest.raises(ChoiceError) as err:
        resolve_choice('library', stages=WORKSPACE_STAGES, allowed=ALL)
    assert (err.value.reason, err.value.stage) == ('stage_not_supported', 'face_traits')


def test_a_workspace_plan_with_face_traits_has_faces_and_expressions_and_never_face_embed() -> None:
    choice = resolve_choice('workspace', stages=WORKSPACE_STAGES, allowed=FACES)
    assert engine_branches(choice) == ('detect', 'faces', 'expressions')
    assert not ingest_plan(choice).runs('face_embed')


def test_a_workspace_plan_without_face_traits_has_no_face_branch() -> None:
    choice = resolve_choice('workspace', preset='full', allowed=FACES)
    assert not {'faces', 'expressions', 'face_embed'} & set(engine_branches(choice))


def test_the_workspace_ingest_route_allows_faces_and_expressions_but_not_face_embed() -> None:
    plan = resolve(
        'curation_ingest', PlanRequest(['detect', 'faces', 'expressions']), faces_enabled=True
    )
    assert plan.branches == ('detect', 'faces', 'expressions')
    with pytest.raises(PlanError) as err:
        resolve(
            'curation_ingest', PlanRequest(['detect', 'faces', 'face_embed']), faces_enabled=True
        )
    assert err.value.reason == 'branch_not_supported'
    with pytest.raises(PlanError) as off:
        resolve('curation_ingest', PlanRequest(['detect', 'faces']), faces_enabled=False)
    assert off.value.reason == 'faces_disabled'


def _stored_with_face_traits() -> dict[str, object]:
    choice = resolve_choice('workspace', stages=WORKSPACE_STAGES, allowed=FACES)
    return stored_form(choice)


def test_a_stored_face_traits_runs_while_the_faces_switch_is_on() -> None:
    choice = stored_choice('workspace', _stored_with_face_traits(), allowed=FACES, on=FACES)
    assert 'face_traits' in choice.stages


def test_a_stored_face_traits_stores_nothing_while_the_server_has_faces_off() -> None:
    stored = _stored_with_face_traits()
    off = stored_choice('workspace', stored, allowed=NONE, on=NONE)
    assert 'face_traits' not in off.stages
    assert not {'faces', 'expressions'} & set(engine_branches(off))
    # the stored value comes back with the switch
    assert 'face_traits' in stored_choice('workspace', stored, allowed=FACES, on=FACES).stages


def test_a_workspace_read_never_adds_a_faces_stage() -> None:
    choice = stored_choice('workspace', _stored_with_face_traits(), allowed=FACES, on=FACES)
    assert 'faces' not in choice.stages
    assert 'plates' not in choice.stages


def test_a_workspace_read_refuses_a_switch_other_than_faces() -> None:
    with pytest.raises(ValueError, match='faces switch'):
        stored_choice('workspace', None, allowed=ALL, on=ALL)


def test_a_run_may_skip_face_traits_and_dropping_detect_drops_it_too() -> None:
    choice = stored_choice('workspace', _stored_with_face_traits(), allowed=FACES, on=FACES)
    assert 'face_traits' in narrow(choice, {}).choice.stages
    assert 'face_traits' not in narrow(choice, {'face_traits': False}).choice.stages
    after_detect = narrow(choice, {'detect': False})
    assert 'face_traits' not in after_detect.choice.stages
    assert 'face_traits' in after_detect.dropped
