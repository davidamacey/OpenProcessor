"""`plates` in the photo family (plan 15 section 4.1): a library-only switched stage that needs `detect`, in no preset,
that is not an engine branch."""

from __future__ import annotations

import pytest
from _switch_sets import ALL, NONE

from src.domain.processing_choice import (
    FAMILIES,
    FEATURE_NEEDS,
    KIND_ALLOWED,
    PRESET_STAGES,
    STAGE_REQUIRES,
    engine_branches,
    resolve_choice,
    stored_choice,
    stored_form,
    stored_runs,
)
from src.domain.stage_choice import ChoiceError


def _stored(**on: bool) -> dict[str, object]:
    keys = [s for s in FAMILIES['library'].stages if s not in FAMILIES['library'].switched]
    return {'preset': 'custom', 'stages': {s: on.get(s, False) for s in keys}}


def test_plates_is_a_library_stage_that_needs_detect_and_is_in_no_preset() -> None:
    assert 'plates' in KIND_ALLOWED['library']
    assert 'plates' not in KIND_ALLOWED['workspace']
    assert STAGE_REQUIRES['plates'] == ('detect',)
    assert all(
        'plates' not in (stages or ())
        for by_kind in PRESET_STAGES.values()
        for stages in by_kind.values()
    )
    assert FEATURE_NEEDS['plates'] == ('plates',)


def test_a_workspace_refuses_plates_as_a_stage() -> None:
    with pytest.raises(ChoiceError) as err:
        resolve_choice('workspace', stages={'detect', 'plates'}, allowed=ALL)
    assert (err.value.reason, err.value.stage) == ('stage_not_supported', 'plates')


def test_a_write_naming_plates_needs_detect_and_its_switch() -> None:
    with pytest.raises(ChoiceError) as err:
        resolve_choice('library', stages={'plates'}, allowed=ALL)
    assert (err.value.reason, err.value.stage) == ('missing_dependency', 'detect')
    with pytest.raises(ChoiceError) as err:
        resolve_choice('library', stages={'detect', 'plates'}, allowed=frozenset({'faces'}))
    assert (err.value.reason, err.value.stage) == ('plates_disabled', 'plates')


def test_the_stored_form_never_holds_plates_and_a_read_adds_them_with_their_switch() -> None:
    written = resolve_choice('library', stages={'detect', 'plates'}, allowed=ALL)
    assert 'plates' not in stored_form(written)['stages']
    doc = _stored(detect=True)
    assert 'plates' in stored_choice('library', doc, allowed=ALL, on=ALL).stages
    assert (
        'plates' not in stored_choice('library', doc, allowed=ALL, on=frozenset({'faces'})).stages
    )
    assert 'plates' not in stored_choice('library', doc, allowed=NONE, on=ALL).stages
    # no detect: nothing is added, nothing is refused
    assert 'plates' not in stored_choice('library', _stored(ocr=True), allowed=ALL, on=ALL).stages


def test_a_library_with_plates_on_still_reads_as_its_preset() -> None:
    written = resolve_choice('library', preset='detect_and_label', allowed=ALL)
    read = stored_choice('library', stored_form(written), allowed=ALL, on=ALL)
    assert {'faces', 'plates'} <= read.stages
    assert read.preset == 'detect_and_label'


def test_plates_are_not_an_engine_branch_and_not_a_stored_stage() -> None:
    with_plates = stored_choice('library', _stored(detect=True), allowed=ALL, on=ALL)
    without = stored_choice('library', _stored(detect=True), allowed=ALL, on=frozenset({'faces'}))
    assert engine_branches(with_plates) == engine_branches(without)
    with pytest.raises(ValueError, match='switch'):
        stored_runs(None, 'plates')
