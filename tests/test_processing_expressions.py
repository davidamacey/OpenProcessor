"""The ``expressions`` stage of the photo choice (plan 17 section 3.5): stored like any stage, but it runs only while the
faces switch is on, so a stored document is never refused for it and its stored value comes back with faces. Pure rules,
no I/O."""

from __future__ import annotations

from typing import Any

import pytest
from _switch_sets import ALL, NONE, faces_switch

from src.domain import processing_words as words, stage_choice
from src.domain.processing_choice import (
    FAMILIES,
    FEATURE_NEEDS,
    KIND_ALLOWED,
    PRESET_STAGES,
    STAGES,
    ProcessingChoice,
    ProcessingStage,
    engine_branches,
    narrow,
    resolve_choice,
    stored_choice,
    stored_form,
)
from src.domain.stage_choice import ChoiceError


def _effects(choice: ProcessingChoice):
    return stage_choice.effects(FAMILIES[choice.kind], choice.stages)


def _full_document() -> dict[str, Any]:
    return stored_form(resolve_choice('library', preset='full', allowed=ALL))


def test_expressions_is_a_library_stage_of_the_full_preset_and_not_of_the_photo_library() -> None:
    assert 'expressions' in STAGES
    assert 'expressions' in KIND_ALLOWED['library']
    assert 'expressions' not in KIND_ALLOWED['workspace']
    assert 'expressions' in (PRESET_STAGES['full']['library'] or set())
    assert 'expressions' not in (PRESET_STAGES['photo_library']['library'] or set())
    assert 'expressions' not in (PRESET_STAGES['full']['workspace'] or set())


def test_it_is_a_stored_key_but_faces_is_not() -> None:
    document = _full_document()
    assert document['stages']['expressions'] is True
    assert 'faces' not in document['stages']


def test_the_stage_is_the_expressions_engine_branch_beside_the_faces() -> None:
    choice = resolve_choice('library', preset='full', allowed=ALL)
    assert {'faces', 'face_embed', 'expressions'} <= set(engine_branches(choice))


def test_a_stored_true_with_faces_off_reads_without_refusal_and_runs_nothing() -> None:
    off = stored_choice('library', _full_document(), allowed=ALL, on=NONE)
    assert 'expressions' not in off.stages
    assert 'faces' not in off.stages
    assert 'expressions' not in engine_branches(off)
    assert 'face_embed' not in engine_branches(off)


def test_faces_back_on_restores_the_stored_stage() -> None:
    document = _full_document()
    off = stored_choice('library', document, allowed=ALL, on=NONE)
    back = stored_choice('library', document, allowed=ALL, on=faces_switch(True))
    assert 'expressions' in back.stages
    assert {'faces', 'expressions'} <= back.stages
    assert back.stages - {'faces', 'expressions'} == off.stages


def test_a_stored_false_stays_off_with_faces_on() -> None:
    document = _full_document()
    document['stages']['expressions'] = False
    choice = stored_choice('library', document, allowed=ALL, on=faces_switch(True))
    assert 'faces' in choice.stages
    assert 'expressions' not in choice.stages
    assert choice.preset == 'custom'


def test_a_ceiling_off_also_keeps_it_out_of_a_read() -> None:
    choice = stored_choice('library', _full_document(), allowed=NONE, on=NONE)
    assert 'expressions' not in choice.stages


def test_a_project_with_no_stored_choice_reads_as_full_with_it_while_faces_is_on() -> None:
    with_faces = stored_choice('library', None, allowed=ALL, on=faces_switch(True))
    assert {'faces', 'expressions'} <= with_faces.stages
    without = stored_choice('library', None, allowed=ALL, on=NONE)
    assert 'expressions' not in without.stages


def test_a_write_naming_it_with_faces_above_the_ceiling_is_refused() -> None:
    with pytest.raises(ChoiceError) as err:
        resolve_choice('library', stages={'expressions'}, allowed=NONE)
    assert (err.value.reason, err.value.stage) == ('faces_disabled', 'expressions')


def test_a_write_naming_it_while_the_ceiling_allows_faces_is_taken_as_written() -> None:
    choice = resolve_choice('library', stages={'detect', 'expressions'}, allowed=faces_switch(True))
    assert choice.stages == {'detect', 'expressions'}


def test_a_preset_means_its_stages_less_the_expressions_when_faces_is_not_allowed() -> None:
    assert 'expressions' not in (
        stage_choice.preset_stages(FAMILIES['library'], 'full', allowed=NONE) or set()
    )
    assert 'expressions' in (
        stage_choice.preset_stages(FAMILIES['library'], 'full', allowed=faces_switch(True)) or set()
    )


def test_a_library_with_faces_off_still_reads_full() -> None:
    off = stored_choice('library', _full_document(), allowed=ALL, on=NONE)
    assert off.preset == 'full'
    assert stage_choice.preset_named(FAMILIES['library'], off.stages) == 'full'
    resolved = resolve_choice('library', preset='full', allowed=NONE)
    assert resolved.preset == 'full'


def test_the_photo_library_preset_is_named_the_same_with_and_without_faces() -> None:
    wanted = PRESET_STAGES['photo_library']['library'] or frozenset()
    assert stage_choice.preset_named(FAMILIES['library'], wanted) == 'photo_library'
    assert stage_choice.preset_named(FAMILIES['library'], wanted - {'faces'}) == 'photo_library'
    extra: frozenset[ProcessingStage] = wanted | frozenset({'expressions'})
    assert stage_choice.preset_named(FAMILIES['library'], extra) == 'custom'


def test_a_run_that_drops_faces_drops_the_expressions_too() -> None:
    choice = resolve_choice('library', preset='full', allowed=ALL)
    narrowed = narrow(choice, {'faces': False})
    assert 'expressions' not in narrowed.choice.stages
    assert 'expressions' in narrowed.dropped
    assert 'expressions' in narrow(choice, {'ocr': False}).choice.stages


def test_a_run_may_drop_it_alone() -> None:
    choice = resolve_choice('library', preset='full', allowed=ALL)
    narrowed = narrow(choice, {'expressions': False})
    assert 'faces' in narrowed.choice.stages
    assert 'expressions' not in narrowed.choice.stages


def test_a_stored_document_without_the_key_is_not_readable() -> None:
    document = _full_document()
    del document['stages']['expressions']
    with pytest.raises(ChoiceError) as err:
        stored_choice('library', document, allowed=ALL, on=faces_switch(True))
    assert err.value.reason == 'stored_malformed'


def test_a_workspace_document_holds_it_off_and_refuses_it_on() -> None:
    document = stored_form(resolve_choice('workspace', preset='full', allowed=ALL))
    assert document['stages']['expressions'] is False
    document['stages']['expressions'] = True
    with pytest.raises(ChoiceError) as err:
        stored_choice('workspace', document, allowed=ALL, on=NONE)
    assert err.value.reason == 'stage_not_supported'


def test_the_family_names_the_switch_it_needs() -> None:
    assert FAMILIES['library'].switch_needs == {'expressions': 'faces', 'face_traits': 'faces'}


def test_its_words_and_its_feature_exist() -> None:
    assert FEATURE_NEEDS['eye_and_smile'] == ('expressions',)
    assert words.STAGE_LABELS['expressions'] == 'Blinks and smiles'
    assert words.FEATURE_LABELS['eye_and_smile']
    assert words.FEATURE_OFF_SENTENCES['eye_and_smile']
    on = {
        e.feature: e.available
        for e in _effects(resolve_choice('library', preset='full', allowed=ALL))
    }
    assert on['eye_and_smile'] is True
    photo = resolve_choice('library', preset='photo_library', allowed=ALL)
    assert {e.feature: e.available for e in _effects(photo)}['eye_and_smile'] is False
