"""Stages under a switch (faces, plates): kept out of the stored document, added on a read while the switch is on and
the stage's needs are met, refused past the deployment's ceiling, and ignored when a set is named a preset (plan 15
section 4.1). A toy family holds both switches; the real families prove their presets stay distinct."""

from __future__ import annotations

import pytest

from src.domain.processing_choice import FAMILIES, KINDS, ChoiceKind
from src.domain.stage_choice import (
    SWITCHES,
    ChoiceError,
    StageFamily,
    Switch,
    preset_named,
    preset_stages,
    resolve,
    stored_form,
    stored_stages,
)
from src.domain.video_choice import VIDEO


STAGES = ('detect', 'ocr', 'faces', 'plates')
NONE: frozenset[Switch] = frozenset()
FACES: frozenset[Switch] = frozenset({'faces'})
PLATES: frozenset[Switch] = frozenset({'plates'})

TOY = StageFamily[str, str](
    stages=STAGES,
    presets={
        'find': frozenset({'detect', 'faces'}),
        'read': frozenset({'ocr'}),
        'everything': frozenset({'detect', 'ocr', 'faces'}),
    },
    requires={'plates': ('detect',)},
    feature_needs={},
    switched={'faces': 'faces', 'plates': 'plates'},
    allowed=frozenset(STAGES),
    built=frozenset(STAGES),
    default='everything',
    custom='custom',
)


def _doc(**stages: bool) -> dict[str, object]:
    return {'preset': 'custom', 'stages': {'detect': False, 'ocr': False, **stages}}


def test_a_stored_document_never_holds_a_switched_stage() -> None:
    stored = stored_form(TOY, 'everything', frozenset({'detect', 'ocr', 'faces', 'plates'}))
    assert stored['stages'] == {'detect': True, 'ocr': True}


def test_a_document_that_names_a_switched_stage_is_malformed() -> None:
    doc = _doc(detect=True, plates=True)
    with pytest.raises(ChoiceError) as err:
        stored_stages(TOY, doc, allowed=SWITCHES, on=SWITCHES)
    assert err.value.reason == 'stored_malformed'


def test_a_switched_stage_is_added_on_a_read_only_with_its_switch_and_its_needs() -> None:
    detecting = _doc(detect=True)
    assert stored_stages(TOY, detecting, allowed=SWITCHES, on=SWITCHES)[1] == {
        'detect',
        'faces',
        'plates',
    }
    # the switch is off for the library
    assert stored_stages(TOY, detecting, allowed=SWITCHES, on=FACES)[1] == {'detect', 'faces'}
    # the deployment does not allow it, whatever the library says
    assert stored_stages(TOY, detecting, allowed=FACES, on=SWITCHES)[1] == {'detect', 'faces'}
    # no detect, so plates is not added and nothing is refused for it
    assert stored_stages(TOY, _doc(ocr=True), allowed=SWITCHES, on=SWITCHES)[1] == {'ocr', 'faces'}


def test_a_set_naming_a_switched_stage_past_its_ceiling_is_refused_by_reason() -> None:
    with pytest.raises(ChoiceError) as err:
        resolve(TOY, stages=['detect', 'plates'], allowed=FACES)
    assert (err.value.reason, err.value.stage) == ('plates_disabled', 'plates')
    with pytest.raises(ChoiceError) as err:
        resolve(TOY, stages=['faces'], allowed=PLATES)
    assert (err.value.reason, err.value.stage) == ('faces_disabled', 'faces')
    assert resolve(TOY, stages=['detect', 'plates'], allowed=PLATES)[1] == {'detect', 'plates'}


def test_a_switched_stage_that_needs_a_stage_that_is_off_is_refused_when_written() -> None:
    with pytest.raises(ChoiceError) as err:
        resolve(TOY, stages=['plates'], allowed=SWITCHES)
    assert (err.value.reason, err.value.stage) == ('missing_dependency', 'detect')


def test_a_preset_means_its_stages_less_the_switched_ones_not_allowed() -> None:
    assert preset_stages(TOY, 'everything', allowed=SWITCHES) == frozenset(
        {'detect', 'ocr', 'faces'}
    )
    assert preset_stages(TOY, 'everything', allowed=NONE) == frozenset({'detect', 'ocr'})
    assert preset_stages(TOY, 'custom', allowed=SWITCHES) is None


def test_naming_a_preset_ignores_switched_stages() -> None:
    assert preset_named(TOY, frozenset({'detect', 'faces', 'plates'})) == 'find'
    assert preset_named(TOY, frozenset({'detect'})) == 'find'
    assert preset_named(TOY, frozenset({'ocr', 'plates'})) == 'read'
    assert preset_named(TOY, frozenset({'detect', 'ocr', 'plates'})) == 'everything'
    assert preset_named(TOY, frozenset({'ocr', 'detect', 'faces', 'plates'})) == 'everything'
    assert preset_named(TOY, frozenset({'faces'})) == 'custom'


@pytest.mark.parametrize('kind', KINDS)
def test_no_two_presets_of_the_photo_family_are_equal_once_switched_stages_are_removed(
    kind: ChoiceKind,
) -> None:
    family = FAMILIES[kind]
    seen: dict[frozenset[str], str] = {}
    for name, chosen in family.presets.items():
        if chosen is None:
            continue
        bare = frozenset(s for s in chosen if s not in family.switched)
        assert bare not in seen, (name, seen[bare])
        seen[bare] = name


def test_no_two_presets_of_the_video_family_are_equal_once_switched_stages_are_removed() -> None:
    seen: dict[frozenset[str], str] = {}
    for name, chosen in VIDEO.presets.items():
        assert chosen is not None
        bare = frozenset(s for s in chosen if s not in VIDEO.switched)
        assert bare not in seen, (name, seen[bare])
        seen[bare] = name
