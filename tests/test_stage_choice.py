"""The shared choice core (plan 13, card VC1): the rules answer the same for any family of stages, so a toy
family with its own vocabulary shows what the photo and video families do not exercise on their own."""

from __future__ import annotations

import pytest

from src.domain.stage_choice import ChoiceError, StageFamily, Switch, narrow, resolve, stored_stages


STAGES = ('a', 'b', 'c', 'd')
FACES: frozenset[Switch] = frozenset({'faces'})
NO_SWITCH: frozenset[Switch] = frozenset()
TOY = StageFamily[str, str](
    stages=STAGES,
    presets={'all': frozenset({'a', 'b', 'c'}), 'none_of_it': None},
    requires={'b': ('a',), 'c': ('b',)},
    feature_needs={'f': ('c',)},
    switched={'c': 'faces'},
    allowed=frozenset(STAGES),
    built=frozenset({'a', 'b', 'c'}),
    default='all',
    custom='custom',
)


def _refusal(**kw) -> tuple[str, str | None]:
    kw.setdefault('allowed', FACES)
    with pytest.raises(ChoiceError) as err:
        resolve(TOY, **kw)
    return err.value.reason, err.value.stage


def test_a_stage_the_code_does_not_run_is_refused_not_built_not_dropped() -> None:
    assert _refusal(stages=['a', 'd']) == ('stage_not_built', 'd')


def test_an_unknown_stage_and_a_refused_preset_are_named() -> None:
    assert _refusal(stages=['zzz']) == ('stage_not_supported', 'zzz')
    assert _refusal(preset='none_of_it') == ('preset_not_supported', 'none_of_it')
    assert _refusal(preset='custom') == ('preset_not_supported', 'custom')


def test_the_ceiling_stage_is_refused_when_off_and_left_out_of_a_preset() -> None:
    assert _refusal(stages=['a', 'b', 'c'], allowed=NO_SWITCH) == ('faces_disabled', 'c')
    assert resolve(TOY, preset='all', allowed=NO_SWITCH) == ('all', frozenset({'a', 'b'}))


def test_a_missing_need_is_refused_naming_the_need() -> None:
    assert _refusal(stages=['b']) == ('missing_dependency', 'a')


def test_a_stored_document_names_its_preset_from_its_set() -> None:
    stored = {'preset': 'custom', 'stages': {'a': True, 'b': True, 'd': False}}
    # the switched stage is ignored in the name, so the set with and without it is the same preset
    assert stored_stages(TOY, stored, allowed=FACES, on=NO_SWITCH) == ('all', frozenset({'a', 'b'}))
    assert stored_stages(TOY, stored, allowed=FACES, on=FACES) == (
        'all',
        frozenset({'a', 'b', 'c'}),
    )
    assert stored_stages(TOY, stored, allowed=NO_SWITCH, on=FACES) == (
        'all',
        frozenset({'a', 'b'}),
    )


def test_a_stored_document_with_extra_keys_reads_only_when_the_family_names_them() -> None:
    stored = {'preset': 'all', 'stages': {'a': True, 'b': True, 'd': False}, 'note': 'x'}
    with pytest.raises(ChoiceError) as err:
        stored_stages(TOY, stored, allowed=FACES, on=NO_SWITCH)
    assert err.value.reason == 'stored_malformed'
    stored_stages(TOY, stored, allowed=FACES, on=NO_SWITCH, extra_keys=frozenset({'note'}))


def test_narrowing_drops_what_needs_a_dropped_stage_and_never_widens() -> None:
    narrowed = narrow(TOY, frozenset({'a', 'b', 'c'}), {'b': False})
    assert (narrowed.stages, narrowed.dropped) == (frozenset({'a'}), ('b', 'c'))
    with pytest.raises(ChoiceError) as err:
        narrow(TOY, frozenset({'a'}), {'b': True})
    assert (err.value.reason, err.value.stage) == ('stage_not_in_choice', 'b')


ANY = StageFamily[str, str](
    stages=STAGES,
    presets={'all': frozenset({'a', 'b', 'c', 'd'})},
    requires={},
    requires_any={'c': ('a', 'b')},
    feature_needs={},
    switched={},
    allowed=frozenset(STAGES),
    built=frozenset(STAGES),
    default='all',
    custom='custom',
)


def test_an_any_of_need_is_met_by_one_stage_and_refused_naming_the_first_when_all_are_off() -> None:
    assert resolve(ANY, stages=['b', 'c'], allowed=NO_SWITCH)[1] == {'b', 'c'}
    with pytest.raises(ChoiceError) as err:
        resolve(ANY, stages=['c', 'd'], allowed=NO_SWITCH)
    assert (err.value.reason, err.value.stage) == ('missing_dependency', 'a')


def test_a_family_without_any_of_needs_is_the_all_of_family() -> None:
    assert not TOY.requires_any


def test_narrowing_keeps_an_any_of_dependent_until_its_group_is_all_off() -> None:
    on = frozenset({'a', 'b', 'c'})
    one = narrow(ANY, on, {'a': False})
    assert (one.stages, one.dropped) == (frozenset({'b', 'c'}), ('a',))
    both = narrow(ANY, one.stages, {'b': False})
    assert (both.stages, both.dropped) == (frozenset(), ('b', 'c'))
