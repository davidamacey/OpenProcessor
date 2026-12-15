"""The library setting ``machine_captions`` (plan 23 card F18a): on by default, its own switch, patched like every other
library setting, served on ``GET {L}/settings`` (offline)."""

from __future__ import annotations

from src.schemas.curation.library_create import LibrarySettings, LibrarySettingsPatch
from src.services.library import settings


def test_a_library_with_no_stored_key_has_machine_captions_on() -> None:
    assert settings.values_of({}).machine_captions is True


def test_the_served_wire_model_carries_the_same_default() -> None:
    assert LibrarySettings.model_fields['machine_captions'].default is True
    assert settings.values_of({}).machine_captions == (
        LibrarySettings.model_fields['machine_captions'].default
    )


def test_a_stored_false_turns_it_off() -> None:
    assert settings.values_of({'machine_captions': False}).machine_captions is False


def test_the_patch_stores_the_switch_and_leaves_every_other_key() -> None:
    patch = LibrarySettingsPatch(machine_captions=False, expected_revision=2)
    assert settings.patched({'questions': 'local'}, patch) == {
        'questions': 'local',
        'machine_captions': False,
    }


def test_the_switch_is_a_boolean_only_on_the_patch() -> None:
    assert 'machine_captions' in LibrarySettingsPatch.model_fields
    assert LibrarySettingsPatch.model_fields['machine_captions'].default is None
