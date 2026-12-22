"""The switches of a library (`src.services.curation.stage_switches`): the deployment's ceilings and the library's own
settings, read once and passed to the pure stage rules. The privacy row read is stubbed (no database)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.services.curation import stage_switches
from src.services.library.settings import LibraryValues
from tests._fake_args import fake_session
from tests._server_settings_fake import serve_models_off


PROJECT = uuid.uuid4()


async def _switches(values: LibraryValues | None) -> stage_switches.Switches:
    # the privacy-row read is stubbed, so no session is used
    return await stage_switches.switches(fake_session(), PROJECT, values)


@pytest.fixture
def mode(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    seen = {'mode': 'raw'}

    async def project_mode(_session: Any, _project: Any) -> str:
        return seen['mode']

    monkeypatch.setattr(stage_switches, 'project_mode', project_mode)
    serve_models_off(monkeypatch)
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    monkeypatch.delenv('OP_PLATE_TEXT_MAX_MODE', raising=False)
    return seen


@pytest.mark.asyncio
async def test_both_switches_are_on_by_default(mode: dict[str, str]) -> None:
    found = await _switches(LibraryValues())
    assert found.allowed == {'faces', 'plates'}
    assert found.on == {'faces', 'plates'}


@pytest.mark.asyncio
async def test_each_switch_is_its_own_setting(mode: dict[str, str]) -> None:
    mode['mode'] = 'off'
    only_faces = await _switches(LibraryValues())
    assert (only_faces.allowed, only_faces.on) == (
        frozenset({'faces', 'plates'}),
        frozenset({'faces'}),
    )
    mode['mode'] = 'raw'
    only_plates = await _switches(LibraryValues(faces_enabled=False))
    assert only_plates.on == {'plates'}


@pytest.mark.asyncio
async def test_a_deployment_ceiling_turns_a_switch_off_whatever_the_library_says(
    mode: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'off')
    found = await _switches(LibraryValues())
    assert (found.allowed, found.on) == (frozenset(), frozenset())


@pytest.mark.asyncio
async def test_a_workspace_has_only_the_faces_switch_and_it_follows_the_deployment(
    mode: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # a workspace has no library settings: the stored stage `face_traits` is its opt-in, so the switch is on while
    # the deployment allows it, and the privacy row (plates) is never read
    found = await _switches(None)
    assert (found.allowed, found.on) == (frozenset({'faces'}), frozenset({'faces'}))
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    assert await _switches(None) == stage_switches.NONE


def test_a_switch_cannot_be_on_past_its_ceiling() -> None:
    with pytest.raises(ValueError, match='allows'):
        stage_switches.Switches(frozenset(), frozenset({'faces'}))
