"""The export context reads the effective ``exports`` action of faces: with the outbound switch off, a stored
``blur`` or ``hide`` (a column the app does not show) does not stop an export from naming the people in it."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos.privacy_policies import PolicyRow
from src.domain.privacy_display import PrivacyValues
from src.services.library import export_tags
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.domain.privacy_display import Action


PROJECT = uuid.UUID(int=3)


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Plant the stored faces action of exports; the other reads of the context are replaced."""

    def plant(action: Action) -> None:
        async def policy(*_a: Any) -> PolicyRow:
            return PolicyRow('raw', None, 1, PrivacyValues(face_exports=action))

        async def values(*_a: Any) -> Any:
            return type('V', (), {'face_regions_export': False})()

        async def template(*_a: Any) -> Any:
            return type('T', (), {'texts': export_tags.ExportTemplate()})()

        monkeypatch.setattr(export_tags.privacy_policies, 'read_policy', policy)
        monkeypatch.setattr(export_tags.settings, 'read_values', values)
        monkeypatch.setattr(export_tags.export_template, 'load', template)
        monkeypatch.setattr(export_tags, 'faces_on', lambda _values: True)

    return plant


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['show', 'blur', 'hide'])
async def test_people_are_named_in_an_export_whatever_the_stored_action_while_the_switch_is_off(
    stored: Any, action: str
) -> None:
    stored(action)
    context = await export_tags.read_context(fake_session(), PROJECT)
    assert context.faces_action == 'show'
    assert context.people_allowed('keep') is True


@pytest.mark.asyncio
@pytest.mark.parametrize(('action', 'named'), [('show', True), ('blur', False), ('hide', False)])
async def test_a_stored_blur_or_hide_keeps_the_names_out_of_an_export_with_the_switch_on(
    stored: Any, outbound_covers_on: None, action: str, named: bool
) -> None:
    stored(action)
    context = await export_tags.read_context(fake_session(), PROJECT)
    assert context.people_allowed('keep') is named
