"""Every keyboard group an action names has a served display label, in the served document."""

from __future__ import annotations

from src.routers.curation._keymap_models import KeymapGetResponse
from src.services.curation.keymap import load_registry


def test_every_action_group_has_a_served_label() -> None:
    registry = load_registry()
    used = {a.group for a in registry.actions.values() if a.group}
    assert used == set(registry.groups)
    assert registry.groups['prev'].label == 'Previous item'
    assert all(g.label and g.label != g.id for g in registry.groups.values())


def test_keymap_response_declares_groups() -> None:
    assert 'groups' in KeymapGetResponse.model_fields
