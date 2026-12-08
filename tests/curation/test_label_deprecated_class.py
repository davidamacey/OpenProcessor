"""A label write against a deprecated or merged-away class is refused with 400, at the registry's
one validation point (``validate_id``), on every human label route."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _class_registry_fake import use_registry

from src.core.db_session import get_db


if TYPE_CHECKING:
    from _class_registry_fake import InMemoryRegistry

BASE = '/curation/projects/default'


@pytest.fixture
def writes(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The crop ids each recorded write was handed; a refused label must leave this empty."""
    from src.routers.curation import crops_write

    calls: list[list[str]] = []

    async def recorded(crop_ids: list[str], **_kw: object) -> dict[str, object]:
        calls.append(list(crop_ids))
        return {'updated': 1, 'updated_ids': crop_ids, 'op_id': 'op-fixed'}

    monkeypatch.setattr(crops_write, 'write_recorded', recorded)
    return calls


@pytest.fixture
def deprecated_ids(registry: InMemoryRegistry, ids: dict[str, int]) -> dict[str, int]:
    use_registry(registry)
    registry.deprecate(ids['gadget'])
    registry.merge(ids['gizmo'], ids['widget'])
    return {'deprecated': ids['gadget'], 'merged_away': ids['gizmo'], 'active': ids['widget']}


@pytest.mark.parametrize('which', ['deprecated', 'merged_away'])
def test_single_label_is_refused(
    label_client, deprecated_ids, writes: list[list[str]], which: str
) -> None:
    r = label_client.put(f'{BASE}/crops/c1/label', json={'class_id': deprecated_ids[which]})
    assert r.status_code == 400, r.text
    assert 'unknown class_id' in r.text
    assert writes == []


@pytest.mark.parametrize('which', ['deprecated', 'merged_away'])
def test_batch_label_is_refused(
    label_client, deprecated_ids, writes: list[list[str]], which: str
) -> None:
    client = label_client
    client.app.dependency_overrides[get_db] = lambda: None  # refused before any session use
    r = client.put(
        f'{BASE}/crops/batch_label',
        json={'crop_ids': ['c1'], 'class_id': deprecated_ids[which]},
    )
    assert r.status_code == 400, r.text
    assert 'unknown class_id' in r.text
    assert writes == []


def test_an_active_class_is_still_accepted(
    label_client, deprecated_ids, writes: list[list[str]]
) -> None:
    r = label_client.put(f'{BASE}/crops/c1/label', json={'class_id': deprecated_ids['active']})
    assert r.status_code == 200, r.text
    assert writes == [['c1']]
