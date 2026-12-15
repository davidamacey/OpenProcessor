"""A new library registers the spaces of the deployment's library encoder; a workspace stays PE.

``OP_CORE_ENCODER`` is the encoder of the library side (``core`` and every ``kind: "library"``
project). The create transaction runs against stand-in repositories and the rows it would insert
are captured, so the test needs no database.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.settings import TritonModelConfig
from src.db.repos import embedding_spaces as spaces_repo
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.services.embedding_spaces.catalog import load_catalog
from src.services.projects import store
from src.services.projects.records import new_project_for
from tests._fake_args import fake_session


class _Session:
    """Enough of an ``AsyncSession`` for ``run_sync``: the repositories are stand-ins."""

    async def run_sync(self, fn: Any) -> Any:
        return fn(None)


def _version_row(v: spaces_repo.NewModelVersion) -> spaces_repo.ModelVersionRow:
    fields = {k: val for k, val in asdict(v).items() if k != 'created_by'}
    return spaces_repo.ModelVersionRow(id=uuid.uuid4(), engine_parity_min_cos=None, **fields)


@pytest.fixture
def created(monkeypatch: pytest.MonkeyPatch) -> list[spaces_repo.NewSpace]:
    """The space rows the create transaction inserts."""
    rows = [_version_row(v) for v in load_catalog()]
    inserted: list[spaces_repo.NewSpace] = []

    async def create_project(_session: Any, new: Any) -> Any:
        return SimpleNamespace(id=uuid.uuid4(), kind=new.kind)

    async def add_spaces(_session: Any, spaces: Any) -> list[Any]:
        inserted.extend(spaces)
        return []

    async def seed(_session: Any, _project_id: Any, _frame_model_key: str) -> None:
        return None

    async def add_owner(_session: Any, _project_id: Any) -> None:
        return None  # the acting person's member row: a database insert, stood in

    monkeypatch.setattr(store.repo, 'create_project', create_project)
    monkeypatch.setattr(store.spaces_repo, 'add_spaces', add_spaces)
    monkeypatch.setattr(store.spaces_repo, 'list_model_versions', lambda _s: rows)
    monkeypatch.setattr(
        store.spaces_repo,
        'get_model_version',
        lambda _s, key, version: next(
            (r for r in rows if (r.model_key, r.version) == (key, version)), None
        ),
    )
    monkeypatch.setattr(store, 'seed_default_profile', seed)
    monkeypatch.setattr(store.project_members, 'add_owner', add_owner)
    return inserted


def _create(kind: str) -> None:
    new = new_project_for('shots', display_name='Shots', kind=kind)
    asyncio.run(store.create_with_default_spaces(fake_session(_Session()), new))


def _spaces(created: list[spaces_repo.NewSpace]) -> dict[Target, str]:
    return {s.target: s.space_key for s in created}


def test_a_library_under_mobileclip_registers_mobileclip_frame_item_and_box_spaces(
    created: list[spaces_repo.NewSpace], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    _create('library')
    spaces = _spaces(created)
    assert spaces[Target.FRAME] == spaces[Target.ITEM] == spaces[Target.BOX]
    assert spaces[Target.FRAME].startswith('mobileclip2_s2_v')
    assert spaces[Target.FACE] == 'arcface_w600k_r50_v1'


def test_a_workspace_under_mobileclip_stays_pe(
    created: list[spaces_repo.NewSpace], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    _create('workspace')
    spaces = _spaces(created)
    assert spaces[Target.FRAME] == 'pe_core_l14_336_v1'
    assert spaces[Target.ITEM].startswith('pe_core_l14_crop')
    assert Target.FACE not in spaces


def test_a_library_and_a_workspace_under_pe_are_both_pe(
    created: list[spaces_repo.NewSpace], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'pe')
    _create('library')
    library = _spaces(created)
    created.clear()
    _create('workspace')
    workspace = _spaces(created)
    assert library[Target.FRAME] == workspace[Target.FRAME] == 'pe_core_l14_336_v1'
    assert library[Target.ITEM] == workspace[Target.ITEM]
    assert library[Target.BOX] == workspace[Target.BOX]


def test_a_catalogue_without_the_encoders_version_refuses_the_create(
    created: list[spaces_repo.NewSpace], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    monkeypatch.setattr(store.spaces_repo, 'list_model_versions', lambda _s: [])
    with pytest.raises(EmbeddingSpaceError, match='run the catalog sync'):
        _create('library')
    assert created == []
