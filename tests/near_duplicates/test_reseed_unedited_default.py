"""A re-embed to another encoder reseeds a near-duplicate ``default`` nobody edited.

The config-store repository is replaced by an in-memory stand-in with the same conflict rules, so
the decision (what counts as unedited, what is left alone) runs without a database; the stored
path is covered by ``test_profile_seed``.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.repos.config_base import ActiveConflictError, ActiveRef, RevisionConflictError
from src.services.near_duplicates import profiles
from src.services.near_duplicates.profiles import (
    AXIS,
    DEFAULT_NAME,
    KIND,
    SEED_ACTOR,
    default_profile_body,
    reseed_unedited_default,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.uuid4()
PE = 'pe_core_l14_336'
MOBILECLIP = 'mobileclip2_s2'


@dataclass
class _Doc:
    id: uuid.UUID
    current_revision: int
    updated_by: str
    body: dict[str, Any]
    revision: int = 0


@dataclass
class _Store:
    doc: _Doc | None
    active_revision: int | None
    saves: list[tuple[int, dict[str, Any], str]] = field(default_factory=list)
    conflict: type[Exception] | None = None

    def ref(self) -> ActiveRef | None:
        if self.doc is None or self.active_revision is None:
            return None
        return ActiveRef(
            axis=AXIS,
            state='active',
            config_id=self.doc.id,
            kind=KIND,
            name=DEFAULT_NAME,
            revision=self.active_revision,
        )


def _store(
    *, revision: int = 1, updated_by: str = 'system', active: int | None = 1, model: str = PE
) -> _Store:
    body = default_profile_body(model).model_dump(mode='json')
    doc = _Doc(uuid.uuid4(), revision, updated_by, body)
    return _Store(doc, active)


@pytest.fixture
def use(monkeypatch: pytest.MonkeyPatch):
    def install(store: _Store) -> _Store:
        async def get_config(_s: Any, **_k: Any) -> Any:
            return store.doc

        async def get_activation(*_a: Any) -> Any:
            return store.ref()

        async def save_config(_s: Any, **k: Any) -> Any:
            if store.conflict is RevisionConflictError:
                raise RevisionConflictError(store.doc.current_revision)  # type: ignore[union-attr]
            assert store.doc is not None
            assert k['expected_revision'] == store.doc.current_revision
            store.doc.current_revision += 1
            store.doc.body = k['body']
            store.doc.updated_by = k['by']
            store.saves.append((store.doc.current_revision, k['body'], k['by']))
            return _Doc(
                store.doc.id,
                store.doc.current_revision,
                k['by'],
                k['body'],
                revision=store.doc.current_revision,
            )

        async def activate(_s: Any, **k: Any) -> Any:
            if store.conflict is ActiveConflictError:
                raise ActiveConflictError(None)
            assert k['expected_active'] == {'name': DEFAULT_NAME, 'revision': store.active_revision}
            store.active_revision = k['revision']

        monkeypatch.setattr(profiles.repo, 'get_config', get_config)
        monkeypatch.setattr(profiles.repo, 'get_activation', get_activation)
        monkeypatch.setattr(profiles.repo, 'save_config', save_config)
        monkeypatch.setattr(profiles.repo, 'activate', activate)
        return store

    return install


class _Session:
    """What the reseed asks of the caller's session: a savepoint that rolls back on an error."""

    @asynccontextmanager
    async def begin_nested(self) -> AsyncIterator[None]:
        yield


async def _reseed(model: str) -> bool:
    return await reseed_unedited_default(cast('Any', _Session()), PROJECT, model)


@pytest.mark.asyncio
async def test_an_unedited_pe_default_gets_the_mobileclip_cut(use: Any) -> None:
    store = use(_store(model=PE))
    assert await _reseed(MOBILECLIP) is True
    assert store.doc is not None
    assert store.doc.body == default_profile_body(MOBILECLIP).model_dump(mode='json')
    assert (store.doc.current_revision, store.active_revision) == (2, 2)
    assert store.saves[0][2] == SEED_ACTOR


@pytest.mark.asyncio
async def test_a_reseeded_default_follows_the_next_encoder_too(use: Any) -> None:
    store = use(_store(model=PE))
    assert await _reseed(MOBILECLIP) is True
    assert await _reseed(PE) is True
    assert store.doc is not None
    assert store.doc.body == default_profile_body(PE).model_dump(mode='json')
    assert (store.doc.current_revision, store.active_revision) == (3, 3)


@pytest.mark.asyncio
async def test_an_edited_default_is_left_alone(use: Any) -> None:
    store = use(_store(revision=2, updated_by='system', active=2))
    assert await _reseed(MOBILECLIP) is False
    assert store.saves == []


@pytest.mark.asyncio
async def test_a_default_already_on_the_wanted_cut_saves_nothing(use: Any) -> None:
    store = use(_store(model=MOBILECLIP))
    assert await _reseed(MOBILECLIP) is False
    assert store.saves == []


@pytest.mark.asyncio
async def test_a_deactivated_or_moved_activation_is_left_alone(use: Any) -> None:
    store = use(_store(active=None))
    assert await _reseed(MOBILECLIP) is False
    other = use(_store(revision=3, updated_by=SEED_ACTOR, active=2))
    assert await _reseed(MOBILECLIP) is False
    assert store.saves == [] == other.saves


@pytest.mark.asyncio
@pytest.mark.parametrize('lost', [RevisionConflictError, ActiveConflictError])
async def test_losing_a_race_changes_nothing(use: Any, lost: type[Exception]) -> None:
    store = _store()
    store.conflict = lost
    use(store)
    assert await _reseed(MOBILECLIP) is False
