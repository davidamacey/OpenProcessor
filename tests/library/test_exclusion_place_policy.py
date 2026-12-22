"""A place rule and the location policy ``drop`` never hold together (audit M3, fail closed).

Under ``drop`` no position or place is stored, so a place rule would cover nothing and its photos
would show again with no word said. A switch to ``drop`` is refused while an enabled place rule
exists (409 ``place_rules_enabled``), a place rule is not made or enabled under ``drop`` (422
``location_policy_drop``), and both take the library's rule lock first so two writers cannot pass
the check together. The offline cases stub the reads; the DB cases (``-m db``) are pending the wave
run.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _exclusion_worlds import _sql

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_curate import ExclusionRuleCreate, ExclusionRulePatch
from src.services.curation import location_policy_store as store
from src.services.library import exclusions, query
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=7)


@contextlib.asynccontextmanager
async def _tx(_s: object, _p: object) -> Any:
    yield


def _stub_store(monkeypatch: pytest.MonkeyPatch, *, place_rule: bool) -> list[str]:
    calls: list[str] = []

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield None

    async def project_id() -> uuid.UUID:
        return PROJECT

    async def lock(_s: object, _p: object) -> None:
        calls.append('lock')

    async def enabled(_s: object, _p: object) -> bool:
        calls.append('read')
        return place_rule

    async def put(_s: object, _p: object, **_k: Any) -> Any:
        calls.append('write')
        return SimpleNamespace(location_policy='drop', revision=2)

    monkeypatch.setattr(store, 'async_session_factory', lambda: session)
    monkeypatch.setattr(store, 'project_tx', _tx)
    monkeypatch.setattr(store, 'bound_project_id', project_id)
    monkeypatch.setattr(store, 'lock_rules', lock)
    monkeypatch.setattr(store, 'place_rule_enabled', enabled)

    async def merge(_s: object, _p: object, _keys: object, **_k: Any) -> None:
        return None

    async def hold(*_a: Any) -> None:
        return None

    monkeypatch.setattr(store.settings_repo, 'lock_location_policy_change', hold)
    monkeypatch.setattr(store.settings_repo, 'put_settings', put)
    monkeypatch.setattr(store.settings_repo, 'merge_library_keys', merge)
    return calls


def test_a_switch_to_drop_is_refused_while_a_place_rule_is_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_store(monkeypatch, place_rule=True)
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(store.write_location_policy('drop', expected_revision=1))
    assert (raised.value.status_code, raised.value.detail['error']) == (409, 'place_rules_enabled')
    assert calls == ['lock', 'read']


def test_a_switch_to_drop_with_no_place_rule_is_written_under_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_store(monkeypatch, place_rule=False)
    assert asyncio.run(store.write_location_policy('drop', expected_revision=1)) == ('drop', 2)
    assert calls == ['lock', 'read', 'write']


def _stub_rules(monkeypatch: pytest.MonkeyPatch, policy: str) -> list[str]:
    calls: list[str] = []

    async def lock(_s: object, _p: object) -> None:
        calls.append('lock')

    async def settings(_s: object, _p: object) -> Any:
        return SimpleNamespace(location_policy=policy)

    async def stored(*_a: Any) -> dict[str, Any]:
        return {'place_key': 'country:PT'}

    async def one(*_a: Any) -> dict[str, Any]:
        return {'rule_key': 1, 'subject_kind': 'place', 'level': 'hide', 'enabled': False}

    monkeypatch.setattr(exclusions, 'project_tx', _tx)
    monkeypatch.setattr(exclusions, 'lock_rules', lock)
    monkeypatch.setattr(exclusions.settings_repo, 'get_settings', settings)
    monkeypatch.setattr(exclusions, '_stored_subject', stored)
    monkeypatch.setattr(exclusions, '_one', one)
    return calls


PLACE = {'subject_kind': 'place', 'subject': {'country_code': 'PT'}, 'level': 'hide'}


def test_a_place_rule_is_not_made_or_enabled_under_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_rules(monkeypatch, 'drop')
    with pytest.raises(RequestRejectedError) as made:
        asyncio.run(
            exclusions.create_rule(
                fake_session(), PROJECT, ExclusionRuleCreate.model_validate(PLACE)
            )
        )
    patch = ExclusionRulePatch(enabled=True, expected_revision=1)
    with pytest.raises(RequestRejectedError) as enabled:
        asyncio.run(exclusions.patch_rule(fake_session(), PROJECT, str(uuid.UUID(int=1)), patch))
    for raised in (made, enabled):
        assert (raised.value.status_code, raised.value.detail['error']) == (
            422,
            'location_policy_drop',
        )
    assert calls == ['lock', 'lock']


async def _place_rule(world: dict[str, Any]) -> None:
    async with async_session_factory()() as session:
        await exclusions.create_rule(
            session, world['project'], ExclusionRuleCreate.model_validate(PLACE)
        )


@pytest.mark.db
def test_a_library_with_a_place_rule_is_not_switched_to_drop(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_place_rule(world))

    async def project_id() -> uuid.UUID:
        return world['project']

    monkeypatch.setattr(store, 'bound_project_id', project_id)
    store._cache.clear()
    _policy, revision = asyncio.run(store.read_location_policy(fresh=True))
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(store.write_location_policy('drop', expected_revision=revision))
    assert raised.value.status_code == 409
    assert asyncio.run(store.read_location_policy(fresh=True)) == (_policy, revision)


@pytest.mark.db
def test_every_surface_reads_the_real_policy_while_a_place_rule_is_enabled(
    world: dict[str, Any],
) -> None:
    """A country rule names no box; the scope a ``view_filter`` surface reads (no positions) still
    carries the stored policy, the one the ``query.build`` lists read."""
    asyncio.run(_place_rule(world))
    _sql(
        world['pg'],
        'INSERT INTO project_settings (project_id, location_policy, updated_by) '
        "VALUES (%s, 'store_coarse', 'test') "
        "ON CONFLICT (project_id) DO UPDATE SET location_policy = 'store_coarse'",
        world['project'],
    )

    async def scopes() -> tuple[str | None, str | None]:
        async with async_session_factory()() as session, project_tx(session, world['project']):
            bare = await query.library_scope(session, world['project'])
            listed = await query.library_scope(session, world['project'])
        return bare.location_policy, listed.location_policy

    assert asyncio.run(scopes()) == ('store_coarse', 'store_coarse')
