"""``./openprocessor user setup-link`` and ``reset-link``: the install owner's first link, made on the server.

A fresh install has an owner row that is waiting to set up; the admin route refuses the owner (``owner_protected``),
so the server's terminal is the only way to the first link. The first live install found no command for it and
inserted the ``auth_flows`` row by SQL. These tests run the script's entry over the in-memory world: the link is
made by ``setup_links`` (the product's own service), audited, redeemable at the route, and a new one ends the old.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from scripts.admin import users as script
from src.db.repos import accounts


if TYPE_CHECKING:
    from _world import World
    from fastapi.testclient import TestClient


def _without_engine(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool]]:
    """Stand in for ``run_with_engine`` (the in-memory world has no database); records each binding."""
    bound: list[tuple[str, bool]] = []

    async def run(awaitable: Any, name: str, *, one_shot: bool = False) -> Any:
        bound.append((name, one_shot))
        return await awaitable

    monkeypatch.setattr(script, 'run_with_engine', run)
    return bound


@pytest.fixture
def owner_world(world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    _without_engine(monkeypatch)

    async def owner_user(_s: object) -> object:
        return next((u for u in world.users.values() if u.is_owner), None)

    monkeypatch.setattr(accounts, 'owner_user', owner_user)
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.example.test')
    return world


def _token(out: str) -> str:
    line = next(ln for ln in out.splitlines() if '/setup/' in ln)
    return line.rsplit('/', 1)[1]


def test_setup_link_makes_the_owners_first_link_and_audits_it(
    owner_world: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, 'bind_script_actor', lambda _reason: None)
    owner = owner_world.add_user(is_owner=True, state='pending', role='admin', password_hash=None)
    assert script.main(['setup-link']) == 0
    out = capsys.readouterr().out
    assert 'https://photos.example.test/setup/' in out
    assert owner_world.kinds() == ['setup_link_issued']
    assert owner_world.audit[-1]['subject_user_key'] == owner.user_key
    assert len(owner_world.flows) == 1


def test_without_a_web_app_or_public_address_no_link_is_made_and_the_reason_is_plain(
    owner_world: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_PUBLIC_URL')
    owner_world.add_user(is_owner=True, state='pending', role='admin', password_hash=None)
    assert script.main(['setup-link', '--no-web-app']) == 1
    captured = capsys.readouterr()
    assert 'no web app' in captured.err
    assert '5184' not in captured.out + captured.err
    assert owner_world.flows == []


def test_the_api_redeem_lines_follow_the_configured_api_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.config.curation_accessors as accessors

    monkeypatch.setenv('OP_API_PREFIX', '/v9/')
    accessors.base_curation_config.cache_clear()
    try:
        lines = script._api_redeem_steps('http://127.0.0.1:5803', 'TOKEN')
    finally:
        accessors.base_curation_config.cache_clear()
    assert "  curl -sS 'http://127.0.0.1:5803/v9/auth/setup/TOKEN'" in lines


def test_without_a_web_app_or_public_address_the_link_is_redeemed_at_the_installs_own_api(
    owner_world: World,
    client: TestClient,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('OP_PUBLIC_URL')
    owner = owner_world.add_user(is_owner=True, state='pending', role='admin', password_hash=None)
    assert script.main(['setup-link', '--no-web-app', '--api-url', 'http://127.0.0.1:5803']) == 0
    out = capsys.readouterr().out
    token = next(ln for ln in out.splitlines() if ln.startswith('  ') and '/' not in ln).strip()
    assert "curl -sS 'http://127.0.0.1:5803/curation/auth/setup/" + token + "'" in out
    assert f"'http://127.0.0.1:5803/curation/auth/setup/{token}/password'" in out
    assert 'OP_PUBLIC_URL' in out
    assert 'cropwright' in out
    assert '5184' not in out
    assert owner_world.kinds() == ['setup_link_issued']
    assert owner_world.audit[-1]['subject_user_key'] == owner.user_key
    assert client.get(f'/curation/auth/setup/{token}').status_code == 200


def test_a_public_address_names_the_page_even_without_a_web_app(
    owner_world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    owner_world.add_user(is_owner=True, state='pending', role='admin', password_hash=None)
    assert script.main(['setup-link', '--no-web-app']) == 0
    assert 'https://photos.example.test/setup/' in capsys.readouterr().out


def test_the_link_opens_the_setup_page(
    owner_world: World, client: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    owner_world.add_user(is_owner=True, state='pending', role='admin', password_hash=None)
    assert script.main(['setup-link']) == 0
    token = _token(capsys.readouterr().out)
    assert client.get(f'/curation/auth/setup/{token}').status_code == 200


def test_a_second_link_ends_the_first(owner_world: World) -> None:
    owner_world.add_user(is_owner=True, state='pending', role='admin', password_hash=None)
    assert script.main(['setup-link']) == 0
    assert script.main(['setup-link']) == 0
    assert [f['used_at'] is None for f in owner_world.flows] == [False, True]


def test_setup_link_for_an_owner_who_has_set_up_says_so_and_makes_no_link(
    owner_world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    owner_world.add_user(is_owner=True, state='active', role='admin', email='o@example.test')
    assert script.main(['setup-link']) == 1
    err = capsys.readouterr().err
    assert 'already set up' in err
    assert './openprocessor user reset-link EMAIL' in err
    assert owner_world.flows == []
    assert owner_world.kinds() == []


def test_reset_link_still_serves_an_owner_who_has_set_up(owner_world: World) -> None:
    owner_world.add_user(is_owner=True, state='active', role='admin', email='o@example.test')
    assert script.main(['reset-link', 'o@example.test']) == 0
    assert len(owner_world.flows) == 1


def test_reset_link_serves_any_active_person_and_refuses_the_disabled(
    owner_world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    ben = owner_world.add_user(email='ben@example.test')
    assert script.main(['reset-link', 'BEN@example.test']) == 0
    assert owner_world.audit[-1]['subject_user_key'] == ben.user_key
    capsys.readouterr()
    owner_world.users[ben.user_key] = replace(ben, state='disabled')
    assert script.main(['reset-link', 'ben@example.test']) == 1
    assert 'user_not_active' in capsys.readouterr().err


def test_an_unknown_person_or_a_missing_owner_is_named_and_exits_1(
    owner_world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main(['reset-link', 'nobody@example.test']) == 1
    assert 'nobody@example.test' in capsys.readouterr().err
    assert script.main(['setup-link']) == 1
    assert 'install owner' in capsys.readouterr().err
    assert owner_world.flows == []


def test_an_api_published_beyond_this_computer_says_the_calls_need_https(
    owner_world: World, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_PUBLIC_URL')
    owner_world.add_user(is_owner=True, state='pending', role='admin', password_hash=None)
    assert script.main(['setup-link', '--no-web-app', '--api-url', 'http://192.168.1.20:4603']) == 0
    assert 'only over https' in capsys.readouterr().out


def test_the_one_shot_binds_its_own_database_engine_not_the_apis(
    owner_world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the API container sets ``WEB_CONCURRENCY``; the home layout runs this in the combined ``api`` container."""
    bound = _without_engine(monkeypatch)
    monkeypatch.setattr(script, 'bind_script_actor', lambda _reason: None)
    owner_world.add_user(is_owner=True, state='pending', role='admin', password_hash=None)
    assert script.main(['setup-link']) == 0
    assert bound == [('op-admin-users', True)]
