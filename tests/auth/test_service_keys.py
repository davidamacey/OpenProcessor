"""The keys of the two services that call the API: made by the script, read from a mounted file, sent by the
callers (chapter 13 INTERFACE section 12). The statements are proved on PostgreSQL in
``tests/db/test_api_keys_db.py`` (``-m db``); the mounts in ``tests/compose/test_service_key_mounts.py``."""

from __future__ import annotations

import asyncio
import datetime as dt
import stat
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from scripts.admin import service_keys as script
from src.db.repos import api_keys as repo
from src.domain.account_records import KeyRecord
from src.domain.api_key_secrets import secret_digest
from src.services.accounts import credentials, service_keys
from src.services.accounts.credentials import parse_api_key


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from _world import World

NAMES = ['detection-worker', 'vlm-worker']


@pytest.fixture
def issued(world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    """``service_keys`` over the in-memory world: keys it makes are looked up like any other."""

    class _Session:
        pass

    @asynccontextmanager
    async def tx(_reason: str) -> AsyncIterator[_Session]:
        yield _Session()

    async def insert_key(_s: Any, **values: Any) -> tuple[int, uuid.UUID]:
        key_key, key_id = len(world.keys) + 1, uuid.uuid4()
        world.keys[values['secret_sha256']] = KeyRecord(
            key_key=key_key,
            id=key_id,
            kind=values['kind'],
            service_name=values['service_name'],
            project_id=None,
            scopes=list(values['scopes']),
            last_used_at=None,
            expires_at=None,
            revoked_at=None,
            user_key=None,
            user_id=None,
            role=None,
            is_owner=None,
            state=None,
        )
        return key_key, key_id

    async def revoke_live_service_keys(_s: Any, name: str, now: Any) -> list[uuid.UUID]:
        ended = []
        for digest, found in list(world.keys.items()):
            if found.kind == 'service' and found.service_name == name and found.revoked_at is None:
                world.keys[digest] = replace(found, revoked_at=now)
                ended.append(found.id)
        return ended

    monkeypatch.setattr(service_keys, 'credential_tx', tx)
    monkeypatch.setattr(repo, 'insert_key', insert_key)
    monkeypatch.setattr(repo, 'revoke_live_service_keys', revoke_live_service_keys)
    return world


def _live(world: World, service: str) -> list[KeyRecord]:
    return [
        r
        for r in world.keys.values()
        if r.kind == 'service' and r.service_name == service and r.revoked_at is None
    ]


def _run(out: Path, *, rotate: bool = False, names: list[str] | None = None) -> dict[str, str]:
    return asyncio.run(script.ensure(out, names or NAMES, rotate=rotate))


def test_the_script_makes_a_key_file_per_service_at_mode_0600_with_the_right_scopes(
    issued: World, tmp_path: Path
) -> None:
    out = tmp_path / 'service_keys'
    assert _run(out) == {'detection-worker': 'made', 'vlm-worker': 'made'}
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    for name in NAMES:
        path = out / name
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        raw = path.read_text().strip()
        secret = parse_api_key(raw)
        assert secret is not None
        record = issued.keys[secret_digest(secret)]
        assert (record.kind, record.service_name, record.user_key) == ('service', name, None)
        assert tuple(record.scopes) == service_keys.SERVICE_KEY_SCOPES[name]
    assert sorted(p.name for p in out.iterdir()) == NAMES


def test_the_two_services_hold_only_the_scopes_their_calls_need() -> None:
    assert service_keys.SERVICE_KEY_SCOPES == {
        'detection-worker': ('events.publish',),
        'vlm-worker': ('curation.read', 'curation.write'),
    }


def test_a_second_run_keeps_a_live_key_and_a_rotation_replaces_it(
    issued: World, tmp_path: Path
) -> None:
    _run(tmp_path)
    before = {n: (tmp_path / n).read_text() for n in NAMES}
    assert set(_run(tmp_path).values()) == {'kept'}
    assert {n: (tmp_path / n).read_text() for n in NAMES} == before
    assert set(_run(tmp_path, rotate=True).values()) == {'rotated'}
    for name in NAMES:
        assert (tmp_path / name).read_text() != before[name]
        assert len(_live(issued, name)) == 1  # the old key was revoked in the same step
        old = issued.keys[secret_digest(parse_api_key(before[name].strip()) or '')]
        assert old.revoked_at is not None


def test_minting_a_key_ends_every_earlier_live_key_of_that_service_by_name(
    issued: World, tmp_path: Path
) -> None:
    """A lost or emptied file must not leave the key it held alive: the old key could still sign a call."""
    _run(tmp_path)
    (tmp_path / 'vlm-worker').write_text('')
    assert _run(tmp_path) == {'detection-worker': 'kept', 'vlm-worker': 'rotated'}
    assert len(_live(issued, 'vlm-worker')) == 1
    assert len(_live(issued, 'detection-worker')) == 1
    assert issued.kinds().count('api_key_revoked') == 1


def test_a_revoked_or_wrong_file_is_replaced_not_kept(issued: World, tmp_path: Path) -> None:
    _run(tmp_path)
    detection = tmp_path / 'detection-worker'
    digest = secret_digest(parse_api_key(detection.read_text().strip()) or '')
    issued.keys[digest] = replace(issued.keys[digest], revoked_at=dt.datetime.now(dt.UTC))
    (tmp_path / 'vlm-worker').write_text('not a key\n')
    assert _run(tmp_path) == {'detection-worker': 'made', 'vlm-worker': 'rotated'}
    for name in NAMES:
        fresh = parse_api_key((tmp_path / name).read_text().strip()) or ''
        assert issued.keys[secret_digest(fresh)].revoked_at is None


def test_a_key_of_another_service_is_not_accepted_for_this_one(
    issued: World, tmp_path: Path
) -> None:
    _run(tmp_path, names=['vlm-worker'])
    (tmp_path / 'detection-worker').write_text((tmp_path / 'vlm-worker').read_text())
    assert _run(tmp_path, names=['detection-worker']) == {'detection-worker': 'made'}
    assert (
        len(_live(issued, 'vlm-worker')) == 1
    )  # the copied key was not revoked through the other name


def test_issuing_is_audited_without_the_secret(issued: World, tmp_path: Path) -> None:
    _run(tmp_path)
    _run(tmp_path, rotate=True)
    assert issued.kinds() == ['api_key_created'] * 2 + ['api_key_revoked', 'api_key_created'] * 2
    secrets = [(tmp_path / n).read_text().strip() for n in NAMES]
    assert not any(raw.rsplit('_', 1)[1] in repr(issued.audit) for raw in secrets)


def test_the_digest_of_a_made_secret_is_the_one_the_request_path_looks_up() -> None:
    from src.domain.api_key_secrets import new_secret

    made = new_secret()
    secret = parse_api_key(made.raw)
    assert secret is not None
    assert made.digest == secret_digest(secret)
    assert (
        credentials.secret_digest is secret_digest
    )  # the request path looks a key up with this one


def test_a_file_is_replaced_atomically_and_leaves_no_temporary(tmp_path: Path) -> None:
    path = tmp_path / 'dir' / 'name'
    script.write_secret(path, 'one')
    script.write_secret(path, 'two')
    assert path.read_text() == 'two\n'
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [p.name for p in path.parent.iterdir()] == ['name']


def test_a_service_reads_its_key_and_refuses_a_missing_or_wrong_file(tmp_path: Path) -> None:
    good = f'op_abcd1234_{"a" * 64}'
    (tmp_path / 'ok').write_text(good + '\n')
    assert service_keys.authorization_header(tmp_path / 'ok') == {'Authorization': f'Bearer {good}'}
    (tmp_path / 'bad').write_text('hello')
    for path in (tmp_path / 'bad', tmp_path / 'missing', tmp_path):
        with pytest.raises(service_keys.ServiceKeyUnavailableError):
            service_keys.authorization_header(path)


def test_the_key_file_is_the_default_path_unless_the_member_names_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The combined container mounts two keys on two targets; each member's run script names its own."""
    monkeypatch.delenv('OP_SERVICE_KEY_FILE', raising=False)
    assert str(service_keys.key_file()) == '/run/secrets/op_service_key'
    good = f'op_abcd1234_{"c" * 64}'
    held = tmp_path / 'vlm-worker'
    held.write_text(good)
    monkeypatch.setenv('OP_SERVICE_KEY_FILE', str(held))
    assert service_keys.key_file() == held
    assert service_keys.read_key() == good
    assert service_keys.authorization_header() == {'Authorization': f'Bearer {good}'}


def test_a_blank_key_file_setting_is_the_default_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_SERVICE_KEY_FILE', '  ')
    assert service_keys.key_file() == service_keys.SERVICE_KEY_FILE


def test_a_member_whose_named_key_file_is_missing_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_SERVICE_KEY_FILE', str(tmp_path / 'missing'))
    with pytest.raises(service_keys.ServiceKeyUnavailableError):
        service_keys.read_key()


def test_the_detection_worker_publishes_with_its_service_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from scripts.curation.worker import bulk_writer

    good = f'op_abcd1234_{"b" * 64}'
    (tmp_path / 'key').write_text(good)
    monkeypatch.setattr(service_keys, 'SERVICE_KEY_FILE', tmp_path / 'key')
    bulk_writer.event_client.cache_clear()
    client = bulk_writer.event_client()
    try:
        assert client is not None
        assert client.headers['authorization'] == f'Bearer {good}'
        assert bulk_writer.event_client() is client  # made once, reused
    finally:
        bulk_writer.event_client.cache_clear()


def test_the_detection_worker_without_a_key_publishes_nothing_and_says_so(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from scripts.curation.worker import bulk_writer

    monkeypatch.setattr(service_keys, 'SERVICE_KEY_FILE', tmp_path / 'missing')
    bulk_writer.event_client.cache_clear()
    asked: list[int] = []
    real = service_keys.authorization_header

    def counted() -> dict[str, str]:
        asked.append(1)
        return real()

    monkeypatch.setattr(service_keys, 'authorization_header', counted)
    try:
        assert bulk_writer.event_client() is None
        assert bulk_writer.event_client() is None  # said once, not asked again
        assert len(asked) == 1
    finally:
        bulk_writer.event_client.cache_clear()
