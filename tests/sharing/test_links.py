"""The owner's side of public links (chapter 15, lane L-SL): make, list, edit, rotate, revoke.

Offline: the repository, the transaction and the audit writer are replaced by recorders, so each test reads what
the service decided (what it stored, what it ended, what it wrote down) and never a database. The statements
themselves are planned in ``tests/db/test_sharing_plans.py`` and run for real in ``test_link_flow.py``
(``-m db``).
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import logging
import uuid
from collections.abc import Set as AbstractSet
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.db.repos.share_links import LinkRow
from src.domain.share_words import LINK_SLUG_NEEDS_PASSWORD_WORDS, LINK_THIS_DEVICE_ONLY_WORDS
from src.schemas.curation.sharing import LinkCreate, LinkEdit
from src.services.accounts.audit import AuditContext
from src.services.library.memories.eligibility import SharedEligibility
from src.services.sharing import links


PROJECT = uuid.UUID(int=7)
SESSION: Any = object()
NOW = dt.datetime(2026, 12, 3, 10, 0, tzinfo=dt.UTC)
CONTEXT = AuditContext(actor_user_key=5)
PASSWORD = 'a long enough phrase'
SECRET_MARKERS = (PASSWORD,)


def _row(**changes: Any) -> LinkRow:
    values: dict[str, Any] = {
        'link_key': 11,
        'link_id': uuid.UUID(int=11),
        'share_key': None,
        'album_entity_key': None,
        'target': 'photos',
        'title': None,
        'slug': None,
        'has_password': False,
        'is_key_link': True,
        'expires_at': NOW + dt.timedelta(days=30),
        'details': 'keep',
        'allow_download': True,
        'allow_upload': False,
        'upload_max_files': 0,
        'upload_max_bytes': 0,
        'uploaded_files': 0,
        'uploaded_bytes': 0,
        'revoked_at': None,
        'created_at': NOW,
        'last_opened_at': None,
        'password_hash': None,
        'include_plate_text': False,
    }
    values.update(changes)
    return LinkRow(**values)


class World:
    """What the service did, in order."""

    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []
        self.inserted: dict[str, Any] = {}
        self.photos: list[int] = []
        self.row = _row()
        self.revoke_changes = True
        self.slug_taken = False
        self.open_tx = 0

    def record(self, name: str, payload: Any = None) -> None:
        self.events.append((name, payload))

    def names(self) -> list[str]:
        return [name for name, _ in self.events]

    def audits(self) -> list[dict[str, Any]]:
        return [p for n, p in self.events if n == 'audit']


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()

    @asynccontextmanager
    async def project_tx(_session: Any, project: uuid.UUID):
        assert project == PROJECT
        w.open_tx += 1
        w.record('tx_begin')
        try:
            yield _session
        finally:
            w.open_tx -= 1
            w.record('tx_end')

    async def insert_link(_session: Any, values: dict[str, Any]) -> tuple[int, uuid.UUID] | None:
        w.inserted = dict(values)
        w.record('insert_link')
        if w.slug_taken:
            return None
        w.row = _row(
            target=values['target'],
            slug=values['slug'],
            has_password=values['password_hash'] is not None,
            is_key_link=values['key_hash'] is not None,
            details=values['details'],
            include_plate_text=values['include_plate_text'],
            share_key=values['share_key'],
            album_entity_key=3 if values['share_key'] else None,
        )
        return 11, uuid.UUID(int=11)

    async def insert_link_photos(_s: Any, _p: Any, _link: int, keys: list[int]) -> None:
        w.photos = list(keys)

    async def link_by_id(_s: Any, _p: Any, link_id: uuid.UUID) -> LinkRow | None:
        return w.row if link_id == w.row.link_id else None

    async def update_link(_s: Any, link_key: int, values: dict[str, Any]) -> bool:
        w.record('update_link', dict(values))
        return True

    async def revoke_link(_s: Any, link_key: int, now: dt.datetime) -> bool:
        w.record('revoke_link')
        return w.revoke_changes

    async def delete_link_sessions(_s: Any, link_key: int) -> int:
        w.record('delete_sessions', w.open_tx)
        return 1

    async def record_in(_s: Any, kind: str, outcome: str, context: Any, **kw: Any) -> uuid.UUID:
        w.record('audit', {'kind': kind, 'outcome': outcome, **kw})
        return uuid.uuid4()

    async def ensure_share(_s: Any, _p: Any, album: int, **_kw: Any) -> Any:
        return SimpleNamespace(share_key=21)

    async def photo_counts(*_a: Any) -> dict[int, int]:
        return {}

    async def album_counts(*_a: Any) -> dict[int, int]:
        return {}

    async def album_rows(*_a: Any, **_k: Any) -> dict[int, Any]:
        return {}

    async def album_row(_s: Any, _p: Any, _album_id: str) -> Any:
        return SimpleNamespace(entity_key=3, entity_id='album-wire', name='Trip')

    async def rule(_s: Any, _p: Any) -> SharedEligibility:
        return SharedEligibility((), {})

    async def policy(*, fresh: bool = False) -> tuple[str, int]:
        return 'store', 1

    async def hash_password(password: str) -> str:
        return f'argon2:{len(password)}'

    for name, fn in {
        'project_tx': project_tx,
        'shared_eligibility': rule,
        'read_location_policy': policy,
    }.items():
        monkeypatch.setattr(links, name, fn)
    for name, fn in {
        'insert_link': insert_link,
        'insert_link_photos': insert_link_photos,
        'link_by_id': link_by_id,
        'update_link': update_link,
        'revoke_link': revoke_link,
        'photo_counts': photo_counts,
        'album_counts': album_counts,
    }.items():
        monkeypatch.setattr(links.repo, name, fn)
    monkeypatch.setattr(links.album_shares, 'ensure_share', ensure_share)
    monkeypatch.setattr(links.share_directory, 'delete_link_sessions', delete_link_sessions)
    monkeypatch.setattr(links.audit, 'record_in', record_in)
    monkeypatch.setattr(links.library_albums, 'album_rows', album_rows)
    monkeypatch.setattr(links.albums, 'album_row', album_row)
    monkeypatch.setattr(links.passwords, 'hash_password', hash_password)
    monkeypatch.setattr(links.passwords, 'check_policy', lambda p, _min: p)
    monkeypatch.setattr(links.sessions, 'utc_now', lambda: NOW)
    return w


def _address(monkeypatch: pytest.MonkeyPatch, origin: str | None) -> None:
    for module in (links, links.share_albums):
        monkeypatch.setattr(
            module, 'account_settings', lambda: SimpleNamespace(public_origin=origin)
        )


@pytest.fixture(autouse=True)
def https_address(monkeypatch: pytest.MonkeyPatch) -> None:
    _address(monkeypatch, 'https://photos.example.org')


def _photos_link(**changes: Any) -> LinkCreate:
    values: dict[str, Any] = {
        'target': 'photos',
        'image_ids': [uuid.UUID(int=i).hex for i in range(1, 4)],
        'details': 'keep',
    }
    values.update(changes)
    return LinkCreate(**values)


def _album_link(**changes: Any) -> LinkCreate:
    values: dict[str, Any] = {
        'target': 'album',
        'album_id': 'album-wire',
        'details': 'keep',
        **changes,
    }
    return LinkCreate(**values)


async def _create(body: LinkCreate) -> Any:
    return await links.create_link(SESSION, PROJECT, body, CONTEXT, 8)


async def _no_chosen(
    monkeypatch: pytest.MonkeyPatch,
    keys: dict[str, int],
    sendable: set[int],
    videos: AbstractSet[int] = frozenset(),
) -> None:
    async def resolve(project: uuid.UUID, selection: Any) -> Any:
        return SimpleNamespace(keys=tuple(sorted(sendable)), video_keys=tuple(sorted(videos)))

    async def by_id(_s: Any, _p: Any, image_ids: list[str]) -> dict[str, int]:
        return {i: keys[i] for i in image_ids if i in keys}

    monkeypatch.setattr(links, 'resolve_photos_to_send', resolve)
    monkeypatch.setattr(links, 'photo_keys_by_image_id', by_id)


# --- the key ------------------------------------------------------------------------------------------


def test_the_address_holds_43_characters_of_base64url_and_the_stored_value_is_its_sha256() -> None:
    key = links.make_key()
    assert len(key) == 43
    assert base64.urlsafe_b64decode(key + '=')
    assert set(key) <= set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_')
    assert links.key_hash(key) == hashlib.sha256(key.encode()).digest()
    assert links.make_key() != key


@pytest.mark.asyncio
async def test_the_row_never_holds_the_key_and_the_answer_holds_it_once(world: World) -> None:
    answer = await _create(_album_link(password=PASSWORD))
    key = answer.url.split('/s/#')[1]
    assert len(key) == 43
    assert world.inserted['key_hash'] == hashlib.sha256(key.encode()).digest()
    assert key not in repr(world.inserted)
    assert key not in repr(world.audits())
    assert PASSWORD not in repr(world.inserted) + repr(world.audits())
    assert world.inserted['password_hash'] == f'argon2:{len(PASSWORD)}'
    assert answer.link.model_dump_json().find(key) == -1


@pytest.mark.asyncio
async def test_a_key_password_or_token_is_in_no_log_record(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        answer = await _create(_album_link(password=PASSWORD))
    key = answer.url.split('/s/#')[1]
    text = '\n'.join(r.getMessage() for r in caplog.records)
    assert key not in text
    assert PASSWORD not in text


@pytest.mark.asyncio
async def test_creating_a_link_writes_its_audit_row_in_the_same_transaction(world: World) -> None:
    await _create(_album_link())
    assert world.names().index('audit') < world.names().index('tx_end')
    (row,) = world.audits()
    assert row['kind'] == 'share_link_created'
    assert row['detail'] == {'link_id': str(uuid.UUID(int=11)), 'target': 'album'}


# --- the address ----------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_public_url_refuses_the_link(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _address(monkeypatch, None)
    with pytest.raises(RequestRejectedError) as refused:
        await _create(_album_link())
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'share_public_url_missing'
    assert world.inserted == {}


@pytest.mark.asyncio
async def test_a_plain_http_address_beyond_this_computer_is_refused(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _address(monkeypatch, 'http://192.168.1.20:5184')
    with pytest.raises(RequestRejectedError) as refused:
        await _create(_album_link())
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'share_needs_https'
    assert world.inserted == {}


@pytest.mark.asyncio
async def test_a_loopback_http_address_is_accepted_with_the_served_warning(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _address(monkeypatch, 'http://localhost:5184')
    answer = await _create(_album_link())
    assert answer.warning == LINK_THIS_DEVICE_ONLY_WORDS
    assert answer.url.startswith('http://localhost:5184/s/#')


@pytest.mark.asyncio
async def test_an_https_address_has_no_warning_and_the_key_stays_in_the_fragment(
    world: World,
) -> None:
    answer = await _create(_album_link())
    assert answer.warning is None
    assert answer.url.startswith('https://photos.example.org/s/#')
    assert '?' not in answer.url


# --- the custom address ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_slug_without_a_password_is_refused(world: World) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await _create(_album_link(slug='grandma-photos'))
    assert refused.value.status_code == 422
    assert refused.value.detail['error'] == 'share_slug_needs_password'
    assert refused.value.detail['message'] == LINK_SLUG_NEEDS_PASSWORD_WORDS
    assert world.inserted == {}


@pytest.mark.asyncio
async def test_a_slug_link_has_no_key_and_its_address_is_the_slug(world: World) -> None:
    answer = await _create(_album_link(slug='grandma-photos', password=PASSWORD))
    assert world.inserted['key_hash'] is None
    assert world.inserted['slug'] == 'grandma-photos'
    assert answer.url == 'https://photos.example.org/s/grandma-photos'


@pytest.mark.asyncio
async def test_a_taken_slug_is_refused(world: World) -> None:
    world.slug_taken = True
    with pytest.raises(RequestRejectedError) as refused:
        await _create(_album_link(slug='grandma-photos', password=PASSWORD))
    assert refused.value.status_code == 422
    assert refused.value.detail['error'] == 'share_slug_taken'


def test_the_slug_rule_matches_the_whole_string() -> None:
    assert links.valid_slug('grandma-photos')
    assert not links.valid_slug('grandma-photos\n')
    assert not links.valid_slug('-grandma-photos')
    assert not links.valid_slug('short')
    assert not links.valid_slug('UPPERCASE-slug')


# --- what a visitor learns ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_details_choice_the_location_policy_refuses_is_422(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def drop(*, fresh: bool = False) -> tuple[str, int]:
        return 'drop', 1

    monkeypatch.setattr(links, 'read_location_policy', drop)
    with pytest.raises(RequestRejectedError) as refused:
        await _create(_album_link(details='keep'))
    assert refused.value.status_code == 422
    assert refused.value.detail['error'] == 'share_details_refused'
    assert world.inserted == {}
    await _create(_album_link(details='strip'))
    assert world.inserted['details'] == 'strip'


# --- the chosen photos ----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_photos_link_keeps_the_owners_order_and_counts_what_it_leaves_out(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = [uuid.UUID(int=i).hex for i in (1, 2, 3, 4, 5)]
    keys = {ids[0]: 50, ids[1]: 10, ids[2]: 299, ids[3]: 30, ids[4]: 40}
    # 30 is kept out by a rule (not in the sendable set); 299 is a video and stays; nothing else is left out
    await _no_chosen(monkeypatch, keys, sendable={50, 10, 40}, videos={299})
    answer = await _create(_photos_link(image_ids=ids))
    assert world.photos == [50, 10, 299, 40]
    assert '1 of the chosen photos and videos were left out' in answer.sentence


@pytest.mark.asyncio
async def test_a_photos_link_of_nothing_shareable_is_refused(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = [uuid.UUID(int=1).hex]
    await _no_chosen(
        monkeypatch, {ids[0]: 299}, sendable=set()
    )  # the one photo is kept out by a rule
    with pytest.raises(RequestRejectedError) as refused:
        await _create(_photos_link(image_ids=ids))
    assert refused.value.status_code == 422
    assert world.inserted == {}


def test_a_photos_link_of_2001_photos_is_refused() -> None:
    ids = [uuid.UUID(int=i).hex for i in range(1, 2002)]
    with pytest.raises(ValidationError):
        _photos_link(image_ids=ids)
    _photos_link(image_ids=ids[:2000])


# --- change, rotate, revoke -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_password_change_ends_the_sessions_in_the_same_transaction(world: World) -> None:
    world.row = _row(has_password=True)
    await links.edit_link(
        SESSION, PROJECT, str(world.row.link_id), LinkEdit(password=PASSWORD), CONTEXT, 8
    )
    assert 'delete_sessions' in world.names()
    assert dict(world.events)['delete_sessions'] == 1  # called inside one open transaction
    update = dict(world.events)['update_link']
    assert update['password_hash'] == f'argon2:{len(PASSWORD)}'
    assert update['password_changed_at'] == NOW
    assert world.audits()[0]['detail']['fields'] == ['password']
    assert PASSWORD not in repr(world.events)


@pytest.mark.asyncio
async def test_removing_the_password_ends_the_sessions_too(world: World) -> None:
    world.row = _row(has_password=True)
    await links.edit_link(
        SESSION,
        PROJECT,
        str(world.row.link_id),
        LinkEdit(remove_password=True),
        CONTEXT,
        8,
    )
    assert 'delete_sessions' in world.names()
    assert dict(world.events)['update_link']['password_hash'] is None


@pytest.mark.asyncio
async def test_a_link_leaves_plate_text_out_unless_made_with_the_switch_on(world: World) -> None:
    await _create(_album_link())
    assert world.inserted['include_plate_text'] is False
    answer = await _create(_album_link(include_plate_text=True))
    assert world.inserted['include_plate_text'] is True
    assert answer.link.include_plate_text is True


@pytest.mark.asyncio
async def test_the_switch_is_edited_alone_and_a_link_edit_without_it_leaves_it(
    world: World,
) -> None:
    await links.edit_link(
        SESSION, PROJECT, str(world.row.link_id), LinkEdit(include_plate_text=True), CONTEXT, 8
    )
    assert dict(world.events)['update_link'] == {'include_plate_text': True}
    assert 'delete_sessions' not in world.names()
    world.events.clear()
    await links.edit_link(
        SESSION, PROJECT, str(world.row.link_id), LinkEdit(title='Trip'), CONTEXT, 8
    )
    assert dict(world.events)['update_link'] == {'title': 'Trip'}


@pytest.mark.asyncio
async def test_a_change_that_does_not_weaken_access_leaves_the_sessions(world: World) -> None:
    await links.edit_link(
        SESSION, PROJECT, str(world.row.link_id), LinkEdit(title='Trip'), CONTEXT, 8
    )
    assert 'delete_sessions' not in world.names()
    assert dict(world.events)['update_link'] == {'title': 'Trip'}


@pytest.mark.asyncio
async def test_a_slug_link_cannot_lose_its_password(world: World) -> None:
    world.row = _row(slug='grandma-photos', is_key_link=False, has_password=True)
    with pytest.raises(RequestRejectedError) as refused:
        await links.edit_link(
            SESSION,
            PROJECT,
            str(world.row.link_id),
            LinkEdit(remove_password=True),
            CONTEXT,
            8,
        )
    assert refused.value.detail['error'] == 'share_slug_needs_password'
    assert 'update_link' not in world.names()


@pytest.mark.asyncio
async def test_uploads_are_for_an_album_link_only(world: World) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await links.edit_link(
            SESSION,
            PROJECT,
            str(world.row.link_id),
            LinkEdit(allow_upload=True),
            CONTEXT,
            8,
        )
    assert refused.value.status_code == 422


@pytest.mark.asyncio
async def test_an_unknown_or_revoked_link_cannot_be_edited(world: World) -> None:
    with pytest.raises(RequestRejectedError) as unknown:
        await links.edit_link(
            SESSION, PROJECT, str(uuid.UUID(int=99)), LinkEdit(title='x'), CONTEXT, 8
        )
    assert unknown.value.status_code == 404
    world.row = _row(revoked_at=NOW)
    with pytest.raises(RequestRejectedError) as revoked:
        await links.edit_link(
            SESSION, PROJECT, str(world.row.link_id), LinkEdit(title='x'), CONTEXT, 8
        )
    assert revoked.value.status_code == 404


@pytest.mark.asyncio
async def test_rotating_makes_a_new_key_and_ends_every_session(world: World) -> None:
    old = links.key_hash('the old key')
    world.row = _row()
    answer = await links.rotate_link(SESSION, PROJECT, str(world.row.link_id), CONTEXT)
    new = answer.url.split('/s/#')[1]
    update = dict(world.events)['update_link']
    assert update == {'key_hash': hashlib.sha256(new.encode()).digest()}
    assert update['key_hash'] != old
    assert 'delete_sessions' in world.names()
    assert new not in repr(world.audits())


@pytest.mark.asyncio
async def test_a_custom_address_has_no_key_to_rotate(world: World) -> None:
    world.row = _row(slug='grandma-photos', is_key_link=False, has_password=True)
    with pytest.raises(RequestRejectedError) as refused:
        await links.rotate_link(SESSION, PROJECT, str(world.row.link_id), CONTEXT)
    assert refused.value.status_code == 422
    assert 'update_link' not in world.names()


@pytest.mark.asyncio
async def test_revoking_ends_the_sessions_and_is_audited_once(world: World) -> None:
    await links.revoke_link(SESSION, PROJECT, str(world.row.link_id), CONTEXT)
    assert world.names().count('delete_sessions') == 1
    assert [a['kind'] for a in world.audits()] == ['share_link_revoked']
    world.revoke_changes = (
        False  # already revoked: the answer is the same, nothing is written again
    )
    world.events.clear()
    await links.revoke_link(SESSION, PROJECT, str(world.row.link_id), CONTEXT)
    assert 'delete_sessions' not in world.names()
    assert world.audits() == []


@pytest.mark.asyncio
async def test_revoking_a_link_of_another_library_is_a_404(world: World) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await links.revoke_link(SESSION, PROJECT, str(uuid.UUID(int=404)), CONTEXT)
    assert refused.value.status_code == 404


def test_a_revoked_link_is_revoked_even_when_it_has_expired() -> None:
    both = _row(revoked_at=NOW, expires_at=NOW - dt.timedelta(days=1))
    assert links.state_of(both, NOW) == 'revoked'
    assert links.state_of(_row(expires_at=NOW - dt.timedelta(seconds=1)), NOW) == 'expired'
    assert links.state_of(_row(), NOW) == 'active'


# --- the routes -------------------------------------------------------------------------------------------


def _owner_client(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> Any:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.db_session import get_db
    from src.routers.curation._project_deps import require_project_owner
    from src.routers.curation.sharing import owner
    from src.schemas.curation.library_organise import sample
    from src.schemas.curation.sharing import ShareLink, ShareLinkCreated
    from src.services.library.scope import require_library

    async def create(
        session: Any, project: Any, body: Any, context: Any, min_length: int
    ) -> ShareLinkCreated:
        calls.append('create')
        link = ShareLink(**sample(ShareLink))
        return ShareLinkCreated(link=link, url='https://x.example/s/#k', warning=None, sentence='s')

    async def revoke(*args: Any) -> None:
        calls.append('revoke')

    monkeypatch.setattr(owner.links, 'create_link', create)
    monkeypatch.setattr(owner.links, 'revoke_link', revoke)
    monkeypatch.setattr(owner, 'current_project_id', lambda: PROJECT)
    app = FastAPI()
    app.include_router(owner.router, prefix='/curation/projects/{project}')
    app.dependency_overrides[require_library] = lambda: None
    app.dependency_overrides[get_db] = lambda: object()
    app.dependency_overrides[require_project_owner] = lambda: calls.append('owner_check')
    return TestClient(app)


def test_a_link_answer_is_never_cached_and_only_the_owner_makes_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    client = _owner_client(monkeypatch, calls)
    body = {'target': 'album', 'album_id': 'a', 'details': 'keep'}
    answer = client.post('/curation/projects/lib/library/shares/links', json=body)
    assert answer.status_code == 201
    assert answer.headers['cache-control'] == 'no-store'
    assert calls == ['owner_check', 'create']
    calls.clear()
    assert (
        client.delete(f'/curation/projects/lib/library/shares/links/{uuid.UUID(int=1)}').status_code
        == 204
    )
    assert calls == ['owner_check', 'revoke']


def test_a_link_without_a_password_never_reads_the_sign_in_settings_and_one_with_a_password_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review nit 3: an unreadable sign-in section must not stop a share link that has no password."""
    from src.core import sign_in_settings
    from src.services.accounts import AccountRefusalError
    from src.services.server_settings.model import UnreadableServerSettingsError

    async def unreadable() -> Any:
        raise UnreadableServerSettingsError('the stored server settings do not validate (sign_in)')

    monkeypatch.setattr(sign_in_settings.store, 'current_sign_in', unreadable)
    calls: list[str] = []
    client = _owner_client(monkeypatch, calls)
    plain = {'target': 'album', 'album_id': 'a', 'details': 'keep'}
    assert client.post('/curation/projects/lib/library/shares/links', json=plain).status_code == 201
    with pytest.raises(AccountRefusalError) as refused:  # the app's handler answers it as a 503
        client.post(
            '/curation/projects/lib/library/shares/links',
            json={**plain, 'password': 'a long enough one'},
        )
    assert (refused.value.status, refused.value.code) == (503, 'server_settings_unreadable')
    assert calls == ['owner_check', 'create', 'owner_check']


def test_a_link_is_classified_by_the_one_address_function_the_share_dialog_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        links.share_albums,
        'account_settings',
        lambda: SimpleNamespace(public_origin='http://localhost:5184'),
    )
    assert links.public_address().this_device_only is True
    monkeypatch.setattr(
        links.share_albums,
        'account_settings',
        lambda: SimpleNamespace(public_origin='https://photos.example.org'),
    )
    assert links.public_address() == links.PublicAddress(
        'https://photos.example.org', this_device_only=False
    )
