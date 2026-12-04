"""Opening a link and giving its password (chapter 15, lane L-SL): one refusal for every "not there", the limits
that lock a link after ten wrong passwords, and a hasher that is bounded.

Offline: the credential lookups and the audit writer are recorders; the limiter is ``limits``' memory storage
(the real Valkey one runs in ``test_link_flow.py``, ``-m db``) and the hasher is argon2-cffi's cheapest profile
behind the real hashing limiter.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import uuid
from typing import Any

import anyio
import pytest
from argon2 import PasswordHasher
from argon2.profiles import CHEAPEST
from limits.errors import StorageError
from limits.storage import storage_from_string

from src.core.exceptions import RequestRejectedError
from src.db.repos.share_directory import LinkRecord, LinkSessionRecord
from src.schemas.curation.sharing import LinkOpen
from src.services.accounts import AccountRefusalError, audit, hash_limiter, passwords, rate_limits
from src.services.sharing import credentials, link_access, link_sessions


NOW = dt.datetime.now(dt.UTC)
PASSWORD = 'correct horse'
CONTEXT = audit.AuditContext()
HASHER = PasswordHasher.from_parameters(CHEAPEST)
LINK_ID = uuid.UUID(int=42)


def _link(**changes: Any) -> LinkRecord:
    values: dict[str, Any] = {
        'link_key': 9,
        'link_id': LINK_ID,
        'project_id': uuid.UUID(int=1),
        'project_slug': 'lib',
        'share_key': None,
        'target': 'photos',
        'details': 'keep',
        'allow_download': True,
        'allow_upload': False,
        'password_hash': HASHER.hash(PASSWORD),
        'expires_at': NOW + dt.timedelta(days=3),
        'revoked_at': None,
    }
    values.update(changes)
    return LinkRecord(**values)


def _gate_session(link: LinkRecord, state: str = 'gate') -> LinkSessionRecord:
    return LinkSessionRecord(
        session_key=5,
        token_hash=b'\x00' * 32,
        state=state,
        guest_name=None,
        session_expires_at=NOW + dt.timedelta(hours=1),
        link=link,
    )


class Recorder:
    def __init__(self) -> None:
        self.link: LinkRecord | None = _link()
        self.session: LinkSessionRecord | None = None
        self.audits: list[tuple[str, str]] = []
        self.opened: list[dict[str, Any]] = []
        self.issued: list[str] = []
        self.touched = 0


@pytest.fixture
def rec(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    r = Recorder()
    storage = storage_from_string('async+memory://')
    monkeypatch.setattr(rate_limits, '_build_storage', lambda: storage)
    rate_limits._Process.limiter = None
    hash_limiter._Slots.limiter = None
    monkeypatch.setattr(passwords, '_hasher', lambda: HASHER)

    async def by_key(key: str) -> LinkRecord | None:
        return r.link

    async def by_slug(slug: str) -> LinkRecord | None:
        return r.link

    async def issue(link: LinkRecord, *, needs_password: bool) -> Any:
        r.issued.append('gate' if needs_password else 'open')
        return link_sessions.IssuedLinkSession('first-token', 5, link.expires_at)

    async def read(token: str) -> LinkSessionRecord | None:
        return r.session

    async def title(link_key: int) -> str | None:
        return 'Portugal'

    async def open_gate(session_key: int, *, token_hash: bytes, expires_at: dt.datetime) -> bool:
        r.opened.append({'session_key': session_key, 'token_hash': token_hash})
        return True

    async def touch(link_key: int) -> None:
        r.touched += 1

    async def record(kind: str, outcome: str, context: Any, **kw: Any) -> uuid.UUID:
        r.audits.append((kind, outcome))
        assert PASSWORD not in repr(kw)
        return uuid.uuid4()

    monkeypatch.setattr(credentials, 'link_by_key', by_key)
    monkeypatch.setattr(credentials, 'link_by_slug', by_slug)
    monkeypatch.setattr(credentials, 'link_title', title)
    monkeypatch.setattr(credentials, 'open_gate_session', open_gate)
    monkeypatch.setattr(credentials, 'touch_link', touch)
    monkeypatch.setattr(link_sessions, 'issue', issue)
    monkeypatch.setattr(link_sessions, 'read', read)
    monkeypatch.setattr(audit, 'record', record)
    return r


async def _open(key: str = 'k' * 43, address: str = '203.0.113.7') -> link_access.Visit:
    return await link_access.open_link(LinkOpen(key=key), address=address, context=CONTEXT)


async def _password(
    password: str, *, address: str = '203.0.113.7', token: str | None = 'first-token'
) -> link_access.Visit:
    return await link_access.accept_password(
        str(LINK_ID), token, password, address=address, context=CONTEXT
    )


# --- open: one refusal for every "not there" -------------------------------------------------------------


@pytest.mark.asyncio
async def test_unknown_revoked_and_revoked_and_expired_are_one_404_and_expired_alone_is_410(
    rec: Recorder,
) -> None:
    refusals: dict[str, RequestRejectedError] = {}
    for name, link in {
        'unknown': None,
        'revoked': _link(revoked_at=NOW),
        'both': _link(revoked_at=NOW, expires_at=NOW - dt.timedelta(days=1)),
    }.items():
        rec.link = link
        with pytest.raises(RequestRejectedError) as refused:
            await _open()
        refusals[name] = refused.value
    assert {e.status_code for e in refusals.values()} == {404}
    assert refusals['unknown'].detail == refusals['revoked'].detail == refusals['both'].detail
    rec.link = _link(expires_at=NOW - dt.timedelta(seconds=1))
    with pytest.raises(RequestRejectedError) as gone:
        await _open()
    assert gone.value.status_code == 410
    assert gone.value.detail['error'] == 'share_expired'
    assert rec.issued == []


@pytest.mark.asyncio
async def test_a_link_without_a_password_opens_at_once_and_says_so_once(rec: Recorder) -> None:
    rec.link = _link(password_hash=None)
    visit = await _open()
    assert rec.issued == ['open']
    assert visit.gate.needs_password is False
    assert visit.gate.title == 'Portugal'
    assert visit.token == 'first-token'
    assert rec.audits == [('share_link_opened', 'ok')]
    assert rec.touched == 1


@pytest.mark.asyncio
async def test_a_link_with_a_password_opens_at_the_gate_and_serves_no_title(rec: Recorder) -> None:
    visit = await _open()
    assert rec.issued == ['gate']
    assert visit.gate.needs_password is True
    assert visit.gate.title is None
    assert rec.audits == []


@pytest.mark.asyncio
async def test_open_is_limited_per_address(rec: Recorder) -> None:
    rec.link = None
    for _ in range(30):
        with pytest.raises(RequestRejectedError):
            await _open(address='198.51.100.1')
    with pytest.raises(AccountRefusalError) as limited:
        await _open(address='198.51.100.1')
    assert (limited.value.status, limited.value.code) == (429, 'too_many_attempts')
    with pytest.raises(RequestRejectedError):  # another address is not limited
        await _open(address='198.51.100.2')


# --- the password -----------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_right_password_opens_the_session_under_a_new_token(rec: Recorder) -> None:
    rec.session = _gate_session(rec.link)  # type: ignore[arg-type]
    visit = await _password(PASSWORD)
    assert visit.gate.needs_password is False
    assert visit.gate.title == 'Portugal'
    assert visit.token is not None
    assert visit.token != 'first-token'
    assert len(visit.token) == 43
    (opened,) = rec.opened
    assert opened['session_key'] == 5
    assert opened['token_hash'] == hashlib.sha256(visit.token.encode()).digest()
    assert rec.audits == [('share_link_opened', 'ok')]


@pytest.mark.asyncio
async def test_a_wrong_password_is_refused_audited_and_opens_nothing(rec: Recorder) -> None:
    rec.session = _gate_session(rec.link)  # type: ignore[arg-type]
    with pytest.raises(link_access.WrongPasswordError):
        await _password('not it')
    assert rec.opened == []
    assert rec.audits == [('share_link_password_failed', 'refused')]


@pytest.mark.asyncio
async def test_ten_wrong_passwords_lock_the_link_for_that_address_and_the_right_one_is_refused(
    rec: Recorder,
) -> None:
    rec.session = _gate_session(rec.link)  # type: ignore[arg-type]
    for _ in range(10):
        with pytest.raises(link_access.WrongPasswordError):
            await _password('not it', address='203.0.113.7')
    with pytest.raises(link_access.LinkLockedError) as locked:
        await _password(PASSWORD, address='203.0.113.7')
    assert locked.value.retry_after >= 1
    assert rec.opened == []
    visit = await _password(
        PASSWORD, address='203.0.113.99'
    )  # one address's failures lock that address only
    assert visit.token is not None


@pytest.mark.asyncio
async def test_a_hundred_failures_from_many_addresses_lock_the_link_for_everyone(
    rec: Recorder,
) -> None:
    rec.session = _gate_session(rec.link)  # type: ignore[arg-type]
    for host in range(10):
        for _ in range(10):
            with pytest.raises(link_access.WrongPasswordError):
                await _password('not it', address=f'192.0.2.{host}')
    with pytest.raises(link_access.LinkLockedError):
        await _password(PASSWORD, address='192.0.2.200')


@pytest.mark.asyncio
async def test_a_limiter_that_cannot_be_reached_answers_503_and_lets_no_password_through(
    rec: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Down:
        async def test(self, *_a: Any) -> bool:
            raise StorageError(ConnectionError('valkey is down'))

        hit = clear = test

    monkeypatch.setattr(rate_limits, '_limiter', lambda: Down())
    rec.session = _gate_session(rec.link)  # type: ignore[arg-type]
    with pytest.raises(AccountRefusalError) as down:
        await _password(PASSWORD)
    assert (down.value.status, down.value.code) == (503, 'rate_limiter_unavailable')
    assert rec.opened == []


@pytest.mark.asyncio
async def test_no_cookie_a_cookie_of_another_link_or_a_revoked_link_is_the_one_404(
    rec: Recorder,
) -> None:
    refusals = []
    for session, token in (
        (None, None),
        (None, 'a token nobody holds'),
        (_gate_session(_link(link_id=uuid.UUID(int=77))), 'first-token'),
        (_gate_session(_link(revoked_at=NOW)), 'first-token'),
    ):
        rec.session = session
        with pytest.raises(RequestRejectedError) as refused:
            await _password(PASSWORD, token=token)
        refusals.append((refused.value.status_code, refused.value.detail))
    assert len({repr(r) for r in refusals}) == 1
    assert refusals[0][0] == 404


@pytest.mark.asyncio
async def test_an_expired_link_answers_410_to_a_visitor_with_a_session(rec: Recorder) -> None:
    rec.link = _link(expires_at=NOW - dt.timedelta(seconds=1))
    rec.session = _gate_session(rec.link)
    with pytest.raises(RequestRejectedError) as gone:
        await _password(PASSWORD)
    assert gone.value.status_code == 410


@pytest.mark.asyncio
async def test_a_password_is_checked_in_a_worker_thread_under_the_hashing_limit(
    rec: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec.session = _gate_session(rec.link)  # type: ignore[arg-type]
    monkeypatch.setattr(hash_limiter, 'HASH_WAIT_SECONDS', 0.05)
    slots = anyio.CapacityLimiter(1)
    hash_limiter._Slots.limiter = slots
    holder = object()
    await slots.acquire_on_behalf_of(
        holder
    )  # every slot is taken: the hash waits, then 503, nothing is hashed
    try:
        with pytest.raises(AccountRefusalError) as busy:
            await _password(PASSWORD)
    finally:
        slots.release_on_behalf_of(holder)
    assert (busy.value.status, busy.value.code) == (503, 'sign_in_busy')
    assert rec.opened == []


@pytest.mark.asyncio
async def test_no_password_or_token_is_in_a_log_record(
    rec: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    rec.session = _gate_session(rec.link)  # type: ignore[arg-type]
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(link_access.WrongPasswordError):
            await _password('a wrong secret phrase')
        visit = await _password(PASSWORD)
    text = '\n'.join(r.getMessage() for r in caplog.records)
    assert 'a wrong secret phrase' not in text
    assert PASSWORD not in text
    assert visit.token is not None
    assert visit.token not in text
    assert 'first-token' not in text


@pytest.mark.asyncio
async def test_giving_the_password_again_on_an_open_session_changes_nothing(rec: Recorder) -> None:
    rec.session = _gate_session(rec.link, state='open')  # type: ignore[arg-type]
    visit = await _password('anything at all')
    assert visit.token is None
    assert rec.opened == []
    assert rec.audits == []
