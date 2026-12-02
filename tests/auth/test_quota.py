"""A person's quota (chapter 13 section 11): the arithmetic, the served usage, ``bytes_left`` of the upload check and
the refusal at keep. The repositories are replaced by dictionaries; the database proofs are
``tests/db/test_accounts_plans.py`` (the statements) and ``tests/db/test_quota_keep.py`` (the lock)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from _client import HEADERS, cookie_header, set_cookies
from _world import PASSWORD, World

from src.core.exceptions import EngineUnavailableError
from src.db.repos import account_usage, project_members
from src.schemas.curation.internal_ingest import UploadedRequest
from src.services.accounts import AccountRefusalError, quota
from src.services.curation import uploaded_ingest


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastapi.testclient import TestClient
    from sqlalchemy.ext.asyncio import AsyncSession

SESSION = cast('AsyncSession', None)  # the fake repositories ignore the session
GB = 1_000_000_000
MB = 1_000_000
MINE, OTHER = uuid.uuid4(), uuid.uuid4()


@dataclass
class Store:
    """What the repositories would hold: owners, counters and the quota of each person."""

    owners: dict[uuid.UUID, int] = field(default_factory=dict)
    counters: dict[uuid.UUID, int] = field(default_factory=dict)
    quotas: dict[int, int | None] = field(default_factory=dict)
    locked: list[int] = field(default_factory=list)
    elsewhere_reads: int = 0
    invisible: set[int] = field(default_factory=set)
    """Owners whose ``users`` row the acting person or system cannot see inside a project transaction."""
    deployment: int = 0


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Store:
    held = Store()

    @asynccontextmanager
    async def tx(reason: str) -> AsyncIterator[None]:
        if reason == 'quota other projects':
            held.elsewhere_reads += 1
        held.deployment += 1
        try:
            yield None
        finally:
            held.deployment -= 1

    async def owned_project_ids(_s: Any, user_key: int) -> frozenset[uuid.UUID]:
        return frozenset(p for p, owner in held.owners.items() if owner == user_key)

    async def owner_key_of(_s: Any, project_id: uuid.UUID) -> int | None:
        return held.owners.get(project_id)

    async def uploaded_bytes(_s: Any, ids: list[uuid.UUID]) -> dict[uuid.UUID, int]:
        return {p: held.counters[p] for p in ids if p in held.counters}

    async def lock_quota(_s: Any, user_key: int) -> None:
        held.locked.append(user_key)

    async def limit_of(_s: Any, user_key: int) -> account_usage.Limit | None:
        if user_key in held.invisible and not held.deployment:
            return None  # a project transaction of another actor: the row policy hides the person
        return account_usage.Limit(held.quotas[user_key]) if user_key in held.quotas else None

    monkeypatch.setattr(quota, 'credential_tx', tx)
    monkeypatch.setattr(account_usage, 'limit_of', limit_of)
    monkeypatch.setattr(project_members, 'owned_project_ids', owned_project_ids)
    monkeypatch.setattr(project_members, 'owner_key_of', owner_key_of)
    monkeypatch.setattr(account_usage, 'uploaded_bytes', uploaded_bytes)
    monkeypatch.setattr(account_usage, 'lock_quota', lock_quota)
    return held


# --- the arithmetic ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('quota_bytes', 'used', 'incoming', 'allowed'),
    [
        (None, 10**15, 10**15, True),
        (100, 40, 60, True),  # exactly at the quota
        (100, 40, 61, False),  # one byte over
        (100, 100, 0, True),
        (100, 120, 1, False),
        (0, 0, 1, False),
    ],
)
def test_a_batch_fits_up_to_the_quota_and_not_one_byte_past(
    quota_bytes: int | None, used: int, incoming: int, allowed: bool
) -> None:
    assert quota.fits(quota_bytes, used, incoming) is allowed


def test_bytes_left_is_none_without_a_limit_and_never_negative() -> None:
    assert quota.left_of(None, 5) is None
    assert quota.left_of(100, 40) == 60
    assert quota.left_of(100, 100) == 0
    assert quota.left_of(100, 130) == 0


@pytest.mark.parametrize(
    ('used', 'limit', 'sentence'),
    [
        (4_200_000_000, 50 * GB, '4.2 GB of 50 GB used'),
        (0, 50 * GB, '0 B of 50 GB used'),
        (950, 5_000_000, '950 B of 5 MB used'),
        (12_400_000, 200 * GB, '12.4 MB of 200 GB used'),
        (4_200_000_000, None, '4.2 GB used, no limit'),
    ],
)
def test_the_served_sentence_names_both_sizes_in_decimal_units(
    used: int, limit: int | None, sentence: str
) -> None:
    assert quota.usage_sentence(used, limit) == sentence
    assert quota.Usage(used, limit).sentence == sentence


def test_the_fraction_is_used_over_quota_and_a_zero_quota_is_full() -> None:
    assert quota.Usage(25, 100).fraction == 0.25
    assert quota.Usage(25, None).fraction is None
    assert quota.Usage(0, 0).fraction == 1.0


# --- the usage and the upload check ----------------------------------------------------------


@pytest.mark.asyncio
async def test_usage_is_the_counters_of_the_projects_the_person_owns_and_no_others(
    store: Store,
) -> None:
    second = uuid.uuid4()
    store.owners = {MINE: 7, second: 7, OTHER: 8}
    store.counters = {MINE: 3 * GB, second: GB, OTHER: 50 * GB}
    store.quotas = {7: 50 * GB}
    found = await quota.usage(7)
    assert (found.used_bytes, found.quota_bytes, found.bytes_left) == (4 * GB, 50 * GB, 46 * GB)


@pytest.mark.asyncio
async def test_a_project_without_a_counter_row_has_used_nothing(store: Store) -> None:
    store.owners = {MINE: 7}
    assert await quota._used(SESSION, 7) == 0
    assert await quota._used(SESSION, 99) == 0


@pytest.mark.asyncio
async def test_the_upload_check_names_the_bytes_the_owner_has_left(store: Store) -> None:
    store.quotas = {7: 10 * GB, 8: None}
    store.owners = {MINE: 7, OTHER: 8}
    store.counters = {MINE: 4 * GB, OTHER: 99 * GB}
    assert await quota.project_bytes_left(MINE) == 6 * GB
    assert await quota.project_bytes_left(OTHER) is None
    assert await quota.project_bytes_left(uuid.uuid4()) == 0  # nobody owns it: it takes nothing


# --- the check at keep ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_early_check_refuses_a_batch_past_the_quota_without_locking(
    store: Store,
) -> None:
    store.owners = {MINE: 7}
    store.counters = {MINE: 185 * 10**6}
    store.quotas = {7: 200 * 10**6}
    await quota.precheck_project(MINE, 15 * 10**6)  # exactly at the quota
    with pytest.raises(AccountRefusalError) as refused:
        await quota.precheck_project(MINE, 15 * 10**6 + 1)
    assert (refused.value.status, refused.value.code) == (413, 'quota_exceeded')
    assert store.locked == []  # the lock is the insert transaction's, not the early check's


@pytest.mark.asyncio
async def test_the_early_check_never_refuses_a_person_without_a_limit_and_refuses_an_unowned_project(
    store: Store,
) -> None:
    store.owners = {MINE: 7}
    store.counters = {MINE: 10**15}
    store.quotas = {7: None}
    await quota.precheck_project(MINE, 10**15)
    with pytest.raises(AccountRefusalError, match='413'):
        await quota.precheck_project(uuid.uuid4(), 1)


@pytest.mark.asyncio
async def test_a_photo_that_would_pass_the_quota_is_not_admitted_and_the_row_was_locked(
    store: Store,
) -> None:
    """Fifteen megabytes each against 200 with 184 used: the first fits, the next two do not; a 1 MB one after
    them fits exactly (each photo is judged on what the admitted ones already add)."""
    store.owners = {MINE: 7}
    store.counters = {MINE: 184 * 10**6}
    store.quotas = {7: 200 * 10**6}
    admitted = await quota.admit(SESSION, MINE, [15 * MB, 15 * MB, 15 * MB, 1 * MB])
    assert admitted == [True, False, False, True]
    assert store.locked == [7]


@pytest.mark.asyncio
async def test_a_person_with_no_limit_is_admitted_whole_and_never_locked(store: Store) -> None:
    store.owners = {MINE: 7}
    store.quotas = {7: None}
    assert await quota.admit(SESSION, MINE, [10**12, 10**12]) == [True, True]
    assert store.locked == []


@pytest.mark.asyncio
async def test_the_usage_at_admit_is_this_project_plus_the_owners_other_projects(
    store: Store,
) -> None:
    store.owners = {MINE: 7, OTHER: 7}
    store.counters = {MINE: 100 * MB, OTHER: 90 * MB}
    store.quotas = {7: 200 * MB}
    assert await quota.admit(SESSION, MINE, [10 * MB, 1]) == [
        True,
        False,
    ]  # 190 + 10 = 200, then one over
    assert store.elsewhere_reads == 1


@pytest.mark.asyncio
async def test_a_system_actor_that_cannot_see_the_owner_row_is_still_held_to_the_quota(
    store: Store,
) -> None:
    """A service key uploads into a limited account: the actor sees no ``users`` row in the project transaction,
    and the answer is the quota's, never "no limit"; the owner is locked all the same."""
    store.owners = {MINE: 7}
    store.counters = {MINE: 184 * MB}
    store.quotas = {7: 200 * MB}
    store.invisible = {7}
    assert await quota.admit(SESSION, MINE, [15 * MB, 15 * MB, 1 * MB]) == [True, False, True]
    assert store.locked == [7]


@pytest.mark.asyncio
async def test_a_system_actor_uploading_into_an_unlimited_account_is_admitted(store: Store) -> None:
    store.owners = {MINE: 7}
    store.quotas = {7: None}
    store.invisible = {7}
    assert await quota.admit(SESSION, MINE, [10**12]) == [True]
    assert store.locked == []


@pytest.mark.asyncio
async def test_an_owner_nobody_can_read_admits_nothing(store: Store) -> None:
    """The project has an owner member row but no person behind it (the row is gone): closed, not open."""
    store.owners = {MINE: 7}
    store.invisible = {7}
    assert await quota.admit(SESSION, MINE, [1]) == [False]


@pytest.mark.asyncio
async def test_a_project_nobody_owns_admits_nothing(store: Store) -> None:
    assert await quota.admit(SESSION, uuid.uuid4(), [1, 2]) == [False, False]


# --- the keep of an upload ---------------------------------------------------------------------


def _request(*sizes: int) -> UploadedRequest:
    photos = [
        {
            'index': i,
            'key': f'landing/12/{"a" * 64}.u1.{i}',
            'identifier': f'IMG_{i}.jpg',
            'extension': '.jpg',
            'size': size,
            'imohash': 'a' * 32,
            'sha256': 'a' * 64,
        }
        for i, size in enumerate(sizes)
    ]
    return UploadedRequest.model_validate({'project_key': 12, 'photos': photos})


class _Client:
    kept = 0

    async def keep(self, _project: int, keys: list[str]) -> list[Any]:
        type(self).kept += len(keys)
        raise EngineUnavailableError('the test keeps nothing')


@pytest.mark.asyncio
async def test_a_refused_batch_is_kept_nowhere_and_the_check_sees_the_whole_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[tuple[uuid.UUID, int]] = []

    async def refuse(project_id: uuid.UUID, incoming: int) -> None:
        asked.append((project_id, incoming))
        raise AccountRefusalError(413, 'quota_exceeded')

    _Client.kept = 0
    monkeypatch.setattr(uploaded_ingest.quota, 'precheck_project', refuse)
    monkeypatch.setattr(uploaded_ingest, 'current_project_id', lambda: MINE)
    monkeypatch.setattr(uploaded_ingest.photo_path, 'get_photo_path_client', _Client)
    monkeypatch.setattr(uploaded_ingest.photo_path_keys, 'key_path', lambda k: Path('/s') / k)
    with pytest.raises(AccountRefusalError) as refused:
        await uploaded_ingest.ingest_uploaded(_request(10, 20, 30), registry=None)
    assert refused.value.status == 413
    assert asked == [(MINE, 60)]
    assert _Client.kept == 0


@pytest.mark.asyncio
async def test_a_photo_that_failed_before_the_keep_is_not_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation.ingest_models import IngestResult

    asked: list[int] = []

    async def reserve(_project_id: uuid.UUID, incoming: int) -> None:
        asked.append(incoming)
        raise AccountRefusalError(413, 'quota_exceeded')

    monkeypatch.setattr(uploaded_ingest.quota, 'precheck_project', reserve)
    monkeypatch.setattr(uploaded_ingest, 'current_project_id', lambda: MINE)
    refused = {0: IngestResult(status='failed', image_path='x', error='taken')}
    with pytest.raises(AccountRefusalError):
        await uploaded_ingest.ingest_uploaded(_request(10, 20, 30), registry=None, refused=refused)
    assert asked == [50]


# --- GET /account/usage ------------------------------------------------------------------------


def _login(client: TestClient, email: str) -> dict[str, str]:
    answer = client.post(
        '/curation/auth/login', json={'email': email, 'password': PASSWORD}, headers=HEADERS
    )
    assert answer.status_code == 200, answer.text
    return {**HEADERS, **cookie_header(set_cookies(answer)[0].split(';')[0].split('=', 1)[1])}


@pytest.mark.real_auth
def test_the_account_usage_route_serves_the_numbers_and_the_sentence(
    client: TestClient, world: World, store: Store
) -> None:
    person = world.add_user()
    store.quotas = {person.user_key: 50 * GB}
    store.owners = {MINE: person.user_key, OTHER: person.user_key + 1000}
    store.counters = {MINE: 4_200_000_000, OTHER: 7 * GB}
    answer = client.get('/curation/account/usage', headers=_login(client, person.email))
    assert answer.status_code == 200, answer.text
    assert answer.json() == {
        'used_bytes': 4_200_000_000,
        'quota_bytes': 50 * GB,
        'bytes_left': 50 * GB - 4_200_000_000,
        'fraction': 4_200_000_000 / (50 * GB),
        'sentence': '4.2 GB of 50 GB used',
    }


@pytest.mark.real_auth
def test_without_a_quota_the_route_serves_no_limit(
    client: TestClient, world: World, store: Store
) -> None:
    person = world.add_user()
    store.quotas = {person.user_key: None}
    store.owners = {MINE: person.user_key}
    store.counters = {MINE: GB}
    body = client.get('/curation/account/usage', headers=_login(client, person.email)).json()
    assert (body['quota_bytes'], body['bytes_left'], body['fraction']) == (None, None, None)
    assert body['sentence'] == '1 GB used, no limit'


@pytest.mark.real_auth
def test_the_usage_route_needs_a_session(client: TestClient, world: World, store: Store) -> None:
    assert client.get('/curation/account/usage', headers=HEADERS).status_code == 401
