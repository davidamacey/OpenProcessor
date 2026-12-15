"""A job's own API key: who it acts as, what it may do, how long it lives, who sends it (chapter 13
INTERFACE section 12). The statements, the revoke at a job's end and the reaper's revoke are proved on
PostgreSQL in ``tests/db/test_api_keys_db.py`` (``-m db``)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from _keys import add_key, bearer
from sqlalchemy.orm import Session

from src.config.job_kinds import KINDS
from src.domain.access import JOB_KEY_MAX_TTL, SCOPES
from src.services.curation.bulk_ingest.sender import JobKeyAuth, make_client
from src.tasks.runtime import job_keys
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from _world import World

NOW = dt.datetime(2026, 12, 1, 9, 0, tzinfo=dt.UTC)
JOB = uuid.uuid4()
PROJECT = uuid.uuid4()


class _Repo:
    """What ``mint`` asks the repository: the owner of a project and the insert of a job key."""

    def __init__(self, owner: int | None = None) -> None:
        self.owner = owner
        self.inserted: list[dict[str, Any]] = []

    def project_owner(self, _session: Any, _project: uuid.UUID) -> int | None:
        return self.owner

    def insert_job_key(self, _session: Any, **values: Any) -> tuple[int, uuid.UUID]:
        self.inserted.append(values)
        return len(self.inserted), uuid.uuid4()


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch) -> _Repo:
    fake = _Repo()
    monkeypatch.setattr(job_keys.repo, 'project_owner', fake.project_owner)
    monkeypatch.setattr(job_keys.repo, 'insert_job_key', fake.insert_job_key)
    return fake


def _mint(requested_by: int | None = 7, soft_limit_s: int = 24 * 3600) -> job_keys.JobKey:
    return job_keys.mint(
        fake_as(Session, object()),
        job_id=JOB,
        project_id=PROJECT,
        requested_by=requested_by,
        scopes=['curation.write'],
        kind='bulk_ingest_run',
        soft_limit_s=soft_limit_s,
        now=NOW,
    )


def test_the_flagged_kinds_are_the_ones_that_call_the_api_and_hold_known_scopes() -> None:
    flagged = {name: kind.api_scopes for name, kind in KINDS.items() if kind.api_scopes}
    assert flagged == {
        'bulk_ingest_run': ('curation.write',),
        'library_path_repair': ('curation.write',),  # sends the kept paths through the ingest route
        'train': ('curation.write',),
    }
    for scopes in flagged.values():
        assert set(scopes) <= set(SCOPES) - {'admin', 'events.publish'}
    assert all(KINDS[name].project_scope == 'project' for name in flagged)


def test_a_job_key_lives_as_long_as_its_kind_may_run_and_never_over_a_day() -> None:
    assert job_keys.lifetime(600) == dt.timedelta(seconds=660)
    assert job_keys.lifetime(24 * 3600) == JOB_KEY_MAX_TTL
    assert job_keys.lifetime(72 * 3600) == JOB_KEY_MAX_TTL


def test_a_job_key_acts_as_the_person_who_started_the_job(repo: _Repo) -> None:
    repo.owner = 99
    key = _mint(requested_by=7)
    [row] = repo.inserted
    assert row['user_key'] == 7
    assert (row['job_id'], row['project_id']) == (JOB, PROJECT)
    assert row['scopes'] == ['curation.write']
    assert row['expires_at'] == NOW + JOB_KEY_MAX_TTL
    assert row['name'] == 'job bulk_ingest_run'
    assert key.raw.startswith('op_')
    assert key.raw not in repr(key)
    assert len(row['secret_sha256']) == 32


def test_a_job_nobody_started_acts_as_the_owner_of_its_project(repo: _Repo) -> None:
    repo.owner = 99
    _mint(requested_by=None)
    assert repo.inserted[0]['user_key'] == 99


def test_a_job_with_nobody_to_act_as_gets_no_key(repo: _Repo) -> None:
    with pytest.raises(job_keys.JobKeyUnavailableError):
        _mint(requested_by=None)
    assert repo.inserted == []


def test_the_holder_keeps_a_fresh_key_and_replaces_one_about_to_expire() -> None:
    made: list[job_keys.JobKey] = []

    def make() -> job_keys.JobKey:
        key = job_keys.JobKey(
            len(made) + 1,
            uuid.uuid4(),
            f'op_aaaaaaaa_{len(made):064x}',
            NOW + dt.timedelta(hours=48),  # made at about 24 h into the run, good for another day
        )
        made.append(key)
        return key

    first = job_keys.JobKey(
        0, uuid.uuid4(), 'op_aaaaaaaa_' + '0' * 64, NOW + dt.timedelta(hours=24)
    )
    holder = job_keys.JobKeyHolder(first, make)
    assert holder.current(NOW + dt.timedelta(hours=1)) is first
    assert made == []
    renewed = holder.current(NOW + dt.timedelta(hours=24) - job_keys.REFRESH_MARGIN)
    assert renewed is made[0]
    assert holder.current(NOW + dt.timedelta(hours=25)) is renewed
    assert len(made) == 1


def test_a_call_outside_a_job_has_no_key_and_is_refused() -> None:
    with pytest.raises(job_keys.MissingJobKeyError):
        job_keys.authorization_header()


def test_inside_a_job_the_header_is_the_jobs_current_key() -> None:
    key = job_keys.JobKey(1, uuid.uuid4(), 'op_aaaaaaaa_' + '1' * 64, NOW + dt.timedelta(days=1))
    holder = job_keys.JobKeyHolder(key, lambda: key)
    with job_keys.carrying(holder):
        assert job_keys.authorization_header() == {'Authorization': f'Bearer {key.raw}'}
    with pytest.raises(job_keys.MissingJobKeyError):
        job_keys.authorization_header()


def test_the_bulk_ingest_client_sends_the_jobs_key_on_every_request() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get('authorization'))
        return httpx.Response(200, json={})

    key = job_keys.JobKey(1, uuid.uuid4(), 'op_aaaaaaaa_' + '2' * 64, NOW + dt.timedelta(days=1))
    holder = job_keys.JobKeyHolder(key, lambda: key)

    async def run() -> None:
        async with httpx.AsyncClient(
            base_url='http://api', transport=httpx.MockTransport(handler), auth=JobKeyAuth()
        ) as client:
            with job_keys.carrying(holder):
                await client.post('/curation/projects/p/ingest/batch', json={})
                await client.get('/metrics')

    asyncio.run(run())
    assert seen == [f'Bearer {key.raw}'] * 2


def test_the_bulk_ingest_client_refuses_to_send_with_no_key() -> None:
    called: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(request)
        return httpx.Response(200)

    async def run() -> None:
        async with httpx.AsyncClient(
            base_url='http://api', transport=httpx.MockTransport(handler), auth=JobKeyAuth()
        ) as client:
            await client.get('/metrics')

    with pytest.raises(job_keys.MissingJobKeyError):
        asyncio.run(run())
    assert called == []


def test_the_client_the_runner_makes_is_the_keyed_one() -> None:
    client = make_client('http://api:8000')
    assert isinstance(client.auth, JobKeyAuth)


@pytest.mark.real_auth
def test_a_job_key_carries_only_its_scopes_through_the_real_app(client: Any, world: World) -> None:
    person = world.add_user()
    key, _ = add_key(
        world,
        person.user_key,
        ['curation.write'],
        kind='job',
        project_id=PROJECT,
        expires_at=NOW + dt.timedelta(days=3650),
    )
    refused = client.get('/curation/projects', headers=bearer(key))
    assert (refused.status_code, refused.json()['detail']['error']) == (403, 'scope_missing')
    refused = client.get('/curation/auth/admin_check', headers=bearer(key))
    assert refused.status_code == 403
    assert client.get('/curation/account/api_keys', headers=bearer(key)).status_code == 403


@pytest.mark.real_auth
def test_an_expired_job_key_is_refused(client: Any, world: World) -> None:
    person = world.add_user()
    key, _ = add_key(
        world,
        person.user_key,
        ['curation.read'],
        kind='job',
        project_id=PROJECT,
        expires_at=dt.datetime.now(dt.UTC) - dt.timedelta(seconds=1),
    )
    assert client.get('/curation/projects', headers=bearer(key)).status_code == 401
