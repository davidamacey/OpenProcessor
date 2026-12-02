"""How ``scripts/backup/cli.py`` reaches the backup service: through the API, or straight into the services.

Both gateways answer the same five questions with the same plain values, so the commands are written once:
the targets, a backup, a verify, the restore points and a job's state. The API gateway uses the routes of
``INTERFACE.md`` section 7 on the front's internal address (nothing here is published); the direct gateway
calls the service functions the routes call, for a server whose API is stopped (``--offline``). Both end in
the ``backup`` queue, which only ``backup-worker`` consumes, so there is never a second runner.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

import httpx

from scripts.curation._project_worker_utils import curation_api_prefix
from scripts.lib import api_auth
from scripts.lib.api_auth_httpx import ApiOnlyAuth
from src.db.engine import run_with_engine
from src.db.repos import backup_targets as targets_repo
from src.db.session import async_session_factory, deployment_tx
from src.schemas.curation.backup import BackupVerifyRequest
from src.services.backup import targets, verify
from src.services.jobs import status as job_status
from src.services.projects.script_binding import bind_script_actor


if TYPE_CHECKING:
    import argparse
    from collections.abc import Awaitable

API_BASE: Final = 'http://api:8000'
"""The front, by its compose service name and container port (the published port is the host's business)."""
APPLICATION: Final = 'op-backup-cli'
_REASON: Final = 'backup command line: the targets and points are deployment-wide'
HTTP_TIMEOUT_S: Final = 30.0
POINTS_LIMIT: Final = 50


class GatewayError(Exception):
    """The service refused or could not be reached; the message is a sentence for the person."""


@dataclass(frozen=True)
class Target:
    target_id: str
    name: str


@dataclass(frozen=True)
class Point:
    run_id: str
    label: str
    size_bytes: int
    verified: bool
    confirm_phrase: str
    note: str


@dataclass(frozen=True)
class JobState:
    status: str
    stage: str
    error_code: str | None
    error_message: str | None
    result: dict[str, Any]

    @property
    def finished(self) -> bool:
        return self.status in {
            'completed',
            'completed_with_errors',
            'failed',
            'cancelled',
            'interrupted',
        }

    @property
    def ok(self) -> bool:
        return self.status in {'completed', 'completed_with_errors'}


class Gateway(Protocol):
    def targets(self) -> list[Target]: ...
    def start_run(self, target: Target) -> str: ...
    def start_verify(self, target: Target, run_id: str | None) -> str: ...
    def points(self, target: Target) -> list[Point]: ...
    def job(self, job_id: str) -> JobState: ...


def _point(raw: Any) -> Point:
    return Point(
        run_id=raw.run_id,
        label=raw.label,
        size_bytes=raw.size_bytes,
        verified=raw.verified,
        confirm_phrase=raw.confirm_phrase,
        note=raw.note,
    )


def _job_state(view: Any) -> JobState:
    progress = view.progress if isinstance(view.progress, dict) else {}
    return JobState(
        status=view.status,
        stage=str(progress.get('stage') or ''),
        error_code=view.error_code,
        error_message=view.error_message,
        result=view.result or {},
    )


class DirectGateway:
    """The service functions the routes call, run in this process with a one-shot engine."""

    @staticmethod
    def _run[T](work: Awaitable[T]) -> T:
        bind_script_actor(_REASON)  # every direct call is one transaction of the system's
        return asyncio.run(run_with_engine(work, APPLICATION, one_shot=True))

    def targets(self) -> list[Target]:
        async def read() -> list[Target]:
            async with async_session_factory()() as session, deployment_tx(session, _REASON):
                rows = await targets_repo.list_all(session)
            return [Target(str(r.target_id), r.name) for r in rows]

        return self._run(read())

    def start_run(self, target: Target) -> str:
        async def start() -> str:
            async with async_session_factory()() as session:
                return (await targets.start_run(session, target.target_id)).id

        return self._run(start())

    def start_verify(self, target: Target, run_id: str | None) -> str:
        async def start() -> str:
            async with async_session_factory()() as session:
                body = BackupVerifyRequest(run_id=run_id)
                return (await verify.start_verify(session, target.target_id, body)).id

        return self._run(start())

    def points(self, target: Target) -> list[Point]:
        async def read() -> list[Point]:
            async with async_session_factory()() as session:
                page = await targets.list_restore_points(
                    session, target.target_id, None, POINTS_LIMIT
                )
            return [_point(p) for p in page.points]

        return self._run(read())

    def job(self, job_id: str) -> JobState:
        async def read() -> JobState:
            async with async_session_factory()() as session:
                return _job_state(
                    await job_status.get_job(session, uuid.UUID(job_id), project=None)
                )

        return self._run(read())


class ApiGateway:
    """The routes of ``INTERFACE.md`` section 7, called with ``httpx`` and the administrator's API key
    (``--api-key`` or ``OP_API_KEY``, sent to this address only; the backup routes are admin routes)."""

    def __init__(self, base: str = API_BASE, args: argparse.Namespace | None = None) -> None:
        # The default address is the compose network inside one host, so the key does not cross a LAN in clear.
        headers = api_auth.auth_headers(
            api_auth.api_key(args), base, allow_insecure_http=base == API_BASE
        )
        self._client = httpx.Client(
            base_url=base, timeout=HTTP_TIMEOUT_S, auth=ApiOnlyAuth(base, headers)
        )
        self._prefix = curation_api_prefix()

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise GatewayError(f'The API did not answer ({exc.__class__.__name__}).') from exc
        if response.status_code >= 400:
            detail = _detail(response)
            raise GatewayError(f'The API refused ({response.status_code}): {detail}')
        return response.json()

    def targets(self) -> list[Target]:
        overview = self._call('GET', f'{self._prefix}/backup')
        return [Target(t['target_id'], t['name']) for t in overview['targets']]

    def start_run(self, target: Target) -> str:
        return str(
            self._call('POST', f'{self._prefix}/backup/targets/{target.target_id}/run')['id']
        )

    def start_verify(self, target: Target, run_id: str | None) -> str:
        body = {'run_id': run_id}
        path = f'{self._prefix}/backup/targets/{target.target_id}/verify'
        return str(self._call('POST', path, json=body)['id'])

    def points(self, target: Target) -> list[Point]:
        path = f'{self._prefix}/backup/targets/{target.target_id}/restore_points'
        page = self._call('GET', path, params={'limit': POINTS_LIMIT})
        return [
            Point(
                run_id=p['run_id'],
                label=p['label'],
                size_bytes=p['size_bytes'],
                verified=p['verified'],
                confirm_phrase=p['confirm_phrase'],
                note=p.get('note', ''),
            )
            for p in page['points']
        ]

    def job(self, job_id: str) -> JobState:
        raw = self._call('GET', f'{self._prefix}/jobs/{job_id}')
        progress = raw.get('progress') or {}
        return JobState(
            status=raw['status'],
            stage=str(progress.get('stage') or ''),
            error_code=raw.get('error_code'),
            error_message=raw.get('error_message'),
            result=raw.get('result') or {},
        )

    def start_restore(self, target: Target, run_id: str, confirm: str) -> str:
        body = {'target_id': target.target_id, 'run_id': run_id, 'confirm': confirm}
        return str(self._call('POST', f'{self._prefix}/backup/restore', json=body)['id'])


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.reason_phrase
    detail = body.get('detail') if isinstance(body, dict) else None
    return detail if isinstance(detail, str) else response.reason_phrase
