"""A job's own API key: made when a job that calls the API starts, gone when it ends (chapter 13, INTERFACE
section 12; the pattern of GitHub's automatic per-run token,
https://docs.github.com/en/actions/security-for-github-actions/security-guides/automatic-token-authentication).

A job kind that calls the API over HTTP (``JobKind.api_scopes``: the bulk ingest, the training run) gets a key
of kind ``job`` that

- acts as the person who started the job (a job nobody started, a tick's, acts as the owner of its project),
- holds only the kind's scopes and only the job's project,
- expires at most :data:`~src.domain.access.JOB_KEY_MAX_TTL` after it is made, and
- is revoked, with every other key of the job, when the job's handler ends, and by the reaper when a lease is
  lost (statement A7).

The runtime (``job_task``, which may open the transactions) calls :func:`mint` and :func:`revoke_for_job` with
a session it owns and carries a :class:`JobKeyHolder` into the handler's context; the handler's HTTP client
sends :func:`authorization_header`, which asks the holder for a new key shortly before the old one expires, so
a run longer than a day keeps working. The secret lives in memory only: never in a file, a log or a job row
(the trainer's file protocol is gone, so there is no request file to hold it).

This module lives with the job runtime, not under ``services``, because the trainer image carries the runtime
and no service code (``tests/trainer/test_trainer_import_minimal.py``); it imports only the repository layer,
the domain and the standard library.
"""

from __future__ import annotations

import datetime as dt
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from src.db.repos import api_keys as repo
from src.domain.access import JOB_KEY_MAX_TTL
from src.domain.api_key_secrets import new_secret


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.orm import Session

REFRESH_MARGIN: Final = dt.timedelta(minutes=10)
"""A key with less than this left is replaced before the next call."""


class JobKeyUnavailableError(Exception):
    """A job that must call the API has no person to act as (it was started by no one and its project has
    no owner), so it gets no key and does not run."""


class MissingJobKeyError(RuntimeError):
    """Code that runs outside a job, or in a job of a kind not flagged ``api_scopes``, tried to call the API
    as a job."""


@dataclass(frozen=True, slots=True)
class JobKey:
    """A job key just made. ``raw`` is the secret: held in memory, never printed."""

    key_key: int
    key_id: uuid.UUID
    raw: str = field(repr=False)
    expires_at: dt.datetime


def lifetime(soft_limit_s: int) -> dt.timedelta:
    """How long a job key lives: the kind's soft limit and a minute, at most a day."""
    return min(JOB_KEY_MAX_TTL, dt.timedelta(seconds=soft_limit_s + 60))


def acting_person(session: Session, requested_by: int | None, project_id: uuid.UUID) -> int:
    """Who a job's key acts as: the person who started it, else the owner of its project.
    Raises :class:`JobKeyUnavailableError` when neither exists."""
    person = requested_by if requested_by is not None else repo.project_owner(session, project_id)
    if person is None:
        raise JobKeyUnavailableError(str(project_id))
    return person


def mint(
    session: Session,
    *,
    job_id: uuid.UUID,
    project_id: uuid.UUID,
    requested_by: int | None,
    scopes: Sequence[str],
    kind: str,
    soft_limit_s: int,
    now: dt.datetime | None = None,
) -> JobKey:
    """Make the key of a job in the caller's transaction (which commits it)."""
    moment = now or dt.datetime.now(dt.UTC)
    person = acting_person(session, requested_by, project_id)
    fresh = new_secret()
    expires = moment + lifetime(soft_limit_s)
    key_key, key_id = repo.insert_job_key(
        session,
        user_key=person,
        job_id=job_id,
        project_id=project_id,
        name=f'job {kind}',
        prefix=fresh.prefix,
        secret_sha256=fresh.digest,
        scopes=scopes,
        created_at=moment,
        expires_at=expires,
    )
    return JobKey(key_key, key_id, fresh.raw, expires)


def revoke_for_job(session: Session, job_ids: Sequence[uuid.UUID]) -> int:
    """End every live key of these jobs (A7), in the caller's transaction. Answers how many were live."""
    return repo.revoke_job_keys(session, list(job_ids), dt.datetime.now(dt.UTC))


class JobKeyHolder:
    """The job's current key, replaced by ``make`` when it is about to expire.

    One holder per running job. A handler may call from several threads, so replacing is under a lock; the
    lock guards this process's copy of the secret only, never shared state (the keys are database rows)."""

    def __init__(self, first: JobKey, make: Callable[[], JobKey]) -> None:
        self._key = first
        self._make = make
        self._lock = threading.Lock()

    def current(self, now: dt.datetime | None = None) -> JobKey:
        moment = now or dt.datetime.now(dt.UTC)
        with self._lock:
            if self._key.expires_at - moment <= REFRESH_MARGIN:
                self._key = self._make()
            return self._key


_HOLDER: ContextVar[JobKeyHolder | None] = ContextVar('op_job_key', default=None)


@contextmanager
def carrying(holder: JobKeyHolder | None) -> Iterator[None]:
    """Make ``holder`` the key every call of this context (and each task or thread that copies it) sends."""
    token = _HOLDER.set(holder)
    try:
        yield
    finally:
        _HOLDER.reset(token)


def authorization_header() -> dict[str, str]:
    """``Authorization: Bearer <the job's key>`` for one call. Raises :class:`MissingJobKeyError` outside a job
    that holds a key, so a call never goes out anonymously."""
    holder = _HOLDER.get()
    if holder is None:
        raise MissingJobKeyError('this code runs with no job key')
    return {'Authorization': f'Bearer {holder.current().raw}'}
