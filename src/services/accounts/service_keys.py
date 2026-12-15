"""The keys of the long-running services that call the API over HTTP (chapter 13, INTERFACE section 12).

Two services call the API with no person behind them: the detection worker (it publishes
``crop.region_verified`` events) and the VLM worker (it queues and polls label batches). Each holds one
key of kind ``service`` with only the scopes its calls need. ``./openprocessor user service-keys`` (the
script ``scripts/admin/service_keys.py``) makes the keys at install and upgrade and writes each to
``secrets/service_keys/<name>`` at mode 0600; compose mounts a service's own file, read-only, at
:data:`SERVICE_KEY_FILE` and no other service's. The key never expires: it is replaced by running the
script with ``--rotate`` and restarting the service
(https://docs.docker.com/compose/how-tos/use-secrets/).

:func:`authorization_header` is what a service's HTTP client sends; it raises
:class:`ServiceKeyUnavailableError` when the file is missing or is not a key, so a service never calls the
API anonymously.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from src.config.env import env_path
from src.db.repos import api_keys as repo
from src.domain.api_key_secrets import new_secret
from src.services.accounts import audit
from src.services.accounts.credentials import credential_tx, lookup_key, parse_api_key
from src.services.accounts.sessions import utc_now


SERVICE_KEY_SCOPES: Final[dict[str, tuple[str, ...]]] = {
    'detection-worker': ('events.publish',),
    'vlm-worker': ('curation.read', 'curation.write'),
}
"""Service name to the scopes of its key: the detection worker's event publish, and the VLM worker's
``POST .../vlm/label_batch`` (a workspace write) and the poll of its job (a workspace read)."""

SERVICE_KEY_FILE: Final = Path('/run/secrets/op_service_key')
"""Where a service finds its own key inside its container."""

SERVICE_KEY_FILE_ENV: Final = 'OP_SERVICE_KEY_FILE'
"""The member of the combined ``api`` container that holds two keys names its own file here (its run
script sets it); a container with one key leaves it unset and reads :data:`SERVICE_KEY_FILE`."""


def key_file() -> Path:
    """The file this process reads its key from: ``OP_SERVICE_KEY_FILE``, else :data:`SERVICE_KEY_FILE`."""
    return env_path(SERVICE_KEY_FILE_ENV, SERVICE_KEY_FILE)


AUDIT_CONTEXT: Final = audit.AuditContext()


class ServiceKeyUnavailableError(RuntimeError):
    """The service's key file is missing, unreadable or not a key."""


@dataclass(frozen=True, slots=True)
class IssuedServiceKey:
    """A service key just made: ``raw`` goes into the service's file once."""

    name: str
    key_id: uuid.UUID
    raw: str = field(repr=False)
    replaced: bool


def read_key(path: Path | None = None) -> str:
    """The key in a service's file (default: :func:`key_file`). Raises
    :class:`ServiceKeyUnavailableError` rather than return nothing."""
    path = path or key_file()
    try:
        raw = path.read_text(encoding='ascii').strip()
    except (OSError, UnicodeDecodeError) as exc:
        msg = f'no service key at {path}: run `./openprocessor user service-keys`'
        raise ServiceKeyUnavailableError(msg) from exc
    if parse_api_key(raw) is None:
        msg = f'the file {path} does not hold an API key'
        raise ServiceKeyUnavailableError(msg)
    return raw


def authorization_header(path: Path | None = None) -> dict[str, str]:
    """``Authorization: Bearer <the service's key>`` for the client of a service, made once per client."""
    return {'Authorization': f'Bearer {read_key(path)}'}


async def is_current(name: str, raw: str | None) -> bool:
    """Whether ``raw`` is a live key of service ``name`` with exactly the scopes the service needs
    (statement A2, through ``credentials.lookup_key``)."""
    secret = None if raw is None else parse_api_key(raw)
    if secret is None:
        return False
    record = await lookup_key(secret)
    return (
        record is not None
        and record.kind == 'service'
        and record.service_name == name
        and record.revoked_at is None
        and tuple(record.scopes) == SERVICE_KEY_SCOPES[name]
    )


async def issue(name: str) -> IssuedServiceKey:
    """Make a new key for service ``name`` and, in the same transaction, revoke every earlier live key of
    that service by name (the one its file held and any whose file was lost). Raises ``KeyError`` for a name
    that is not a service."""
    scopes = SERVICE_KEY_SCOPES[name]
    fresh = new_secret()
    now = utc_now()
    async with credential_tx(f'service key {name}') as session:
        revoked = await repo.revoke_live_service_keys(session, name, now)
        for key_id in revoked:
            await audit.record_in(
                session,
                'api_key_revoked',
                'ok',
                AUDIT_CONTEXT,
                detail={'key_id': str(key_id), 'service': name},
            )
        _key_key, key_id = await repo.insert_key(
            session,
            kind='service',
            user_key=None,
            service_name=name,
            project_id=None,
            name=name,
            prefix=fresh.prefix,
            secret_sha256=fresh.digest,
            scopes=scopes,
            created_at=now,
            expires_at=None,
        )
        await audit.record_in(
            session,
            'api_key_created',
            'ok',
            AUDIT_CONTEXT,
            detail={'key_id': str(key_id), 'service': name, 'scopes': list(scopes)},
        )
    return IssuedServiceKey(name, key_id, fresh.raw, bool(revoked))
