"""What a lookup of accounts returns: a person, a session with its person, a key with its person and a setup
link, a passkey and a spent passkey ceremony (chapter 13). Plain values: ``src.db.repos.accounts`` builds them, the services and the routers read them."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import datetime as dt


@dataclass(frozen=True, slots=True)
class UserRecord:
    """A person, as the sign-in needs them. ``password_hash`` is read here and nowhere else."""

    user_key: int
    id: uuid.UUID
    email: str | None
    display_name: str
    role: str
    is_owner: bool
    state: str
    password_hash: str | None
    password_changed_at: dt.datetime | None
    pin_hash: str | None
    require_passkey: bool
    created_at: dt.datetime
    last_sign_in_at: dt.datetime | None


@dataclass(frozen=True, slots=True)
class SessionRecord:
    """A cookie session and the person it belongs to (one join, statement A1)."""

    session_key: int
    id: uuid.UUID
    user_key: int
    auth_method: str
    created_at: dt.datetime
    last_seen_at: dt.datetime
    idle_expires_at: dt.datetime
    expires_at: dt.datetime
    reauth_at: dt.datetime | None
    elevated_at: dt.datetime | None
    elevated_until: dt.datetime | None
    revoked_at: dt.datetime | None
    user_id: uuid.UUID
    role: str
    is_owner: bool
    state: str


@dataclass(frozen=True, slots=True)
class KeyRecord:
    """An API key and, for a person's or a job's key, the person (statement A2). A service key has
    no person: its ``user_*`` fields are ``None``."""

    key_key: int
    id: uuid.UUID
    kind: str
    service_name: str | None
    project_id: uuid.UUID | None
    scopes: list[str]
    last_used_at: dt.datetime | None
    expires_at: dt.datetime | None
    revoked_at: dt.datetime | None
    user_key: int | None
    user_id: uuid.UUID | None
    role: str | None
    is_owner: bool | None
    state: str | None


@dataclass(frozen=True, slots=True)
class SetupLink:
    """An unused, unexpired setup link and the person it is for."""

    flow_id: uuid.UUID
    expires_at: dt.datetime
    user: UserRecord


@dataclass(frozen=True, slots=True)
class SessionRow:
    """One session of a person as the list shows it (statement A5)."""

    session_key: int
    id: uuid.UUID
    auth_method: str
    created_at: dt.datetime
    last_seen_at: dt.datetime
    expires_at: dt.datetime
    ip: str | None
    user_agent: str


@dataclass(frozen=True, slots=True)
class AuditRow:
    """One audit event with the person it was about and the one who did it, names read now (statement A12)."""

    event_key: int
    id: uuid.UUID
    at: dt.datetime
    kind: str
    outcome: str
    actor_user_id: uuid.UUID | None
    actor_name: str | None
    subject_user_id: uuid.UUID | None
    subject_name: str | None
    project_id: uuid.UUID | None
    ip: str | None
    user_agent: str
    detail: dict[str, Any]


@dataclass(frozen=True, slots=True)
class PersonRow:
    """A person as an administrator's list shows them (statement A10); no credential is in it."""

    user_key: int
    id: uuid.UUID
    email: str | None
    display_name: str
    role: str
    is_owner: bool
    state: str
    has_password: bool
    require_passkey: bool
    oidc_linked: bool
    quota_bytes: int | None
    created_at: dt.datetime
    last_sign_in_at: dt.datetime | None
    disabled_at: dt.datetime | None
    delete_after: dt.datetime | None


@dataclass(frozen=True, slots=True)
class PasskeyRecord:
    """A stored passkey: the public key and the sign count are what a sign-in verifies against."""

    passkey_key: int
    id: uuid.UUID
    user_key: int
    credential_id: bytes
    public_key: bytes
    sign_count: int
    transports: list[str]
    aaguid: uuid.UUID | None
    backup_eligible: bool
    backed_up: bool
    name: str
    created_at: dt.datetime
    last_used_at: dt.datetime | None


@dataclass(frozen=True, slots=True)
class FlowRecord:
    """A passkey ceremony just spent: the challenge it issued and whom it was issued for."""

    challenge: bytes
    user_key: int | None
    session_key: int | None


@dataclass(frozen=True, slots=True)
class SignInWays:
    """What a person could still sign in with if one passkey went: the shape of the last-way check."""

    password: bool
    oidc: bool
    other_passkeys: int
