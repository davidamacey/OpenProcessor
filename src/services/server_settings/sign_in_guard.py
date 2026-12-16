"""Turning password sign-in off must not lock everyone out (plan 25 card E7, fail closed).

A save that leaves password sign-in off is accepted only when a single sign-on provider is set and its discovery
document answers now: one bounded fetch, made before the write and outside its transaction. The upgrade import does
not come through here: it writes the values the install already ran with, and the provider may be unreachable
during an upgrade.

The same module is the escape hatch of the server's terminal (``./openprocessor user password-sign-in on``): it
needs the database only, so an administrator who is locked out can turn password sign-in back on.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Final

from src.config.accounts import account_settings
from src.config.env import EnvError
from src.db.repos import server_settings as repo
from src.services.accounts import audit
from src.services.accounts.credentials import credential_tx
from src.services.accounts.oidc_provider import ProviderConfig, ProviderError, verify_discovery
from src.services.server_settings import service
from src.services.server_settings.model import (
    InvalidSectionError,
    ServerSettings,
    UnreadableServerSettingsError,
    merged_document,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)

FIELD: Final = ('body', 'sign_in', 'password_sign_in')
NEEDS_PROVIDER: Final = (
    'Password sign-in can be turned off only while single sign-on is set (issuer and client id) '
    'so that people can still sign in.'
)
SECRET_MISSING: Final = (
    'Password sign-in can be turned off only while the single sign-on client secret is in place on the '
    'server; it is missing or empty.'
)
PROVIDER_SILENT: Final = (
    'Password sign-in can be turned off only while the single sign-on provider answers its '
    'discovery document; it did not answer just now.'
)


def _refusal(msg: str) -> InvalidSectionError:
    return InvalidSectionError([{'type': 'value_error', 'loc': FIELD, 'msg': msg}])


async def _stored() -> repo.Stored | None:
    async with credential_tx('server settings guard') as session:
        return await repo.read(session)


async def check_password_off(
    changes: Mapping[str, Mapping[str, Any]], *, expected_revision: int
) -> None:
    """Raise :class:`InvalidSectionError` (a 422 naming the field) when ``changes`` would leave password sign-in off
    without a provider that answers. A change that does not touch ``sign_in``, one that leaves it on, and a
    request on a stale revision (the save answers 409) pass."""
    if 'sign_in' not in changes:
        return
    stored = await _stored()
    if (repo.NO_ROW if stored is None else stored.revision) != expected_revision:
        return
    try:
        document = merged_document(None if stored is None else stored.value, changes, whole=False)
    except UnreadableServerSettingsError as exc:
        exc.revision = None if stored is None else stored.revision
        raise
    sign_in = ServerSettings.sign_in_from_document(document)
    if sign_in.password_sign_in:
        return
    if not sign_in.oidc_enabled or sign_in.oidc_issuer is None or sign_in.oidc_client_id is None:
        raise _refusal(NEEDS_PROVIDER)
    try:
        account_settings().oidc_client_secret()
    except EnvError as exc:
        logger.warning('sign_in_guard client secret unusable variable=%s', exc.name)
        raise _refusal(SECRET_MISSING) from None
    config = ProviderConfig(
        issuer=sign_in.oidc_issuer,
        client_id=sign_in.oidc_client_id,
        client_secret='',  # nosec B106  the discovery document is public: no secret is sent
        scopes=sign_in.oidc_scopes,
        settings_revision=expected_revision,
        allow_http=sign_in.oidc_allow_http,
    )
    try:
        await verify_discovery(config)
    except ProviderError as exc:
        logger.warning('sign_in_guard discovery failed reason=%s', exc.reason)
        raise _refusal(PROVIDER_SILENT) from None


async def set_password_sign_in(*, on: bool) -> None:
    """The terminal's way: set password sign-in on or off through the one save, with the system as the actor.
    Off meets the same check as the screen. :class:`InvalidSectionError` when the check refuses;
    nothing else of the stored document is read, so a section that is broken but is not this one never stops it (the
    sign-in section itself is repaired by this change)."""
    stored = await _stored()
    revision = repo.NO_ROW if stored is None else stored.revision
    changes = {'sign_in': {'password_sign_in': on}}
    if not on:
        await check_password_off(changes, expected_revision=revision)
    await service.save_repair(changes, expected_revision=revision, context=audit.AuditContext())


__all__ = [
    'InvalidSectionError',
    'UnreadableServerSettingsError',
    'check_password_off',
    'set_password_sign_in',
]
