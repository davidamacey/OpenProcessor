"""Serve fixed server settings to code that reads them (plan 25 section 4.5), with no database.

Readers go through ``src.services.server_settings.store`` (``read`` on a route's session, ``current`` for a task or a
route dependency); a test that needs a mail account or a video switch sets them here instead of in the environment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.schemas.curation.admin_settings import EmailSettings, ModelSettings
from src.services.models import residency
from src.services.server_settings import store
from src.services.server_settings.model import ServerSettings


if TYPE_CHECKING:
    import pytest

#: Captured at import, before ``conftest._no_model_turned_off`` replaces the name.
_TURNED_OFF = residency.turned_off

MAIL = EmailSettings(host='mail.example.test', sender='photos@example.test')
"""A mail account the tests send to (``starttls``, port 587)."""


def serve_server_settings(
    monkeypatch: pytest.MonkeyPatch, settings: ServerSettings | None = None
) -> ServerSettings:
    """Make every reader of the server settings see ``settings`` (the defaults when ``None``)."""
    served = settings or ServerSettings()

    async def read(_session: Any = None) -> ServerSettings:
        return served

    async def current() -> ServerSettings:
        return served

    monkeypatch.setattr(store, 'read', read)
    monkeypatch.setattr(store, 'current', current)
    monkeypatch.setattr(residency, 'turned_off', _TURNED_OFF)
    return served


def serve_models_off(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Every model is on but ``names`` (a fresh install's settings turn the plate models off)."""
    serve_server_settings(monkeypatch, ServerSettings(models=ModelSettings(turned_off=names)))


def serve_mail(monkeypatch: pytest.MonkeyPatch) -> ServerSettings:
    """The mail account of :data:`MAIL` is set."""
    return serve_server_settings(monkeypatch, ServerSettings(email=MAIL))


async def mail_enabled(_session: Any = None) -> bool:
    """A stand-in for ``outbox.email_enabled`` while a test is about the rows written, not the account."""
    return True
