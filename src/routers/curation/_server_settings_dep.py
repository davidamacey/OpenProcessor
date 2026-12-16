"""The server settings as a route dependency: a route that needs one reads the whole document once and passes the
section down (plan 25 section 4.5)."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends

from src.services.server_settings import store
from src.services.server_settings.model import ServerSettings


async def _server_settings() -> ServerSettings:
    return await store.current()


ServerSettingsDep = Annotated[ServerSettings, Depends(_server_settings)]
