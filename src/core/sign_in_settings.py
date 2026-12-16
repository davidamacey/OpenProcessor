"""The ``sign_in`` section of the server settings, as a dependency of the routes that need it.

A route takes the section as a value and passes it down (plan 25 section 4.5); no helper reads the settings on its
own. An unreadable stored document refuses the request: sign-in never falls back to "provider off, password on".
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import Depends

from src.services.accounts import AccountRefusalError
from src.services.server_settings import store
from src.services.server_settings.model import UnreadableServerSettingsError


logger = logging.getLogger(__name__)


async def sign_in_loaded() -> store.Loaded:
    try:
        return await store.current_loaded()
    except UnreadableServerSettingsError as exc:
        logger.error('server_settings_unreadable %s', exc)
        raise AccountRefusalError(503, 'server_settings_unreadable') from None


async def sign_in_loaded_or_none() -> store.Loaded | None:
    try:
        return await store.current_loaded()
    except UnreadableServerSettingsError:
        logger.error('server_settings_unreadable at sign-out')
        return None


SignInLoaded = Annotated[store.Loaded, Depends(sign_in_loaded)]
"""The settings and the revision they were read at; the sign-in section is ``.settings.sign_in``."""
SignInLoadedOrNone = Annotated[store.Loaded | None, Depends(sign_in_loaded_or_none)]
"""For sign-out only: it must work while the settings cannot be read, and then the provider is not told."""
