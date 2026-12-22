"""The ``sign_in`` section of the server settings, as a dependency of the routes that need it.

A route takes the section as a value and passes it down (plan 25 section 4.5); no helper reads the settings on its
own. Only the sign-in section is read and validated: another section that does not validate never touches
sign-in. An unreadable sign-in section refuses the request: sign-in never falls back to "provider off, password on".
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import Depends

from src.schemas.curation.admin_settings import SignInSettings
from src.services.accounts import AccountRefusalError
from src.services.server_settings import store
from src.services.server_settings.model import UnreadableServerSettingsError


logger = logging.getLogger(__name__)


async def sign_in_loaded() -> store.SignInRead:
    try:
        return await store.current_sign_in()
    except UnreadableServerSettingsError as exc:
        logger.error('server_settings_unreadable %s', exc)
        raise AccountRefusalError(503, 'server_settings_unreadable') from None


async def sign_in_loaded_or_none() -> store.SignInRead | None:
    try:
        return await store.current_sign_in()
    except UnreadableServerSettingsError:
        logger.error('server_settings_unreadable')
        return None


async def password_min_length_for(*, password_is_set: bool) -> int:
    """The shortest password, read only when a password is being set: a route that may have none (a share link
    without one) never depends on the sign-in settings otherwise."""
    if not password_is_set:
        return SignInSettings().password_min_length
    return (await sign_in_loaded()).sign_in.password_min_length


SignInLoaded = Annotated[store.SignInRead, Depends(sign_in_loaded)]
"""The sign-in section and the revision it was read at."""
SignInLoadedOrNone = Annotated[store.SignInRead | None, Depends(sign_in_loaded_or_none)]
"""For sign-out and for reading the session: both must work while the settings cannot be read. The provider is
then not told of a sign-out, and a provider is not among the ways to confirm."""
