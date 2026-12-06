"""What the phone app reads once it is connected, and what the web page draws as the connect code
(chapter 16 INTERFACE section 9).

Everything is served from settings and the words module: the upload address comes from the settings, never
from the request's ``Host`` header (behind nginx that is the proxy's), and the sentences the app shows for a
refusal are the server's own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, get_args

from src.config.phone import CACHE_CAP_DEFAULT_BYTES
from src.domain import phone_words as words
from src.schemas.curation.phone import (
    MAX_CHECK_ITEMS,
    MAX_VERIFY_ITEMS,
    FeedKind,
    PhoneConfig,
    PhoneConnect,
)


if TYPE_CHECKING:
    from src.config.phone import PhoneSettings


def phone_config(settings: PhoneSettings) -> PhoneConfig:
    """The configuration the app needs after it is connected."""
    return PhoneConfig(
        upload_base_url=settings.upload_base_url,
        upload_max_bytes=settings.upload_max_bytes,
        check_max_items=MAX_CHECK_ITEMS,
        verify_max_items=MAX_VERIFY_ITEMS,
        feed_kinds=list(get_args(FeedKind)),
        page_size=settings.sync_page,
        cache_cap_default_bytes=CACHE_CAP_DEFAULT_BYTES,
        refusals=dict(words.REFUSAL_WORDS),
        hints=settings.hints,
        title_drafts=settings.title_drafts,
    )


def phone_connect(settings: PhoneSettings, library: str) -> PhoneConnect:
    """The payload of the connect code: the address and the library, never a credential."""
    return PhoneConnect(server_url=settings.server_url, library=library)
