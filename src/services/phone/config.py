"""What the phone app reads once it is connected, and what the web page draws as the connect code
(chapter 16 INTERFACE section 9).

Everything is served from settings and the words module: the upload address comes from the settings, never
from the request's ``Host`` header (behind nginx that is the proxy's), and the sentences the app shows for a
refusal are the server's own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, get_args

from src.config.phone import CACHE_CAP_DEFAULT_BYTES, LOCAL_CA_PATH
from src.domain import phone_words as words
from src.schemas.curation.phone import (
    MAX_CHECK_ITEMS,
    MAX_VERIFY_ITEMS,
    FeedKind,
    LocalCaHelp,
    PhoneConfig,
    PhoneConnect,
)


if TYPE_CHECKING:
    from src.config.phone import PhoneSettings
    from src.schemas.curation.admin_settings import PhoneSettings as PhoneSection


def phone_config(
    settings: PhoneSettings, phones: PhoneSection, kept_hint_kinds: frozenset[words.HintKind]
) -> PhoneConfig:
    """The configuration the app needs after it is connected; ``phones`` is the server setting section of what the server takes from phones; ``kept_hint_kinds`` are the reading kinds the
    library keeps now (``hints.kept_kinds``), served in the words module's order."""
    return PhoneConfig(
        upload_base_url=settings.upload_base_url,
        upload_max_bytes=settings.upload_max_bytes,
        check_max_items=MAX_CHECK_ITEMS,
        verify_max_items=MAX_VERIFY_ITEMS,
        feed_kinds=list(get_args(FeedKind)),
        page_size=settings.sync_page,
        cache_cap_default_bytes=CACHE_CAP_DEFAULT_BYTES,
        refusals=dict(words.REFUSAL_WORDS),
        hints=phones.hints,
        hint_kinds=[
            kind for kind in get_args(words.HintKind) if phones.hints and kind in kept_hint_kinds
        ],
        title_drafts=phones.title_drafts,
    )


def phone_connect(settings: PhoneSettings, library: str) -> PhoneConnect:
    """The answer of the connect route: the address and the library the code carries, never a credential, and
    the help for trusting the install's own certificate authority when it has one."""
    help_ = (
        LocalCaHelp(
            ca_url=settings.server_url + LOCAL_CA_PATH,
            title=words.LOCAL_CA_TITLE,
            intro=words.LOCAL_CA_INTRO,
            ios_steps=list(words.LOCAL_CA_IOS_STEPS),
            android_steps=list(words.LOCAL_CA_ANDROID_STEPS),
        )
        if settings.local_ca
        else None
    )
    return PhoneConnect(
        server_url=settings.server_url, library=library, local_ca=help_, pin=settings.pin
    )
