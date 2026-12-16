"""``GET {L}/outbound``: every place the product can send data off this host, and its state now.

The entries are the registry of :mod:`src.domain.outbound`, which the source tree is tested against. Each state
is read from the real setting, never kept by hand: the active model endpoint of the library and where its URL
points (:func:`src.services.labeling.vlm_url_policy.acompute_locality`, the same rule that asks for the
external-images acknowledgement), the library settings ``vlm_titles`` and ``search_translation``, the connected calendar accounts, the map
tile URL, ``OP_STORAGE_URL``, the starter music manifest and ``HF_HUB_OFFLINE``. A destination that cannot be
resolved counts as outside the host (fail closed).

:func:`entries_of` is pure over :class:`Facts`; :func:`read_outbound` gathers the facts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from src.config import get_curation_config
from src.config.env import env_optional_str, env_str
from src.config.smtp import smtp_account
from src.config.storage import store_is_bucket
from src.db.repos import library_calendar as calendar_repo
from src.db.session import project_tx
from src.domain.outbound import (
    ELSEWHERE,
    NOTHING_SENT,
    OUTBOUND,
    SCOPE_LABELS,
    SOME_SENT,
    STATE_LABELS,
    State,
)
from src.schemas.curation.library_running import Outbound, OutboundEntry
from src.services.labeling import vlm_endpoints
from src.services.labeling.vlm_url_policy import (
    STACK_VLM_SERVICE,
    acompute_locality,
    parse_endpoint_url,
    sends_images_externally,
)
from src.services.library import settings as library_settings
from src.services.library.memories.titles import HOSTED
from src.services.library.render.music import starter_tracks
from src.services.server_settings import store as server_settings


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.admin_settings import SignInSettings

STORAGE_ENDPOINT_VAR = 'OP_STORAGE_S3_ENDPOINT'
HF_HOST = 'huggingface.co'
THIS_SERVER_MODEL = 'the labeling model on this server'
POINTS_HOST = "github.com (the project's releases)"
GOOGLE_HOST = 'Google (accounts.google.com, www.googleapis.com)'
_TRUE = frozenset({'1', 'true', 'yes', 'on'})
Rule = Callable[['Facts'], tuple[State, str]]


@dataclass(frozen=True)
class Place:
    """A destination: its name in words and whether it lies outside this host."""

    where: str
    external: bool


@dataclass(frozen=True)
class Facts:
    """Everything the states are read from."""

    any_vlm_endpoint: bool
    active_vlm: Place | None
    titles_hosted: bool
    translation_hosted: bool
    calendar_providers: frozenset[str]
    tiles: Place
    bucket: Place | None
    """``None``: the store is a folder on this host."""
    music: Place
    models_offline: bool
    sso: Place | None = None
    """The single sign-on provider; ``None``: single sign-on is off."""
    mail: Place | None = None
    """The mail account share emails are sent through; ``None``: no account is set, so no email is sent."""


def _vlm_images(f: Facts) -> tuple[State, str]:
    if not f.any_vlm_endpoint:
        return 'not_configured', ELSEWHERE
    active = f.active_vlm
    return ('on' if active and active.external else 'off'), (active.where if active else ELSEWHERE)


def _hosted_text(hosted: Callable[[Facts], bool]) -> Rule:
    """The rule of a setting that lets text (never a picture) go to the active model: on only when the
    setting says ``hosted_text_only`` and that model is outside this host."""

    def rule(f: Facts) -> tuple[State, str]:
        active = f.active_vlm
        where = active.where if active else ELSEWHERE
        if not hosted(f):
            return 'off', where
        if active is None:
            return 'not_configured', where
        return ('on' if active.external else 'off'), where

    return rule


def _calendar(provider: str, where: str) -> Rule:
    def rule(f: Facts) -> tuple[State, str]:
        return ('on' if provider in f.calendar_providers else 'off'), where

    return rule


def _sso(f: Facts) -> tuple[State, str]:
    if f.sso is None:
        return 'not_configured', ELSEWHERE
    return ('on' if f.sso.external else 'off'), f.sso.where


def _mail(f: Facts) -> tuple[State, str]:
    if f.mail is None:
        return 'off', ELSEWHERE
    return 'on', f.mail.where


def _object_store(f: Facts) -> tuple[State, str]:
    if f.bucket is None:
        return 'off', ELSEWHERE
    return ('on' if f.bucket.external else 'off'), f.bucket.where


RULES: dict[str, Rule] = {
    'vlm_images': _vlm_images,
    'hosted_titles': _hosted_text(lambda f: f.titles_hosted),
    'hosted_search_translation': _hosted_text(lambda f: f.translation_hosted),
    'calendar_google': _calendar('google', GOOGLE_HOST),
    'calendar_caldav': _calendar('caldav', ELSEWHERE),
    'calendar_ics_url': _calendar('ics_url', ELSEWHERE),
    'map_tiles': lambda f: ('on' if f.tiles.external else 'off', f.tiles.where),
    'object_store': _object_store,
    'sso_provider': _sso,
    'share_email': _mail,
    'starter_music': lambda f: ('on', f.music.where),
    'points_download': lambda _f: ('off', POINTS_HOST),
    'model_downloads': lambda f: ('off' if f.models_offline else 'on', HF_HOST),
}
"""One rule per registry entry: ``(state, destination)`` read from the facts."""


def entries_of(facts: Facts) -> Outbound:
    """The served page for ``facts``: one entry per registry spec, in registry order."""
    entries = []
    for spec in OUTBOUND:
        state, where = RULES[spec.entry_id](facts)
        entries.append(
            OutboundEntry(
                entry_id=spec.entry_id,
                label=spec.label,
                sends=spec.sends.format(where=where),
                state=state,
                state_label=STATE_LABELS[state],
                scope=spec.scope,
                scope_label=SCOPE_LABELS[spec.scope],
                setting=spec.setting,
                where_to_change=spec.where_to_change,
            )
        )
    n_on = sum(e.state == 'on' for e in entries)
    return Outbound(entries=entries, sentence=SOME_SENT.format(n=n_on) if n_on else NOTHING_SENT)


async def _place(url: str) -> Place:
    """Where ``url`` points; an address that cannot be read or resolved is outside the host."""
    try:
        locality = await acompute_locality(url, cached=True)
        host = parse_endpoint_url(url).host
    except ValueError:
        return Place(urlsplit(url).hostname or ELSEWHERE, True)
    if host == STACK_VLM_SERVICE:
        return Place(THIS_SERVER_MODEL, sends_images_externally(locality))
    return Place(host, sends_images_externally(locality))


async def _active_vlm() -> tuple[bool, Place | None]:
    await vlm_endpoints.refresh_vlm_state()
    found = bool(vlm_endpoints.available_vlm_endpoints())
    try:
        endpoint = vlm_endpoints.active_vlm_endpoint()
    except vlm_endpoints.VlmEndpointUnavailableError:
        return found, Place(ELSEWHERE, True)
    return found, None if endpoint is None else await _place(endpoint.body.base_url)


def _bucket_url() -> str | None:
    """The address of the bucket store's endpoint: the one set, else the provider's own."""
    if not store_is_bucket():
        return None
    return env_optional_str(STORAGE_ENDPOINT_VAR) or 'https://s3.amazonaws.com'


async def _sso_place(sign_in: SignInSettings) -> Place | None:
    return (
        await _place(sign_in.oidc_issuer) if sign_in.oidc_enabled and sign_in.oidc_issuer else None
    )


async def _mail_place(session: AsyncSession) -> Place | None:
    """The mail account's host (the email section of the server settings), named; ``None`` while no account is set.
    Mail goes there whether the host is on this network or not: the entry says which."""
    account = smtp_account((await server_settings.read(session)).email)
    return None if account is None else Place(account.host, True)


async def read_facts(session: AsyncSession, project: uuid.UUID, sign_in: SignInSettings) -> Facts:
    found, active = await _active_vlm()
    async with project_tx(session, project):
        values = await library_settings.read_values(session, project)
        accounts = await calendar_repo.list_accounts(session, project)
        mail = await _mail_place(session)
    config = get_curation_config()
    tiles = await _place(
        config.map_tile_url.replace('{z}', '0').replace('{x}', '0').replace('{y}', '0')
    )
    bucket_url = _bucket_url()
    music_url = starter_tracks()[0].url
    return Facts(
        any_vlm_endpoint=found,
        active_vlm=active,
        titles_hosted=values.vlm_titles == HOSTED,
        translation_hosted=values.search_translation == HOSTED,
        calendar_providers=frozenset(a.provider for a in accounts),
        tiles=tiles,
        bucket=None if bucket_url is None else await _place(bucket_url),
        music=await _place(music_url),
        models_offline=env_str('HF_HUB_OFFLINE', '0').strip().lower() in _TRUE,
        sso=await _sso_place(sign_in),
        mail=mail,
    )


async def read_outbound(
    session: AsyncSession, project: uuid.UUID, sign_in: SignInSettings
) -> Outbound:
    """``GET {L}/outbound``."""
    return entries_of(await read_facts(session, project, sign_in))
