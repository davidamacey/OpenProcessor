"""What can leave this host: the one registry the source tree is tested against.

Every place the product can send data off the host is an :class:`OutboundSpec`: what is sent, where, the
setting that turns it on and the modules that build the client for it. ``tests/domain/test_outbound_registry.py``
parses ``src/`` with :mod:`ast` and fails for a module that constructs an HTTP, S3, Google or CalDAV client and is
named neither by a spec nor by :data:`INTERNAL`, so a call off the host cannot be added without this page saying so.
:data:`INTERNAL` lists the calls that stay inside the compose network, each with its reason.

The states and words are served (``GET {L}/outbound``); the frontend holds none of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal


State = Literal['on', 'off', 'not_configured']
Scope = Literal['library', 'deployment']

STATE_LABELS: Final[dict[str, str]] = {
    'on': 'On',
    'off': 'Off',
    'not_configured': 'Not set up',
}
SCOPE_LABELS: Final[dict[str, str]] = {
    'library': 'This library',
    'deployment': 'The whole server',
}
NOTHING_SENT: Final = 'Nothing is sent away from this host.'
SOME_SENT: Final = '{n} of these send data away from this host now.'
ELSEWHERE: Final = 'the destination you set'
"""Said where a destination cannot be named (an unreadable address)."""

CLIENT_CALLS: Final[frozenset[str]] = frozenset(
    {
        *(
            f'httpx.{n}'
            for n in [
                'Client',
                'AsyncClient',
                'get',
                'post',
                'put',
                'patch',
                'delete',
                'head',
                'options',
                'request',
                'stream',
                'HTTPTransport',
                'AsyncHTTPTransport',
            ]
        ),
        *(
            f'requests.{n}'
            for n in [
                'Session',
                'get',
                'post',
                'put',
                'patch',
                'delete',
                'head',
                'options',
                'request',
            ]
        ),
        'urllib.request.urlopen',
        'urllib.request.build_opener',
        'aiohttp.ClientSession',
        'boto3.client',
        'boto3.resource',
        'boto3.Session',
        'boto3.session.Session',
        'caldav.DAVClient',
        'caldav.davclient.DAVClient',
        'google.auth.transport.requests.AuthorizedSession',
        'google.auth.transport.requests.Request',
        'google.oauth2.id_token.verify_oauth2_token',
        'authlib.integrations.httpx_client.AsyncOAuth2Client',
        'smtplib.SMTP',
        'smtplib.SMTP_SSL',
    }
)
"""The calls that open a connection: what the registry test looks for in every module."""


@dataclass(frozen=True)
class OutboundSpec:
    entry_id: str
    label: str
    sends: str
    """What is sent; ``{where}`` is filled with the destination when it is known."""
    scope: Scope
    setting: str
    where_to_change: str
    modules: tuple[str, ...] = ()
    """The modules that construct the client (empty: the browser or a container sends, not this code)."""


OUTBOUND: Final[tuple[OutboundSpec, ...]] = (
    OutboundSpec(
        'vlm_images',
        'Picture labelling model',
        'Crops of your photos, to {where}.',
        'library',
        'The active model endpoint of this library',
        'Settings, Models: pick a model that runs on this host, or switch the model off.',
        ('src.services.labeling.vlm_client',),
    ),
    OutboundSpec(
        'hosted_titles',
        'Memory titles from a hosted model',
        'A few facts about a memory (dates, place, how many people, event and scene words), as text only, to {where}. '
        'No picture, no name and no calendar text.',
        'library',
        'vlm_titles',
        'Settings, Memories: set titles to "off".',
    ),
    OutboundSpec(
        'hosted_search_translation',
        'Search words translated by a hosted model',
        'The words a search leaves after its chips, as text only, to {where}, when the search is in another language. '
        'No picture; a name, place or date the search recognised is not sent.',
        'library',
        'search_translation',
        'Settings, Search: set translation to "local" or "off".',
    ),
    OutboundSpec(
        'hosted_questions',
        'Typed questions put to a hosted model',
        'A typed question, as text only with names and places replaced, to {where}. No picture.',
        'library',
        'questions',
        'Settings, Search: set questions to "local" or "off".',
    ),
    OutboundSpec(
        'calendar_google',
        'Google Calendar',
        'A sign-in and a request for the entries of the calendars you switched on, to {where}.',
        'library',
        'A connected Google account',
        'Settings, Calendar: disconnect the account.',
        ('src.services.library.calendar.google_api',),
    ),
    OutboundSpec(
        'calendar_caldav',
        'CalDAV calendar',
        'A sign-in and a request for the entries of the calendars you switched on, to {where}.',
        'library',
        'A connected CalDAV account',
        'Settings, Calendar: disconnect the account.',
        ('src.services.library.calendar.caldav',),
    ),
    OutboundSpec(
        'calendar_ics_url',
        'Calendar from a web address',
        'A request for the calendar file at the address you gave, to {where}.',
        'library',
        'A calendar added by web address',
        'Settings, Calendar: remove the calendar.',
        ('src.services.library.calendar.ics_fetch',),
    ),
    OutboundSpec(
        'sso_provider',
        'Single sign-on provider',
        'The sign-in of a person who presses the single sign-on button, from this server to {where}: a request '
        'for its public settings and keys, and the code the person was given. No photo and no library data.',
        'deployment',
        'OP_OIDC_ISSUER',
        'Ask the person who runs this server to remove the single sign-on provider.',
        ('src.services.accounts.oidc_provider',),
    ),
    OutboundSpec(
        'share_email',
        'Email notifications',
        "Short emails to the people you share with, from this server through {where}: the sender's display name, an "
        "album's title, a count and a link. No picture, no file name, no place and no comment text.",
        'deployment',
        'OP_SMTP_HOST',
        'Ask the person who runs this server to remove its mail account; no email is sent then.',
        ('src.services.sharing.email.send',),
    ),
    OutboundSpec(
        'map_tiles',
        'Map tiles',
        'The area of the map you look at, from your browser to {where}.',
        'deployment',
        'OP_MAP_TILE_URL',
        'Ask the person who runs this server to point the map at a tile server on your network.',
    ),
    OutboundSpec(
        'object_store',
        'Photo storage in a bucket',
        'Your original photos and their copies, to {where}.',
        'deployment',
        'OP_STORAGE_URL',
        'Ask the person who runs this server to keep photos in a folder on this host instead.',
        ('src.clients.s3_client',),
    ),
    OutboundSpec(
        'starter_music',
        'Starter music',
        'A request for a public-domain music file, to {where}, the first time you choose a starter track for a video.',
        'deployment',
        'none: only a starter track you choose',
        'Choose a music file of your own: nothing is fetched then.',
        ('src.services.library.render.music',),
    ),
    OutboundSpec(
        'points_download',
        'Places of interest download',
        'A request for the places-of-interest file, from this server to {where}, only when you start the download. '
        'Nothing about your photos is sent.',
        'deployment',
        'none: only when you start the download',
        'Settings, Places: do not start the download; the places stay as they are.',
        ('src.utils.http_download',),
    ),
    OutboundSpec(
        'model_downloads',
        'Model downloads',
        'A request for a model file, from the model containers to {where}.',
        'deployment',
        'HF_HUB_OFFLINE',
        'Ask the person who runs this server to switch model downloads off once the models are on disk.',
    ),
)


@dataclass(frozen=True)
class InternalCall:
    module: str
    reason: str


_COMPOSE = 'talks to a service of this compose stack, never to a public host'
INTERNAL: Final[tuple[InternalCall, ...]] = (
    InternalCall(
        'src.clients.opentranscribe',
        "the person's own OpenTranscribe server, which must be on this server or their own network (any other "
        'address is refused before a request): only the sound of a video is sent, and only after a library turns '
        'on transcripts',
    ),
    InternalCall('src.clients.photo_path', f'the photo-path server (op-api): {_COMPOSE}'),
    InternalCall('src.routers.curation.models', f'Triton model control: {_COMPOSE}'),
    InternalCall('src.services.curation.bulk_ingest.sender', 'this API itself, by its own address'),
    InternalCall('src.services.detection.segmenter_health', f'the segmenter: {_COMPOSE}'),
    InternalCall('src.services.detection.segmenter_http', f'the segmenter: {_COMPOSE}'),
    InternalCall('src.services.models.triton_control', f'Triton: {_COMPOSE}'),
    InternalCall('src.services.periodic.serving_inventory', f'Triton: {_COMPOSE}'),
    InternalCall('src.services.projects.mlflow_cleanup', f'MLflow: {_COMPOSE}'),
    InternalCall('src.services.resource_links', f'the probes of the stack services: {_COMPOSE}'),
    InternalCall('src.services.training.run_retention', f'MLflow: {_COMPOSE}'),
    InternalCall('src.services.training.triton_http', f'Triton: {_COMPOSE}'),
    InternalCall('src.services.training.triton_reload', f'Triton: {_COMPOSE}'),
)


def named_modules() -> frozenset[str]:
    """Every module the registry accounts for, outbound or internal."""
    return frozenset(m for spec in OUTBOUND for m in spec.modules) | frozenset(
        c.module for c in INTERNAL
    )
