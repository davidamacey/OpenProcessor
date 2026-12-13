"""Wire models of chapter 16, the phone app's server side: the change feed, the devices, the backup
checks, the device connect and the hand-off to the front.

Spec: chapter 16's ``INTERFACE.md`` sections 5, 9, 10 and 11. Ids are wire ids, never integer keys, and
every status word and refusal sentence is a served ``str``. The base classes, the example helpers and the
tile's field types come from ``library_organise`` (one copy). Every model is new; the routes that fill
them come in later lanes.

``SyncLine`` is a tagged union on ``type`` (https://docs.pydantic.dev/latest/concepts/unions/#discriminated-unions):
a line that carries no known ``type`` is refused, never guessed. The union is not a class, so
``contracts/json/phone_lines.json`` carries its schema.

Chapter 17 changes the photo line to ``photo.v2`` (the row gains ``hdr_kind``; ``photo.v1`` is gone), and adds
the shared-album lines and the hint models.
The hint payloads and ``PhotoHint`` are in ``phone_hints``, the title drafts in ``phone_titles`` and the
shared rows in ``phone_shared`` (this file would pass the size cap otherwise).

``AdoptRequest`` and ``AdoptAnswer`` are the internal hand-off to the front's ``adopt_upload``; they use the
front's own names (``project_key``, ``landing_key``, as ``UploadedRequest`` does), are never served to a client
and are not part of ``WIRE_MODELS``.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from src.domain import phone_words
from src.schemas.curation.library_browse import AlbumSort
from src.schemas.curation.library_organise import (
    ALBUM_ID,
    IMAGE_ID,
    Badge,
    CountedPage,
    LibraryResponse,
    LibraryWire,
    Pick,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.phone_hints import HintPayload, LabelsHintPayload, check_hint
from src.schemas.curation.phone_shared import (
    SharedAlbumGone,
    SharedAlbumMemberGone,
    SharedAlbumMemberRow,
    SharedAlbumRow,
    SharedAlbumSet,
)


FeedKind = Literal[
    'photo.v2',
    'album.v1',
    'album_member.v1',
    'shared_album.v1',
    'shared_album_member.v1',
]
Media = Literal['photo', 'video', 'live']
Platform = Literal['ios', 'android']
BackupPresence = Literal['present', 'absent']
VerifyResult = Literal['kept', 'missing', 'different', 'not_stored']
ResetReason = Literal['requested', 'ahead', 'pruned', 'kind_changed']

UUID_PATTERN = r'^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$'
ACK_PATTERN = r'^[a-z_]+\.v[0-9]+:[0-9]+:[0-9]+:[0-9]+$'

DeviceId = Annotated[str, StringConstraints(pattern=UUID_PATTERN)]
Ack = Annotated[
    str,
    StringConstraints(pattern=ACK_PATTERN, max_length=100),
    Field(
        description='`<kind>:<xid>:<key1>:<key2>`: the position after this line, as the feed sends it.'
    ),
]
LocalRef = Annotated[str, StringConstraints(min_length=1, max_length=200)]
Sha256Hex = Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{64}$')]
SettingValue = bool | int | Annotated[str, StringConstraints(max_length=100)]

MAX_FEED_KINDS = 8
MAX_ACKS = 8
MAX_CHECK_ITEMS = 1_000
MAX_VERIFY_ITEMS = 500
MAX_DEVICE_NAME = 80
MAX_HINTS_PER_BATCH = 200
MAX_DEVICE_SETTINGS = 32
MAX_LAST_ERROR = 500
PASS_STALE_AFTER_S = 600
MAX_PASS_TOTAL = 1_000_000
"""The most resources one pass counts: a bound on what a phone may report, well above a library's size."""
DEVICE_ID = '6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f'
SHA256_HEX = 'b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9'
CHALLENGE = 'E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM'
VERIFIER = 'dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk'
PHOTO_ACK = 'photo.v2:7330213:1882:0'


# --- the feed ---------------------------------------------------------------------------


class SyncStreamRequest(LibraryWire):
    """``POST {L}/phone/sync/stream``: answers one ``SyncLine`` per line (``application/jsonl``)."""

    model_config = example(
        device_id=DEVICE_ID, kinds=['photo.v2', 'album.v1', 'album_member.v1'], reset=False
    )

    device_id: DeviceId
    kinds: list[str] = Field(
        min_length=1,
        max_length=MAX_FEED_KINDS,
        description='In the order the app wants them. A kind the server does not serve (`PhoneConfig.feed_kinds`) '
        'is refused 422 `sync_type_unknown`.',
    )
    reset: bool = Field(
        default=False, description='Start from the beginning: the answer is a reset line.'
    )


class PhotoRow(LibraryResponse):
    """One photo of the phone's view: the fields of a library tile that a phone shows, so the tile and the
    row mean the same (``PhotoTile`` in ``library_organise``)."""

    model_config = example(
        image_id=IMAGE_ID,
        aspect=1.5,
        thumbhash='YtgJVZCDh4ePiIh3eFiHiYRwCYh3',
        taken_local='2019-06-14T18:22:05',
        taken_utc='2019-06-14T17:22:05Z',
        favourite=False,
        in_timeline=True,
        media='photo',
        duration_s=None,
        stack_id=None,
        stack_pick='none',
        badges=['location', 'raw'],
        alt='Photo of June 14, 2019 at 6:22:05 PM in Lisbon',
        hdr_kind='gain_map',
        content_etag='3f9a1c04d2b7',
        updated='2026-11-30T09:14:02Z',
    )

    image_id: str
    aspect: float = Field(description='Width over height after rotation.')
    thumbhash: str | None = Field(description='Base64 ThumbHash placeholder; null until made.')
    taken_local: str | None
    taken_utc: str | None = Field(
        description='The instant in UTC when the zone is known; else null.'
    )
    favourite: bool
    in_timeline: bool = Field(
        description='False for an archived photo: it is kept but not in the timeline.'
    )
    media: Media = Field(description='`live` is a photo with its motion clip.')
    duration_s: float | None = Field(description='Seconds of a video or a motion clip; else null.')
    stack_id: str | None = Field(description='The stack the photo is in; null if none.')
    stack_pick: Pick
    badges: list[Badge]
    alt: str = Field(description='Served alt text: date and place.')
    hdr_kind: phone_words.HdrKind | None = Field(
        description='`none`, or how the file carries HDR; null until the file has been read.'
    )
    content_etag: str | None = Field(
        default=None,
        description='An opaque entity tag of the photo content: when it differs from the one the app '
        'holds, the pictures are new and the app downloads the files again.',
    )
    updated: str = Field(description='When the row last changed on the server (UTC).')


class AlbumRow(LibraryResponse):
    """One album of the phone's view."""

    model_config = example(
        album_id=ALBUM_ID,
        name='Trip to Lisbon',
        cover_image_id=IMAGE_ID,
        count=212,
        sort='taken_asc',
        updated='2026-11-30T09:14:02Z',
    )

    album_id: str
    name: str
    cover_image_id: str | None
    count: int = Field(ge=0, description='Photos of the album the phone can see.')
    sort: AlbumSort
    updated: str = Field(description='When the row last changed on the server (UTC).')


class AlbumMemberRow(LibraryResponse):
    """A photo's place in an album."""

    model_config = example(album_id=ALBUM_ID, image_id=IMAGE_ID, position=3.0)

    album_id: str
    image_id: str
    position: float = Field(description='The order in a manual album; the app sorts by it.')


class PhotoGone(LibraryResponse):
    """A photo the phone must drop: erased, trashed, hidden or withheld by a rule."""

    model_config = example(image_id=IMAGE_ID)

    image_id: str


class AlbumGone(LibraryResponse):
    """An album the phone must drop."""

    model_config = example(album_id=ALBUM_ID)

    album_id: str


class AlbumMemberGone(LibraryResponse):
    """A photo the phone must take out of an album."""

    model_config = example(album_id=ALBUM_ID, image_id=IMAGE_ID)

    album_id: str
    image_id: str


class ResetData(LibraryResponse):
    """Why the app must clear its store and start again."""

    model_config = example(reason='pruned')

    reason: ResetReason


class CompleteData(LibraryResponse):
    """The end of a stream: the horizon every kind was read up to, and the ack of each kind at it."""

    model_config = example(
        horizon='7330300',
        acks=['photo.v2:7330300:0:0', 'album.v1:7330300:0:0', 'album_member.v1:7330300:0:0'],
    )

    horizon: str = Field(pattern=r'^[0-9]+$', description='A transaction id, as text.')
    acks: list[Ack] = Field(
        min_length=1,
        max_length=MAX_FEED_KINDS,
        description='One for each requested kind, in order.',
    )


class PhotoV2Line(LibraryResponse):
    """``photo.v2``: a photo of the phone's view, with its ``hdr_kind``."""

    model_config = example(type='photo.v2', data=sample(PhotoRow), ack=PHOTO_ACK)

    type: Literal['photo.v2']
    data: PhotoRow
    ack: Ack


class PhotoV2DeleteLine(LibraryResponse):
    model_config = example(
        type='photo.delete.v2', data=sample(PhotoGone), ack='photo.v2:7330215:1901:0'
    )

    type: Literal['photo.delete.v2']
    data: PhotoGone
    ack: Ack


class SharedAlbumLine(LibraryResponse):
    """An album another library shares with the person (read-only)."""

    model_config = example(
        type='shared_album.v1', data=sample(SharedAlbumRow), ack='shared_album.v1:7330220:44:0'
    )

    type: Literal['shared_album.v1']
    data: SharedAlbumRow
    ack: Ack


class SharedAlbumDeleteLine(LibraryResponse):
    model_config = example(
        type='shared_album.delete.v1',
        data=sample(SharedAlbumGone),
        ack='shared_album.v1:7330221:45:0',
    )

    type: Literal['shared_album.delete.v1']
    data: SharedAlbumGone
    ack: Ack


class SharedAlbumMemberLine(LibraryResponse):
    model_config = example(
        type='shared_album_member.v1',
        data=sample(SharedAlbumMemberRow),
        ack='shared_album_member.v1:7330222:44:1882',
    )

    type: Literal['shared_album_member.v1']
    data: SharedAlbumMemberRow
    ack: Ack


class SharedAlbumMemberDeleteLine(LibraryResponse):
    model_config = example(
        type='shared_album_member.delete.v1',
        data=sample(SharedAlbumMemberGone),
        ack='shared_album_member.v1:7330223:44:1901',
    )

    type: Literal['shared_album_member.delete.v1']
    data: SharedAlbumMemberGone
    ack: Ack


class SharedAlbumSetLine(LibraryResponse):
    """Sent first on every stream that asks for a shared kind: every shared album readable now. The app
    drops any shared album, member and cached file not in it. Like a reset line it carries no ack: it is a
    snapshot, not a position."""

    model_config = example(type='shared_album.set.v1', data=sample(SharedAlbumSet))

    type: Literal['shared_album.set.v1']
    data: SharedAlbumSet


class AlbumLine(LibraryResponse):
    model_config = example(type='album.v1', data=sample(AlbumRow), ack='album.v1:7330220:44:0')

    type: Literal['album.v1']
    data: AlbumRow
    ack: Ack


class AlbumDeleteLine(LibraryResponse):
    model_config = example(
        type='album.delete.v1', data=sample(AlbumGone), ack='album.v1:7330221:45:0'
    )

    type: Literal['album.delete.v1']
    data: AlbumGone
    ack: Ack


class AlbumMemberLine(LibraryResponse):
    model_config = example(
        type='album_member.v1', data=sample(AlbumMemberRow), ack='album_member.v1:7330222:44:1882'
    )

    type: Literal['album_member.v1']
    data: AlbumMemberRow
    ack: Ack


class AlbumMemberDeleteLine(LibraryResponse):
    model_config = example(
        type='album_member.delete.v1',
        data=sample(AlbumMemberGone),
        ack='album_member.v1:7330223:44:1901',
    )

    type: Literal['album_member.delete.v1']
    data: AlbumMemberGone
    ack: Ack


class ResetLine(LibraryResponse):
    """The only line of a stream the app must not continue: it clears its store and asks again. It carries
    no ack, because there is no position to move to."""

    model_config = example(type='sync.reset.v1', data=sample(ResetData))

    type: Literal['sync.reset.v1']
    data: ResetData


class CompleteLine(LibraryResponse):
    """The last line of a stream every kind of which reached the horizon. ``ack`` is the first requested
    kind's, as every line has one; ``data.acks`` has one for each kind."""

    model_config = example(
        type='sync.complete.v1', data=sample(CompleteData), ack='photo.v2:7330300:0:0'
    )

    type: Literal['sync.complete.v1']
    data: CompleteData
    ack: Ack


SyncLine = Annotated[
    AlbumLine
    | AlbumDeleteLine
    | AlbumMemberLine
    | AlbumMemberDeleteLine
    | PhotoV2Line
    | PhotoV2DeleteLine
    | SharedAlbumLine
    | SharedAlbumDeleteLine
    | SharedAlbumMemberLine
    | SharedAlbumMemberDeleteLine
    | SharedAlbumSetLine
    | ResetLine
    | CompleteLine,
    Field(discriminator='type'),
]
"""One line of the feed, told apart by ``type``."""


class SyncAckRequest(LibraryWire):
    """``POST {L}/phone/sync/ack``: the last ack of each kind the app has stored; answers 204."""

    model_config = example(
        device_id=DEVICE_ID, acks=['photo.v2:7330300:0:0', 'album.v1:7330300:0:0']
    )

    device_id: DeviceId
    acks: list[Ack] = Field(min_length=1, max_length=MAX_ACKS)


class SyncResetRequest(LibraryWire):
    """``DELETE {L}/phone/sync/ack``: the app drops its checkpoints of these kinds; answers 204."""

    model_config = example(device_id=DEVICE_ID, kinds=['photo.v2'])

    device_id: DeviceId
    kinds: list[str] = Field(min_length=1, max_length=MAX_FEED_KINDS)


# --- configuration and connect ----------------------------------------------------------


class PhoneConfig(LibraryResponse):
    """``GET {L}/phone/config``: what the app needs after it is connected."""

    model_config = example(
        upload_base_url='https://photos.example.org:4617/phone/v1/uploads/',
        upload_max_bytes=419_430_400,
        check_max_items=MAX_CHECK_ITEMS,
        verify_max_items=MAX_VERIFY_ITEMS,
        feed_kinds=['photo.v2', 'album.v1', 'album_member.v1'],
        page_size=1000,
        cache_cap_default_bytes=2_000_000_000,
        refusals={'photo_withheld': 'This photo is not available to phones.'},
        hints=True,
        title_drafts=True,
    )

    upload_base_url: str = Field(description='Where the app sends uploads; never the request host.')
    upload_max_bytes: int = Field(ge=1)
    check_max_items: int = Field(ge=1)
    verify_max_items: int = Field(ge=1)
    feed_kinds: list[FeedKind]
    page_size: int = Field(ge=1, description='Marks of one kind in a page of the feed.')
    cache_cap_default_bytes: int = Field(
        ge=0, description="The default cap of the phone's picture cache."
    )
    refusals: dict[str, str] = Field(
        description='The served sentence of each refusal code the app shows.'
    )
    hints: bool = Field(
        description='Whether the server keeps what a phone read in its photos (`OP_PHONE_HINTS`); '
        'false: the app reads and sends nothing.'
    )
    title_drafts: bool = Field(
        description='Whether the server takes title drafts from phones (`OP_PHONE_TITLE_DRAFTS`, on by default); '
        'false: the app drafts nothing.'
    )


class LocalCaHelp(LibraryResponse):
    """What a phone needs when this install signs its certificate with its own authority: the address of
    the public certificate and the steps to trust it, in the server's words."""

    model_config = example(
        ca_url='https://photos.example.org/trust/ca.pem',
        title=phone_words.LOCAL_CA_TITLE,
        intro=phone_words.LOCAL_CA_INTRO,
        ios_steps=list(phone_words.LOCAL_CA_IOS_STEPS),
        android_steps=list(phone_words.LOCAL_CA_ANDROID_STEPS),
    )

    ca_url: str = Field(
        description='Where the web app serves the public certificate (never a key).'
    )
    title: str
    intro: str
    ios_steps: list[str]
    android_steps: list[str]


class PhoneConnect(LibraryResponse):
    """``GET {L}/phone/connect``: what the web page draws as a QR code. No credential is in it. The code
    carries ``server_url``, ``library`` and, when set, ``pin``; ``local_ca`` is for the page."""

    model_config = example(
        server_url='https://photos.example.org', library='holiday', local_ca=None, pin=None
    )

    server_url: str
    library: str = Field(description='The library slug.')
    local_ca: LocalCaHelp | None = Field(
        description="Set when the install's certificate is signed by its own authority, which a phone "
        'must trust once (`OP_TLS_LOCAL_CA`); null otherwise.'
    )
    pin: str | None = Field(
        description='The base64 SHA-256 of the public key of the certificate the web app serves '
        '(`OP_TLS_PIN_SHA256`), set while the install uses its own authority: the app that scans the '
        "code trusts exactly this key for this server. Null when the phone's system trusts the "
        'certificate.'
    )


class DeviceConnectRequest(LibraryWire):
    """``POST /curation/account/devices/connect``: asked by the web page after the person signed in and
    confirmed; answers a ``DeviceConnectAnswer``."""

    model_config = example(
        device_name="Anna's iPhone",
        platform='ios',
        challenge=CHALLENGE,
        state='k3j9x',
        project='holiday',
    )

    device_name: str = Field(min_length=1, max_length=MAX_DEVICE_NAME)
    platform: Platform
    challenge: str = Field(
        pattern=r'^[A-Za-z0-9_-]{43}$',
        description="Base64url of the SHA-256 of the app's code verifier (RFC 7636, S256).",
    )
    state: str = Field(
        min_length=1, max_length=128, description="The app's own value, returned as it was."
    )
    project: str = Field(min_length=1, max_length=100, description='The library slug.')


class DeviceConnectAnswer(LibraryResponse):
    """The address the page opens to hand the one-time code to the app (RFC 8252 section 7.1)."""

    model_config = example(
        redirect='io.github.davidamacey.cropwright://connect?code=Xk3v9QzR7mA2pL5tYwB8nC4dFhJ6sUeG&state=k3j9x'
    )

    redirect: str


class DeviceTokenRequest(LibraryWire):
    """``POST /curation/auth/device/token``: the app trades the code and its verifier for a key."""

    model_config = example(code='Xk3v9QzR7mA2pL5tYwB8nC4dFhJ6sUeG', code_verifier=VERIFIER)

    code: str = Field(pattern=r'^[A-Za-z0-9_-]{16,128}$')
    code_verifier: str = Field(
        pattern=r'^[A-Za-z0-9._~-]{43,128}$', description='RFC 7636 section 4.1.'
    )


# --- pairing: approve the phone on the signed-in computer (RFC 8628 shape) ---------------------

PairingState = Literal['open', 'waiting', 'approved', 'denied', 'connected', 'expired']
_PAIRING_CODE = Field(
    pattern=r'^[A-Za-z0-9_-]{16,128}$', description='The code read from the QR code.'
)


class PhonePairingRequest(LibraryWire):
    """``POST /curation/account/devices/pairings``: the library the phone will join (the person's own)."""

    model_config = example(project='holiday')

    project: str = Field(min_length=1, max_length=100, description='The library slug.')


class PhonePairing(LibraryResponse):
    """``GET {L}/phone/pairings/{pairing_id}`` and the verdict routes: where a pairing stands. ``open`` until a
    phone claims it, ``waiting`` for the computer's verdict (the device is named), then ``approved``
    (the phone collects its key), ``connected``, ``denied`` or ``expired``."""

    model_config = example(
        pairing_id='0d9f3c2e-8f4a-4b7e-9a1c-2f6e5d4c3b2a',
        state='waiting',
        device_name="Anna's iPhone",
        platform='ios',
        expires_at='2026-12-06T15:05:00Z',
        poll_after_s=2,
    )

    pairing_id: str
    state: PairingState
    device_name: str | None
    platform: Platform | None
    expires_at: str = Field(description='ISO 8601; the code stops working then.')
    poll_after_s: int = Field(
        description='Seconds the page waits before it reads the pairing again.'
    )


class PhonePairingStarted(PhonePairing):
    """``POST {L}/phone/pairings``: a new pairing and its one-time code, which the page adds to the QR code as
    ``pairing``. The code is shown once and never stored in clear."""

    model_config = example(
        pairing_id='0d9f3c2e-8f4a-4b7e-9a1c-2f6e5d4c3b2a',
        state='open',
        device_name=None,
        platform=None,
        expires_at='2026-12-06T15:05:00Z',
        poll_after_s=2,
        code='Xk3v9QzR7mA2pL5tYwB8nC4dFhJ6sUeG',
    )

    code: str


class DevicePairingCode(LibraryWire):
    """``POST /curation/auth/device/pairing/preview``: the code the phone read."""

    model_config = example(code='Xk3v9QzR7mA2pL5tYwB8nC4dFhJ6sUeG')

    code: str = _PAIRING_CODE


class DevicePairingPreview(LibraryResponse):
    """What the phone shows before it asks to join: whose account and which library."""

    model_config = example(account='Anna', library='Holiday', project='holiday')

    account: str = Field(description="The account's display name, or its email when it has none.")
    library: str = Field(description="The library's display name.")
    project: str = Field(description='The library slug.')


class DevicePairingClaim(LibraryWire):
    """``POST /curation/auth/device/pairing/claim``: the phone asks to join, naming itself and binding its PKCE
    challenge (RFC 7636, S256); the computer then sees the name and approves or turns it away."""

    model_config = example(
        code='Xk3v9QzR7mA2pL5tYwB8nC4dFhJ6sUeG',
        device_name="Anna's iPhone",
        platform='ios',
        challenge=CHALLENGE,
    )

    code: str = _PAIRING_CODE
    device_name: str = Field(min_length=1, max_length=MAX_DEVICE_NAME)
    platform: Platform
    challenge: str = Field(
        pattern=r'^[A-Za-z0-9_-]{43}$',
        description="Base64url of the SHA-256 of the app's code verifier (RFC 7636, S256).",
    )


# --- devices ----------------------------------------------------------------------------


class DeviceReport(LibraryWire):
    """``PUT {L}/phone/devices/{device_id}``: what the app reports after a run and while one runs (its counts
    and its pass: how many uploads are in flight of how many it was asked to send)."""

    model_config = example(
        name="Anna's iPhone",
        platform='ios',
        os_version='18.2',
        app_version='1.0.0',
        backed_up=18_240,
        waiting=12,
        failed=0,
        last_backup_at='2026-11-30T21:40:11Z',
        last_error=None,
        settings={'upload_on_cellular': False, 'include_videos': True},
        in_flight=3,
        pass_total=12,
        pass_state='running',  # nosec B106 - a pass state, not a password
        pass_started_at='2026-11-30T21:39:50Z',
    )

    name: str = Field(min_length=1, max_length=MAX_DEVICE_NAME)
    platform: Platform
    os_version: str = Field(min_length=1, max_length=40)
    app_version: str = Field(min_length=1, max_length=40)
    backed_up: int = Field(ge=0)
    waiting: int = Field(ge=0)
    failed: int = Field(ge=0)
    last_backup_at: str | None = None
    last_error: str | None = Field(default=None, max_length=MAX_LAST_ERROR)
    settings: dict[Annotated[str, StringConstraints(max_length=40)], SettingValue] = Field(
        default_factory=dict,
        max_length=MAX_DEVICE_SETTINGS,
        description='The switches the app reports.',
    )
    in_flight: int = Field(
        default=0,
        ge=0,
        le=MAX_PASS_TOTAL,
        description='Uploads of the running pass that have not finished yet; 0 while no pass runs.',
    )
    pass_total: int = Field(
        default=0,
        ge=0,
        le=MAX_PASS_TOTAL,
        description='The resources the running pass was asked to send, so the page can say "N of M"; 0 while '
        'no pass runs.',
    )
    pass_state: phone_words.PassState = Field(
        default='idle',
        description='`running`, `deferred` (waiting for iOS to let it run) or `idle`.',
    )
    pass_started_at: str | None = Field(
        default=None, description='When the running pass began (ISO date-time with a zone).'
    )

    @model_validator(mode='after')
    def _the_pass_is_one_story(self) -> DeviceReport:
        if self.in_flight > self.pass_total:
            msg = 'in_flight is more than pass_total'
            raise ValueError(msg)
        if self.pass_state == 'idle' and (self.in_flight or self.pass_total):  # nosec B105 - a pass state, not a password
            msg = 'an idle pass has no uploads in flight and no total'
            raise ValueError(msg)
        return self


class PhoneDevice(LibraryResponse):
    """One phone of the library, as the Phones page and the app list it."""

    model_config = example(
        device_id=DEVICE_ID,
        name="Anna's iPhone",
        platform='ios',
        os_version='18.2',
        app_version='1.0.0',
        created_at='2026-11-01T08:00:00Z',
        last_seen_at='2026-11-30T21:40:12Z',
        last_backup_at='2026-11-30T21:40:11Z',
        backed_up=18_240,
        waiting=12,
        failed=0,
        last_error=None,
        settings={'upload_on_cellular': False, 'include_videos': True},
        state=phone_words.DEVICE_STATES[0],
        state_label=phone_words.DEVICE_STATE_WORDS['backed_up'],
        pass_state='running',  # nosec B106 - a pass state, not a password
        in_flight=3,
        pass_total=12,
        pass_started_at='2026-11-30T21:39:50Z',
    )

    device_id: str
    name: str
    platform: Platform
    os_version: str
    app_version: str
    created_at: str
    last_seen_at: str
    last_backup_at: str | None
    backed_up: int = Field(ge=0)
    waiting: int = Field(ge=0)
    failed: int = Field(ge=0)
    last_error: str | None
    settings: dict[str, SettingValue]
    state: phone_words.DeviceState
    state_label: str = Field(description='Served words for the state, e.g. "Not seen for 9 days".')
    pass_state: phone_words.PassState = Field(
        description="The phone's backup pass as it last reported it: `running`, `deferred` (waiting for the "
        'system to let it run) or `idle`. A `running` pass of a phone that has not reported for '
        f'{PASS_STALE_AFTER_S // 60} minutes is served `idle`: nothing shows a pass that stopped.'
    )
    in_flight: int = Field(ge=0, description='Uploads of the running pass not finished yet.')
    pass_total: int = Field(ge=0, description='The resources the running pass was asked to send.')
    pass_started_at: str | None = Field(description='When the running pass began.')


class PhoneScreenWords(LibraryResponse):
    """The sentences the Phones page and its two dialogs show beyond a phone's own state words (the page
    decides none of them)."""

    model_config = example(
        forget_body=phone_words.FORGET_BODY,
        connect_help=phone_words.CONNECT_HELP,
        connect_copy_help=phone_words.CONNECT_COPY_HELP,
    )

    forget_body: str = Field(
        description='What forgetting a phone does, shown in the forget question.'
    )
    connect_help: str = Field(description='The line above the connect code.')
    connect_copy_help: str = Field(description='The line under the code, for typing it in the app.')


class PhoneDevices(CountedPage):
    """``GET {L}/phone/devices``, most recently seen first."""

    model_config = page_example(
        devices=[sample(PhoneDevice)],
        feed_lag_s=0,
        feed_sentence=None,
        words=sample(PhoneScreenWords),
    )

    devices: list[PhoneDevice]
    words: PhoneScreenWords
    feed_lag_s: int = Field(
        ge=0,
        description='Seconds the feed is held back by a transaction left open on the server; 0 when none.',
    )
    feed_sentence: str | None = Field(description='Served when the feed is held back; else null.')


# --- backup -----------------------------------------------------------------------------


class CheckItem(LibraryWire):
    """One asset the phone asks about: its own handle and the id it computed from the file."""

    model_config = example(ref='9d2f6c0a41', image_id=IMAGE_ID)

    ref: LocalRef
    image_id: str


class BackupCheckRequest(LibraryWire):
    """``POST {L}/phone/backup/check``: which of these does the library hold. Planning only."""

    model_config = example(device_id=DEVICE_ID, items=[sample(CheckItem)])

    device_id: DeviceId
    items: list[CheckItem] = Field(min_length=1, max_length=MAX_CHECK_ITEMS)


class CheckResult(LibraryResponse):
    model_config = example(ref='9d2f6c0a41', state='absent')

    ref: str
    state: BackupPresence = Field(
        description='`present` is a plan, never a proof: only verify allows a deletion.'
    )


class BackupCheckAnswer(LibraryResponse):
    model_config = example(items=[sample(CheckResult)])

    items: list[CheckResult]


class VerifyItem(LibraryWire):
    """One asset whose copy the phone wants proved: the SHA-256 of its file."""

    model_config = example(ref='9d2f6c0a41', image_id=IMAGE_ID, sha256=SHA256_HEX)

    ref: LocalRef
    image_id: str
    sha256: Sha256Hex


class VerifyRequest(LibraryWire):
    """``POST {L}/phone/backup/verify``: prove the stored copies before the phone deletes anything."""

    model_config = example(device_id=DEVICE_ID, items=[sample(VerifyItem)])

    device_id: DeviceId
    items: list[VerifyItem] = Field(min_length=1, max_length=MAX_VERIFY_ITEMS)


class VerifyOutcome(LibraryResponse):
    model_config = example(ref='9d2f6c0a41', result='kept')

    ref: str
    result: VerifyResult = Field(
        description='`kept`: held, the same bytes, the file is stored. `missing`: not in the library. '
        '`different`: held under this id with other bytes. `not_stored`: held, but not a copy to rely on: its file is not stored, or the photo is in the trash.'
    )


class VerifyAnswer(LibraryResponse):
    model_config = example(items=[sample(VerifyOutcome)])

    items: list[VerifyOutcome]


# --- hints (chapter 17) ------------------------------------------------------------------


class HintItem(LibraryWire):
    """One reading of one photo by the phone. ``payload`` is the shape of ``kind``: ``text`` lines with
    boxes, ``labels``, or a named score (``quality`` 0 to 1, ``aesthetics`` -1 to 1)."""

    model_config = example(
        image_id=IMAGE_ID,
        kind='labels',
        model='Vision, iOS 26.1',
        payload=sample(LabelsHintPayload),
    )

    image_id: str
    kind: phone_words.HintKind
    model: Annotated[str, StringConstraints(min_length=1, max_length=100)] = Field(
        description='The framework and OS version that made it.'
    )
    payload: HintPayload

    @model_validator(mode='after')
    def _payload_fits_kind(self) -> Self:
        check_hint(self.kind, self.payload)
        return self


class HintBatch(LibraryWire):
    """``POST {L}/phone/hints``: at most 200 hints; photos outside the phone's view are dropped."""

    model_config = example(device_id=DEVICE_ID, items=[sample(HintItem)])

    device_id: DeviceId
    items: list[HintItem] = Field(min_length=1, max_length=MAX_HINTS_PER_BATCH)


class HintBatchAnswer(LibraryResponse):
    model_config = example(
        stored=199, dropped=1, dropped_sentence=phone_words.HINT_WORDS['hint_photo_not_in_view']
    )

    stored: int = Field(ge=0)
    dropped: int = Field(ge=0, description='Hints for photos the phone may not send readings for.')
    dropped_sentence: str | None = Field(description='Served when `dropped` is above 0; else null.')


# --- the hand-off to the front (internal) -----------------------------------------------


class AdoptRequest(BaseModel):
    """The body of the front's ``POST /internal/photo-path/v1/adopt_upload``: move one finished upload
    into the landing folder and read it once."""

    model_config = ConfigDict(
        extra='forbid',
        json_schema_extra={
            'examples': [
                {
                    'project_key': 7,
                    'path': '/data/store/phone-uploads/12-0f3a9c1e',
                    'expect_sha256': SHA256_HEX,
                }
            ]
        },
    )

    project_key: int = Field(ge=1)
    path: str = Field(min_length=1, max_length=1024)
    expect_sha256: Sha256Hex


class AdoptAnswer(BaseModel):
    """What the front found: the landing key of the moved file, both hashes of it and, when its first
    bytes open a video container, the extension the library lists that video under."""

    model_config = ConfigDict(
        extra='forbid',
        json_schema_extra={
            'examples': [
                {
                    'landing_key': 'landing/7/0f3a9c1e5b7d.jpg',
                    'sha256': SHA256_HEX,
                    'imohash': '1c0f5a7b9d2e4f6a8b0c1d3e5f7a9b2c',
                    'size': 3_481_920,
                    'video_extension': None,
                }
            ]
        },
    )

    landing_key: str
    sha256: Sha256Hex
    imohash: str = Field(pattern=r'^[0-9a-f]{32}$')
    size: int = Field(ge=0)
    video_extension: str | None = Field(default=None, pattern=r'^\.[a-z0-9]{1,8}$')
    """``.mp4``, ``.mov`` or ``.3gp`` for a file that opens as a video, ``None`` for anything else: the
    landing name has no extension and a phone sends no file name, so the front names the kind."""


WIRE_MODELS = collect_wire_models(__name__, globals(), bases=frozenset({AdoptRequest, AdoptAnswer}))
