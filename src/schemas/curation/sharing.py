"""Wire models of chapter 15 (sharing): shared albums and their grants, public links, partner sharing,
shared people and the choices and vocabulary every sharing model reads. The account side (groups, email,
remote access) is ``sharing_account`` and what a recipient, visitor or partner reads is ``sharing_reads``.

Spec: chapter 15's ``INTERFACE.md`` sections 10 and 11. Ids are wire ids, never integer keys; every
label, help text, sentence, role name and limit a screen shows is a served field (the words come from
``src/domain/share_words.py``), so the frontend fixes none of them. Picture URLs are fields the backend
fills, under the share's own prefix, never under the owner's ``/images`` routes; the frontend builds
none. A link key appears once, as the address in ``ShareLinkCreated.url`` and in the request
``LinkOpen.key``; no other model has a field that holds one.

What a share never serves is absent from the models, not null: ``SharedPhoto`` and ``SharedPhotoDetail``
have no field for text lines, box texts, face boxes, favorites, picks, notes or ratings.

The base classes, the page type and the example helpers come from ``library_organise`` (one copy).
Pydantic v2, one example each (``json_schema_extra``), exported to ``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from src.schemas.curation.library_organise import (
    ALBUM_ID,
    IMAGE_ID,
    MAX_PAGE,
    PERSON_ID,
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.wire_base import StoredText


ShareRole = Literal['viewer', 'contributor', 'editor']
ShareDetails = Literal['keep', 'coarse', 'drop', 'strip']
LinkTarget = Literal['album', 'photos']
LinkState = Literal['active', 'expired', 'revoked']
PublicUrlState = Literal['missing', 'this_device_only', 'https']
NotSharedKind = Literal['not_shown', 'kept_out', 'unprocessed']
PersonLinkState = Literal['proposed', 'accepted', 'refused']
ActivityKind = Literal['comment', 'like', 'photos_added']
AuthorKind = Literal['owner', 'person', 'guest', 'left']
NotificationKind = Literal['album_shared', 'photos_added', 'comment_added', 'partner_added']
RemoteCheckId = Literal[
    'api_port_loopback',
    'public_url',
    'public_url_scheme',
    'https',
    'mail_account',
    'links_beyond_home',
]
RemoteCheckState = Literal['ok', 'warning', 'problem', 'unknown']

MAX_GRANTS = 500
MAX_GROUP_MEMBERS = 200
MAX_LINK_PHOTOS = 2_000
MAX_COMMENT = 2_000
MAX_COMMENT_INPUT = 4 * MAX_COMMENT
"""Raw code points the wire accepts for a comment, against abuse only: the 1 to ``MAX_COMMENT`` rule is the service's
(``clean_comment``), counted after NFC, so a decomposed text that normalizes within it is not refused here."""
MAX_GUEST_NAME = 40
MAX_GROUP_NAME = 80
MAX_TITLE = 200
MAX_PASSWORD = 128
MAX_PICKS = 20
MAX_COPY_PHOTOS = 2_000
MAX_EXPIRY_DAYS = 365
LINK_UPLOAD_FILES_MAX = 2_000
LINK_UPLOAD_BYTES_MAX = 20 * 1024**3
SLUG_MIN = 8
SLUG_MAX = 64
SLUG_PATTERN = r'^[a-z0-9][a-z0-9-]{6,62}[a-z0-9]$'
"""A custom address: 8 to 64 characters, lower case letters, digits and hyphens, not starting or
ending with a hyphen (the check of ``share_links``)."""

SHARE_ID = '7c1e9a40-3b52-4d68-9e07-5a2f8b1c4d30'
GRANT_ID = '2f8a6c14-9d3b-4e57-8a01-6b4c0d7e9f21'
LINK_ID = 'c4d9e2b7-1a65-4f30-b8e2-3d7a5c9f0b14'
PARTNER_ID = 'e6a3b8d1-4c27-4590-a1f6-9b2d4e7c3a85'
GROUP_ID = '5b0d7f23-8e14-4c96-93a7-1c6e8a2d4f50'
USER_ID = '9a2c4e61-7b38-4d05-b6f1-0e3a5c7d9b42'
ACTIVITY_ID = 'a1d5c8f3-6e29-4b74-8c30-7f2b9d1e4a63'
ADDED_AT = '2026-12-01T09:30:00Z'
SAMPLE_PHRASE = 'an example passphrase'

SHARE_ROUTE_PREFIX = '/curation/shared/albums/' + SHARE_ID
"""The share's own picture prefix in the examples; the real one is built by the backend."""


# --- the choices a dialog offers ---------------------------------------------------------


class RoleChoice(LibraryResponse):
    """One role of a shared album, with its served name and what it lets a person do."""

    model_config = example(
        value='contributor',
        label='Contributor',
        help='Can see the album, comment, add photos and remove the photos they added.',
    )

    value: ShareRole
    label: str
    help: str


class DetailsChoice(LibraryResponse):
    """One choice of what a visitor learns about a photo, with whether the library's location policy
    allows it (a refused choice is served with the reason, never left out of the list)."""

    model_config = example(
        value='coarse',
        label='Blur the place',
        help='Date and time, the town and above, and the camera. The position is rounded.',
        allowed=True,
        reason=None,
        default=False,
    )

    value: ShareDetails
    label: str
    help: str
    allowed: bool
    reason: str | None = Field(description='Served when `allowed` is false.')
    default: bool = Field(description='The choice a form preselects.')


class ExpiryChoice(LibraryResponse):
    """One expiry a link may take."""

    model_config = example(days=30, label='30 days', default=True)

    days: int = Field(ge=1, le=MAX_EXPIRY_DAYS)
    label: str
    default: bool


class ShareLimits(LibraryResponse):
    """Every bound a share form shows, served so the frontend holds none."""

    model_config = example(
        grants_max=MAX_GRANTS,
        group_members_max=MAX_GROUP_MEMBERS,
        link_photos_max=MAX_LINK_PHOTOS,
        slug_min=SLUG_MIN,
        slug_max=SLUG_MAX,
        comment_max=MAX_COMMENT,
        guest_name_max=MAX_GUEST_NAME,
        group_name_max=MAX_GROUP_NAME,
        upload_files_default=200,
        upload_files_max=LINK_UPLOAD_FILES_MAX,
        upload_bytes_default=2 * 1024**3,
        upload_bytes_max=LINK_UPLOAD_BYTES_MAX,
    )

    grants_max: int
    group_members_max: int
    link_photos_max: int
    slug_min: int
    slug_max: int
    comment_max: int
    guest_name_max: int
    group_name_max: int
    upload_files_default: int
    upload_files_max: int
    upload_bytes_default: int
    upload_bytes_max: int


class ShareChoices(LibraryResponse):
    """``GET {L}/shares/choices``: what the share dialog offers in this library."""

    model_config = example(
        roles=[sample(RoleChoice)],
        details=[sample(DetailsChoice)],
        expiries=[sample(ExpiryChoice)],
        limits=sample(ShareLimits),
        public_url='https://photos.example.org',
        public_url_state='https',
        public_url_sentence=None,
    )

    roles: list[RoleChoice]
    details: list[DetailsChoice]
    expiries: list[ExpiryChoice]
    limits: ShareLimits
    public_url: str | None = Field(description='The address links are built from; null when unset.')
    public_url_state: PublicUrlState
    public_url_sentence: str | None = Field(
        description='Served: says that a link works on this computer only, or that no address is set.'
    )


# --- shared albums: settings and grants --------------------------------------------------


class AlbumShareSettings(LibraryWire):
    """``PUT {L}/albums/{album_id}/share``: what every person of the album share is allowed."""

    model_config = example(
        details='coarse', allow_download=True, comments_enabled=True, include_plate_text=False
    )

    details: ShareDetails
    allow_download: bool
    comments_enabled: bool
    include_plate_text: bool = Field(
        default=False,
        description='Show the plate text of the shared photos. Off by default: a share leaves plate text out unless its owner turns this on.',
    )


class Grant(LibraryResponse):
    """One person or one group an album is shared with."""

    model_config = example(
        grant_id=GRANT_ID,
        user_id=USER_ID,
        group_id=None,
        name='Sam',
        role='contributor',
        n_members=None,
        created_at=ADDED_AT,
    )

    grant_id: str
    user_id: str | None = Field(description='Set for a person, null for a group.')
    group_id: str | None = Field(description='Set for a group, null for a person.')
    name: str = Field(description="The person's display name or the group's name.")
    role: ShareRole
    n_members: int | None = Field(description='Members of a group; null for a person.')
    created_at: str


class GrantCreate(LibraryWire):
    """``POST {L}/albums/{album_id}/share/grants``: a person or a group, never both."""

    model_config = example(user_id=USER_ID, role='viewer')

    user_id: str | None = None
    group_id: str | None = None
    role: ShareRole = 'viewer'

    @model_validator(mode='after')
    def _one_grantee(self) -> Self:
        if (self.user_id is None) == (self.group_id is None):
            raise ValueError('name exactly one of user_id and group_id')
        return self


class GrantEdit(LibraryWire):
    """``PATCH {L}/albums/{album_id}/share/grants/{grant_id}``."""

    model_config = example(role='editor')

    role: ShareRole


class NotSharedReason(LibraryResponse):
    """Photos of the album a share leaves out, by one reason."""

    model_config = example(
        kind='not_shown',
        label='Hidden, archived or in the trash',
        count=9,
    )

    kind: NotSharedKind
    label: str
    count: int = Field(ge=0)


class NotShared(LibraryResponse):
    """What an album share leaves out, so the owner is not surprised. Counted in a budget."""

    model_config = example(
        reasons=[sample(NotSharedReason)],
        total=9,
        unknown=False,
        sentence='9 photos are not shared: hidden, archived or in the trash.',
    )

    reasons: list[NotSharedReason]
    total: int = Field(ge=0)
    unknown: bool = Field(description='The count timed out; `total` means nothing.')
    sentence: str


class AlbumShare(LibraryResponse):
    """``GET {L}/albums/{album_id}/share``: the share of an album (an unshared album is served with
    its default settings and no grants). The album's links come from ``GET {L}/shares/links``."""

    model_config = example(
        album_id=ALBUM_ID,
        shared=True,
        share_id=SHARE_ID,
        settings={
            'details': 'coarse',
            'allow_download': True,
            'comments_enabled': True,
            'include_plate_text': False,
        },
        grants=[sample(Grant)],
        not_shared=sample(NotShared),
    )

    album_id: str
    shared: bool
    share_id: str | None
    settings: AlbumShareSettings
    grants: list[Grant] = Field(max_length=MAX_GRANTS)
    not_shared: NotShared


# --- public links ------------------------------------------------------------------------


class LinkCreate(LibraryWire):
    """``POST {L}/shares/links``: a link to an album or to a chosen set of photos."""

    model_config = example(
        target='album',
        album_id=ALBUM_ID,
        image_ids=None,
        title='Portugal 2019',
        password=SAMPLE_PHRASE,
        slug=None,
        expires_in_days=30,
        details='coarse',
        allow_download=True,
        allow_upload=False,
        upload_max_files=None,
        upload_max_bytes=None,
        include_plate_text=False,
    )

    target: LinkTarget
    album_id: str | None = Field(default=None, description='Set for an `album` link.')
    image_ids: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_LINK_PHOTOS,
        description='Set for a `photos` link.',
    )
    title: StoredText | None = Field(default=None, min_length=1, max_length=MAX_TITLE)
    password: str | None = Field(default=None, min_length=1, max_length=MAX_PASSWORD)
    slug: str | None = Field(
        default=None,
        pattern=SLUG_PATTERN,
        description='A custom address; needs a password (422 `share_slug_needs_password`).',
    )
    expires_in_days: int = Field(default=30, ge=1, le=MAX_EXPIRY_DAYS)
    details: ShareDetails
    allow_download: bool = True
    include_plate_text: bool = Field(
        default=False,
        description='Show the plate text of the shared photos. Off by default: a share leaves plate text out unless its owner turns this on.',
    )
    allow_upload: bool = Field(default=False, description='Only for an `album` link.')
    upload_max_files: int | None = Field(
        default=None, ge=1, le=LINK_UPLOAD_FILES_MAX, description='Null takes the served default.'
    )
    upload_max_bytes: int | None = Field(
        default=None, ge=1, le=LINK_UPLOAD_BYTES_MAX, description='Null takes the served default.'
    )

    @model_validator(mode='after')
    def _target_fits(self) -> Self:
        if self.target == 'album':
            if self.album_id is None or self.image_ids is not None:
                raise ValueError('an album link names album_id and no image_ids')
        elif self.image_ids is None or self.album_id is not None or self.allow_upload:
            raise ValueError('a photos link names image_ids, no album_id and takes no uploads')
        return self


class LinkEdit(LibraryWire):
    """``PATCH {L}/shares/links/{link_id}``: only the fields sent change."""

    model_config = example(expires_in_days=7, allow_download=False)

    title: StoredText | None = Field(default=None, min_length=1, max_length=MAX_TITLE)
    password: str | None = Field(
        default=None, min_length=1, max_length=MAX_PASSWORD, description='Set or change it.'
    )
    remove_password: bool = Field(
        default=False, description='Remove the password (a custom address cannot lose it).'
    )
    expires_in_days: int | None = Field(
        default=None, ge=1, le=MAX_EXPIRY_DAYS, description='Days from now.'
    )
    details: ShareDetails | None = None
    allow_download: bool | None = None
    include_plate_text: bool | None = None
    allow_upload: bool | None = None
    upload_max_files: int | None = Field(default=None, ge=1, le=LINK_UPLOAD_FILES_MAX)
    upload_max_bytes: int | None = Field(default=None, ge=1, le=LINK_UPLOAD_BYTES_MAX)

    @model_validator(mode='after')
    def _something_changes(self) -> Self:
        if not self.model_fields_set:
            raise ValueError('send at least one field to change')
        if self.remove_password and self.password is not None:
            raise ValueError('set a password or remove it, not both')
        return self


class ShareLink(LibraryResponse):
    """One link as the owner sees it. It never carries the key: the key is shown once, in
    ``ShareLinkCreated``."""

    model_config = example(
        link_id=LINK_ID,
        target='album',
        album_id=ALBUM_ID,
        album_title='Portugal 2019',
        title='Portugal 2019',
        state='active',
        has_password=True,
        slug=None,
        expires_at='2026-12-31T09:30:00Z',
        details='coarse',
        allow_download=True,
        allow_upload=True,
        include_plate_text=False,
        upload_max_files=200,
        upload_max_bytes=2 * 1024**3,
        uploaded_files=12,
        uploaded_bytes=48_000_000,
        n_photos=120,
        created_at=ADDED_AT,
        last_opened_at='2026-12-02T18:00:00Z',
    )

    link_id: str
    target: LinkTarget
    album_id: str | None
    album_title: str | None
    title: str | None
    state: LinkState
    has_password: bool
    slug: str | None = Field(description='The custom address; not a secret, so it is served.')
    expires_at: str
    details: ShareDetails
    allow_download: bool
    include_plate_text: bool
    allow_upload: bool
    upload_max_files: int | None = Field(description='Null when uploads are off.')
    upload_max_bytes: int | None = Field(description='Null when uploads are off.')
    uploaded_files: int = Field(ge=0)
    uploaded_bytes: int = Field(ge=0)
    n_photos: int | None = Field(
        ge=0, description='Photos the link serves now; null while counting.'
    )
    created_at: str
    last_opened_at: str | None


class ShareLinks(LibraryResponse):
    """``GET {L}/shares/links``: a keyset page, newest first."""

    model_config = example(links=[sample(ShareLink)], next_cursor=None)

    links: list[ShareLink]
    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null at the end.'
    )


class ShareLinkCreated(LibraryResponse):
    """The answer to create and rotate: the address, once. Only the key's hash is stored, so the
    address cannot be shown again."""

    model_config = example(
        link=sample(ShareLink),
        url='https://photos.example.org/s/#example-link-key-0000000000000000000000000',
        warning=None,
        sentence='Copy this address now. It will not be shown again; make a new address if you lose it.',
    )

    link: ShareLink
    url: str = Field(description='The only field of any model that holds a link key.')
    warning: str | None = Field(
        description='Served: `share_this_device_only` when the address works on this computer only.'
    )
    sentence: str


class LinkGate(LibraryResponse):
    """``POST {V}/open`` and ``POST {V}/{link_id}/password``: where the visitor stands."""

    model_config = example(link_id=LINK_ID, needs_password=True, title=None)

    link_id: str
    needs_password: bool
    title: str | None = Field(description='Served only once the link is open.')


class LinkOpen(LibraryWire):
    """``POST {V}/open``: the key taken from the address fragment, or a custom address. Sent in a body,
    never in a path or query, so no log holds it."""

    model_config = example(key='example-link-key-0000000000000000000000000')

    key: str | None = Field(default=None, min_length=1, max_length=128)
    slug: str | None = Field(default=None, pattern=SLUG_PATTERN)

    @model_validator(mode='after')
    def _one_of(self) -> Self:
        if (self.key is None) == (self.slug is None):
            raise ValueError('send exactly one of key and slug')
        return self


class LinkPassword(LibraryWire):
    """``POST {V}/{link_id}/password``."""

    model_config = example(password=SAMPLE_PHRASE)

    password: str = Field(min_length=1, max_length=MAX_PASSWORD)


class GuestName(LibraryWire):
    """``PUT {V}/{link_id}/me``: the name a guest's uploads are shown under."""

    model_config = example(name='Grandma')

    name: str = Field(min_length=1, max_length=MAX_GUEST_NAME)


class UploadGuest(LibraryResponse):
    """The photos one guest name added through a link."""

    model_config = example(guest_name='Grandma', n_photos=12, last_at='2026-12-02T18:00:00Z')

    guest_name: str | None = Field(description='Null for photos sent with no name.')
    n_photos: int = Field(ge=0)
    last_at: str


class LinkUploads(LibraryResponse):
    """``GET {L}/shares/links/{link_id}/uploads``: what guests added through a link."""

    model_config = example(
        link_id=LINK_ID,
        uploaded_files=12,
        uploaded_bytes=48_000_000,
        upload_max_files=200,
        upload_max_bytes=2 * 1024**3,
        guests=[sample(UploadGuest)],
        sentence='12 photos were added through this link.',
    )

    link_id: str
    uploaded_files: int = Field(ge=0)
    uploaded_bytes: int = Field(ge=0)
    upload_max_files: int | None
    upload_max_bytes: int | None
    guests: list[UploadGuest] = Field(max_length=MAX_PAGE)
    sentence: str


# --- partner sharing ---------------------------------------------------------------------


class PartnerCreate(LibraryWire):
    """``POST {L}/partners``: a read-only view of this library for one person."""

    model_config = example(
        user_id=USER_ID, details='coarse', allow_download=True, include_plate_text=False
    )

    user_id: str
    details: ShareDetails
    allow_download: bool = True
    include_plate_text: bool = Field(
        default=False,
        description='Show the plate text of the shared photos. Off by default: a share leaves plate text out unless its owner turns this on.',
    )


class PartnerEdit(LibraryWire):
    """``PATCH {L}/partners/{partner_id}``: only the fields sent change."""

    model_config = example(allow_download=False)

    details: ShareDetails | None = None
    allow_download: bool | None = None
    include_plate_text: bool | None = None

    @model_validator(mode='after')
    def _something_changes(self) -> Self:
        if not self.model_fields_set:
            raise ValueError('send at least one field to change')
        return self


class PartnerShare(LibraryResponse):
    """One partner of a library, as the owner sees it."""

    model_config = example(
        partner_id=PARTNER_ID,
        user_id=USER_ID,
        display_name='Alex',
        details='coarse',
        allow_download=True,
        include_plate_text=False,
        created_at=ADDED_AT,
    )

    partner_id: str
    user_id: str
    display_name: str
    details: ShareDetails
    allow_download: bool
    include_plate_text: bool
    created_at: str


class PartnerShares(LibraryResponse):
    """``GET {L}/partners``."""

    model_config = example(partners=[sample(PartnerShare)])

    partners: list[PartnerShare] = Field(max_length=MAX_GRANTS)


# --- shared people -----------------------------------------------------------------------


class PersonLink(LibraryResponse):
    """A person of my library that may be the same as one of a library shared with me. It carries the
    state, my own person and a picture from the share; never a score, a name or id of the other
    library's person, or a face box."""

    model_config = example(
        link_id=LINK_ID,
        state='proposed',
        person_id=PERSON_ID,
        person_name='Mum',
        owner_name='Sam',
        crop_url=f'{SHARE_ROUTE_PREFIX}/photos/{IMAGE_ID}/thumbnail',
        active=False,
        created_at=ADDED_AT,
        decided_at=None,
    )

    link_id: str
    state: PersonLinkState
    person_id: str = Field(description="The recipient's own person.")
    person_name: str | None = Field(description="The recipient's own name for that person.")
    owner_name: str = Field(description='Whose library the proposal comes from.')
    crop_url: str = Field(
        description="A picture of a photo the share shows, under the share's own prefix."
    )
    active: bool = Field(
        description='Accepted, the other person is not opted out and is under no rule: names are shared.'
    )
    created_at: str
    decided_at: str | None


class PersonLinks(LibraryResponse):
    """``GET {L}/people/{person_id}/links``."""

    model_config = example(links=[sample(PersonLink)], sentence=None)

    links: list[PersonLink] = Field(max_length=MAX_PAGE)
    sentence: str | None = Field(
        description='Served: why there is nothing to propose (another face space, no share).'
    )


class ShareOptout(LibraryWire):
    """``PUT {L}/people/{person_id}/share_optout``: a person never proposed and never named in a share."""

    model_config = example(never_share=True)

    never_share: bool


WIRE_MODELS = collect_wire_models(__name__, globals())
