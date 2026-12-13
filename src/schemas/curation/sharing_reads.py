"""Wire models of chapter 15 (sharing), the reads: what a recipient, a link visitor or a partner sees of
a share, and the activity of a shared album.

Spec: chapter 15's ``INTERFACE.md`` sections 10 and 11. ``SharedPhoto`` and ``SharedPhotoDetail`` have no
field for text lines, box texts, face boxes, favorites, picks, notes or ratings. A share holds photos and
videos: an item says which (``media_kind``), a video's length, where its viewer asks how to play it, and whether
the burned picture it needs is ready (plan 15 section 4.12). Every picture URL is a field the backend fills under
the share's own prefix; every permission is a served flag. The shared vocabulary, ids and bounds come from
``sharing`` (one copy).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_browse import AlbumSort
from src.schemas.curation.library_organise import (
    IMAGE_ID,
    MAX_SELECTION_IDS,
    CountedPage,
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.library_tidy import EXPORT_ID
from src.schemas.curation.sharing import (
    ACTIVITY_ID,
    ADDED_AT,
    LINK_ID,
    MAX_COMMENT,
    MAX_COMMENT_INPUT,
    MAX_COPY_PHOTOS,
    MAX_GRANTS,
    MAX_TITLE,
    PARTNER_ID,
    SHARE_ID,
    SHARE_ROUTE_PREFIX,
    ActivityKind,
    AuthorKind,
    ShareDetails,
    ShareRole,
)


def _tile_url(kind: str) -> str:
    return f'{SHARE_ROUTE_PREFIX}/photos/{IMAGE_ID}/{kind}'


class LinkView(LibraryResponse):
    """``GET {V}/{link_id}``: what the visitor's page needs to draw itself."""

    model_config = example(
        link_id=LINK_ID,
        title='Portugal 2019',
        shared_by='Sam',
        details='coarse',
        allow_download=True,
        allow_upload=True,
        can_zip=True,
        n_photos=120,
        expires_at='2026-12-31T09:30:00Z',
        guest_name=None,
        upload_files_left=188,
        upload_bytes_left=2_000_000_000,
        sentence='Shared by Sam. This link works until December 31, 2026.',
    )

    link_id: str
    title: str | None
    shared_by: str | None
    details: ShareDetails
    allow_download: bool
    allow_upload: bool
    can_zip: bool
    n_photos: int = Field(ge=0, description='Counted under the same rule as the photo page.')
    expires_at: str
    guest_name: str | None
    upload_files_left: int | None = Field(description='Null when uploads are off.')
    upload_bytes_left: int | None = Field(description='Null when uploads are off.')
    sentence: str


class ShareZip(LibraryResponse):
    """``GET {V}/{link_id}/zip/{export_id}``: a link's zip (the job's reference is a ``JobRefWire``)."""

    model_config = example(
        export_id=EXPORT_ID,
        state='completed',
        state_label='Ready',
        n_photos=120,
        progress_photos=120,
        size_bytes=504_000_000,
        expires_at='2026-12-02T10:00:00Z',
        file_url=f'/curation/s/{LINK_ID}/zip/{EXPORT_ID}/file',
        sentence='The file is kept for 24 hours.',
    )

    export_id: str
    state: str = Field(description='A job status (`src/domain/job_states.py`).')
    state_label: str
    n_photos: int = Field(ge=0)
    progress_photos: int = Field(ge=0)
    size_bytes: int | None = Field(description='Null until the file is written.')
    expires_at: str | None
    file_url: str | None = Field(description='Null until the file is ready and while it lasts.')
    sentence: str


class PartnerMonth(LibraryResponse):
    """Photos of one month of a partner's library, counted under the share's rule."""

    model_config = example(year=2026, month=11, count=312)

    year: int
    month: int = Field(ge=1, le=12)
    count: int = Field(ge=0)


class PartnerLibrary(LibraryResponse):
    """``GET {R}/partners/{partner_id}``: a library shared with me as a partner."""

    model_config = example(
        partner_id=PARTNER_ID,
        title='Sam',
        owner_name='Sam',
        details='coarse',
        allow_download=True,
        n_photos=18_400,
        months=[sample(PartnerMonth)],
        undated=12,
    )

    partner_id: str
    title: str
    owner_name: str
    details: ShareDetails
    allow_download: bool
    n_photos: int = Field(ge=0)
    months: list[PartnerMonth] = Field(description='Newest first; dated photos only.')
    undated: int = Field(
        ge=0, description='Photos with no capture date, listed after the dated ones.'
    )


# --- the shared reads --------------------------------------------------------------------


class AddedBy(LibraryResponse):
    """Who added a photo to a shared album."""

    model_config = example(name='Grandma', kind='guest')

    name: str = Field(description='A display name, a guest name, or "a person who left".')
    kind: AuthorKind


class SharedPerson(LibraryResponse):
    """A person named on a photo: the recipient's own name for a linked person, nothing else."""

    model_config = example(name='Mum')

    name: str


class SharedPhoto(LibraryResponse):
    """One photo or video of a share, as a tile. Every URL is under the share's own prefix and is filled by the
    backend. There is no field for text lines, box texts, face boxes, favorites, picks, notes or ratings."""

    model_config = example(
        image_id=IMAGE_ID,
        width=4032,
        height=3024,
        alt='Photo of June 2, 2019 at 10:15:00 AM in Lisbon',
        thumbnail_url=_tile_url('thumbnail'),
        preview_url=_tile_url('preview'),
        full_url=_tile_url('full'),
        download_url=_tile_url('download'),
        media_kind='photo',
        duration_s=None,
        playback_url=None,
        picture_pending=False,
        taken='2019-06-02T10:15:00',
        added_by=sample(AddedBy),
        can_remove=False,
    )

    image_id: str
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    alt: str = Field(
        description='The picture in words: its date and town as the share lets them be told.'
    )
    thumbnail_url: str
    preview_url: str
    full_url: str
    download_url: str | None = Field(
        description="Null when the share allows no download; a video's is under `videos/`."
    )
    media_kind: Literal['photo', 'video']
    duration_s: float | None = Field(description="A video's length in seconds; null for a photo.")
    playback_url: str | None = Field(
        description='Where a viewer asks how to play a video (`SharedVideoPlayback`); null for a photo.'
    )
    picture_pending: bool = Field(
        description='True while the burned picture a redaction needs (the thumbnail, preview or full picture, a '
        "video's poster) is not ready: draw the placeholder, ask the list again later. The picture routes "
        'answer 409 for it.'
    )
    taken: str | None = Field(
        description='Null under the `strip` choice, and for an undated photo.'
    )
    added_by: AddedBy | None = Field(description='Null for a link or a partner share.')
    can_remove: bool = Field(description='Whether the signed-in person may remove this photo.')


class SharedPhotos(CountedPage):
    """A page of a share's photos in the share's own order; the totals are counted under the share's rule."""

    model_config = page_example(photos=[sample(SharedPhoto)])

    photos: list[SharedPhoto]


class SharedPhotoDetail(SharedPhoto):
    """One photo with the details its share's choice allows (INTERFACE section 10). Each optional field
    is filled only when the choice serves it and the photo has it."""

    model_config = example(
        **sample(SharedPhoto),
        place='Lisbon, Portugal',
        position=[38.72, -9.14],
        camera='Canon EOS R6',
        lens='RF24-105mm F4 L IS USM',
        exposure='1/250 s, f/8, ISO 100',
        file_name='IMG_0042.JPG',
        people=[sample(SharedPerson)],
        plate_text=['ABC123'],
        can_download=True,
        can_comment=True,
        liked_by_me=False,
        comment_max_length=MAX_COMMENT,
    )

    place: str | None = Field(
        default=None, description='`keep` the full name, `coarse` town and above.'
    )
    position: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description='[latitude, longitude]; `keep` as stored, `coarse` to 2 decimals.',
    )
    camera: str | None = None
    lens: str | None = None
    exposure: str | None = None
    file_name: str | None = Field(default=None, description='Only under `keep`.')
    people: list[SharedPerson] = Field(
        default_factory=list,
        description='Only for a signed-in recipient: their own names of linked people.',
    )
    plate_text: list[str] = Field(
        default_factory=list,
        description=(
            "The photo's plate text (the readings of its text boxes), only when the share's owner turned "
            'plate text on for this share.'
        ),
    )
    can_download: bool
    can_comment: bool
    liked_by_me: bool = Field(description='Whether the signed-in person likes this photo.')
    comment_max_length: int = Field(ge=1, description='The longest comment the share takes.')


class SharedAlbum(LibraryResponse):
    """An album shared with me (``GET {R}/albums/{share_id}``, and a row of ``SharedWithMe``). Every
    permission is a served flag; the frontend works out none."""

    model_config = example(
        share_id=SHARE_ID,
        title='Portugal 2019',
        description=None,
        owner_name='Sam',
        role='contributor',
        role_label='Contributor',
        cover_url=f'{SHARE_ROUTE_PREFIX}/photos/{IMAGE_ID}/thumbnail',
        photo_count=120,
        sort='position',
        revision=3,
        details='coarse',
        allow_download=True,
        comments_enabled=True,
        can_add=True,
        can_remove_any=False,
        can_edit=False,
        can_comment=True,
        can_leave=True,
        comments_off_sentence=None,
        comment_max_length=MAX_COMMENT,
    )

    share_id: str
    title: str
    description: str | None
    owner_name: str
    role: ShareRole
    role_label: str = Field(description='The served name of `role`.')
    cover_url: str | None = Field(description='A shared photo; never a photo the share leaves out.')
    photo_count: int = Field(ge=0, description='Counted under the same rule as the photo page.')
    sort: AlbumSort
    revision: int
    details: ShareDetails
    allow_download: bool
    comments_enabled: bool
    can_add: bool
    can_remove_any: bool
    can_edit: bool = Field(description='Title, description, cover and order.')
    can_comment: bool
    can_leave: bool
    comments_off_sentence: str | None = Field(
        description='Served when the owner turned comments off; old comments stay visible.'
    )
    comment_max_length: int = Field(ge=1, description='The longest comment the album takes.')


class SharedWithMe(LibraryResponse):
    """``GET {R}``: the albums shared with the signed-in person."""

    model_config = example(albums=[sample(SharedAlbum)], sentence=None)

    albums: list[SharedAlbum] = Field(max_length=MAX_GRANTS)
    sentence: str | None = Field(description='Served when there is nothing shared.')


class SharedPartners(LibraryResponse):
    """``GET {R}/partners``: the libraries shared with the signed-in person as a partner."""

    model_config = example(partners=[sample(PartnerLibrary)], sentence=None)

    partners: list[PartnerLibrary] = Field(max_length=MAX_GRANTS)
    sentence: str | None


class SharedAlbumEdit(LibraryWire):
    """``PATCH {R}/albums/{share_id}`` (an editor): the fields sent change."""

    model_config = example(title='Lisbon', expected_revision=3)

    title: str | None = Field(default=None, min_length=1, max_length=MAX_TITLE)
    description: str | None = None
    cover_image_id: str | None = None
    expected_revision: int = Field(description='The `revision` edited against; 409 on a mismatch.')


class SharedOrder(LibraryWire):
    """``PUT {R}/albums/{share_id}/order`` (an editor)."""

    model_config = example(image_ids=[IMAGE_ID], after_image_id=None, expected_revision=3)

    image_ids: list[str] = Field(min_length=1, max_length=MAX_SELECTION_IDS)
    after_image_id: str | None = Field(
        description='Place them after this photo; null puts them first.'
    )
    expected_revision: int


class SharedRemove(LibraryWire):
    """``DELETE {R}/albums/{share_id}/photos``: takes photos out of the album, never to the trash.
    A contributor may name only photos they added; an editor any."""

    model_config = example(image_ids=[IMAGE_ID])

    image_ids: list[str] = Field(min_length=1, max_length=MAX_SELECTION_IDS)


class SharedCopy(LibraryWire):
    """``POST {R}/albums/{share_id}/copy``: photos of the contributor's own library copied into the
    album's library (a job; photos their own rules keep out are refused and counted)."""

    model_config = example(from_project='holiday', image_ids=[IMAGE_ID])

    from_project: str = Field(description="The contributor's own library.")
    image_ids: list[str] = Field(min_length=1, max_length=MAX_COPY_PHOTOS)


class SharedCopyResult(LibraryResponse):
    """What a finished copy did: the photos added, the ones not added (whatever the reason) and the ones the
    contributor's own library rules kept out."""

    model_config = example(added=3, not_added=1, left_out_by_rules=0, cancelled=False)

    added: int
    not_added: int
    left_out_by_rules: int
    cancelled: bool


class SharedCopyStatus(LibraryResponse):
    """``GET {R}/albums/{share_id}/copy/{job_id}``: one copy, to the contributor who started it."""

    model_config = example(
        id='0b1f3a9e-6f0a-4c1b-9a53-2d6a1d4c7e10',
        status='completed',
        done=4,
        total=4,
        result={'added': 3, 'not_added': 1, 'left_out_by_rules': 0, 'cancelled': False},
        message='3 photos added. 1 photo not added.',
        error_code=None,
    )

    id: str
    status: Literal[
        'queued',
        'running',
        'paused',
        'cancelling',
        'completed',
        'completed_with_errors',
        'failed',
        'cancelled',
        'interrupted',
    ]
    done: int | None = Field(description='Photos handled so far; null before the job reports.')
    total: int | None
    result: SharedCopyResult | None = Field(description='Null until the copy ends.')
    message: str | None = Field(
        description='The sentence to show when the copy ended; null before.'
    )
    error_code: str | None = Field(
        default=None,
        description="The stable code the job failed with (for example 'handler_error'); null unless it failed.",
    )


# --- activity ----------------------------------------------------------------------------


class CommentCreate(LibraryWire):
    """``POST {R}/albums/{share_id}/activity``: a comment on the album, or on one photo of it."""

    model_config = example(body='What a day!', image_id=IMAGE_ID)

    body: str = Field(
        max_length=MAX_COMMENT_INPUT,
        description=f'The comment; the service refuses what is not 1 to {MAX_COMMENT} characters after NFC.',
    )
    image_id: str | None = Field(default=None, description='Null comments on the album.')


class LikeCreate(LibraryWire):
    """``POST {R}/albums/{share_id}/activity``: a like on one photo; a second answers the first."""

    model_config = example(image_id=IMAGE_ID)

    image_id: str


class ShareActivityItem(LibraryResponse):
    """One line of an album's activity. ``photos_added`` lines are made at read time from who added
    what, grouped by author and day, and have no ``activity_id``."""

    model_config = example(
        activity_id=ACTIVITY_ID,
        kind='comment',
        author=sample(AddedBy),
        body='What a day!',
        image_id=IMAGE_ID,
        thumbnail_url=_tile_url('thumbnail'),
        n_photos=None,
        sentence='Grandma commented',
        created_at=ADDED_AT,
        can_delete=True,
    )

    activity_id: str | None
    kind: ActivityKind
    author: AddedBy
    body: str | None = Field(description='A comment, as the plain text it was written in.')
    image_id: str | None
    thumbnail_url: str | None = Field(description="The photo's tile under the share's prefix.")
    n_photos: int | None = Field(ge=0, description='For `photos_added`.')
    sentence: str = Field(description='The line to show: who did what, in served words.')
    created_at: str
    can_delete: bool


class ShareActivity(LibraryResponse):
    """``GET {R}/albums/{share_id}/activity``: a keyset page, newest first."""

    model_config = example(
        items=[sample(ShareActivityItem)],
        next_cursor=None,
        comments_enabled=True,
        comments_off_sentence=None,
        comment_max_length=MAX_COMMENT,
    )

    items: list[ShareActivityItem]
    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null at the end.'
    )
    comments_enabled: bool = Field(
        description='False: new comments are refused, old ones stay visible.'
    )
    comments_off_sentence: str | None = Field(
        description='Served when `comments_enabled` is false.'
    )
    comment_max_length: int = Field(ge=1, description='The longest comment the album takes.')


WIRE_MODELS = collect_wire_models(__name__, globals())
