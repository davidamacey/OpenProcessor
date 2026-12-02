"""Albums shared with the person, as the phone feed carries them (chapter 17, INTERFACE sections 0 and 8).

A shared row carries only what chapter 15's ``SharedAlbum`` and ``SharedPhoto`` carry under the share's
``details`` choice: never a text line, a face box, a favourite flag, a pick, a note or a person's name. A
field a choice withholds is null, never a placeholder. The rows are read-only on the phone; they are filled
by chapter 15's read path, not by the owner's phone view. ``SharedAlbumSet`` is the snapshot sent first on
every stream: the app drops every shared album, member and cached file whose ``share_id`` is not in it
(that is how unsharing, leaving, a revoked grant, a removed group member and a disabled person are heard).

Lines of these rows are in ``phone`` (the feed's union lists every line type once).
"""

from __future__ import annotations

from typing import Final, Literal

from pydantic import Field

from src.schemas.curation.library_browse import AlbumSort
from src.schemas.curation.library_organise import ALBUM_ID, IMAGE_ID, collect_wire_models
from src.schemas.curation.wire_base import LibraryResponse, example


SharedDetails = Literal['keep', 'coarse', 'drop', 'strip']
MAX_SHARED_ALBUMS: Final = 10_000
SHARE_ID = '0d7f4b9a-6c3e-4a1b-9e58-2b6a8c1d4f70'


class SharedAlbumRow(LibraryResponse):
    """One album of another library that the person may read now."""

    model_config = example(
        share_id=SHARE_ID,
        album_id=ALBUM_ID,
        name='Trip to Lisbon',
        cover_image_id=IMAGE_ID,
        count=212,
        sort='taken_asc',
        shared_by='Ana',
        details='coarse',
        allow_download=True,
        updated='2026-11-30T09:14:02Z',
    )

    share_id: str = Field(description='The share; the shared picture routes take it.')
    album_id: str
    name: str
    cover_image_id: str | None
    count: int = Field(ge=0, description='Photos of the album that are shared now.')
    sort: AlbumSort
    shared_by: str | None = Field(description="The sharer's name as the share shows it; else null.")
    details: SharedDetails = Field(
        description="The share's details choice; fixes which fields are set."
    )
    allow_download: bool = Field(description='False: the app offers no download of an original.')
    updated: str = Field(description='When the row last changed on the server (UTC).')


class SharedAlbumMemberRow(LibraryResponse):
    """A photo of a shared album, with the fields of the share's details choice and no others."""

    model_config = example(
        share_id=SHARE_ID,
        album_id=ALBUM_ID,
        image_id=IMAGE_ID,
        position=3.0,
        aspect=1.5,
        thumbhash='YJqGPQw7sFlslqhFafSE+Q6oJ1h2iHB2Rw==',
        taken_local='2019-06-14T18:22:05',
        taken_utc='2019-06-14T17:22:05Z',
        place='Lisbon, Portugal',
        file_name=None,
        alt='Photo of June 14, 2019 in Lisbon',
    )

    share_id: str
    album_id: str
    image_id: str
    position: float = Field(description='The order of a manual album; the app sorts by it.')
    aspect: float = Field(description='Width over height after rotation.')
    thumbhash: str | None
    taken_local: str | None = Field(description='Null for `strip`.')
    taken_utc: str | None = Field(description='Null for `strip`, or when the zone is not known.')
    place: str | None = Field(
        description='Served place name: null for `drop` and `strip`, town and above for `coarse`.'
    )
    file_name: str | None = Field(description='Set only for `keep`.')
    alt: str = Field(description='Served alt text of the fields the choice allows.')


class SharedAlbumGone(LibraryResponse):
    """A shared album the phone must drop, with its members and cached files."""

    model_config = example(share_id=SHARE_ID, album_id=ALBUM_ID)

    share_id: str
    album_id: str


class SharedAlbumMemberGone(LibraryResponse):
    """A photo the phone must take out of a shared album: unshared, hidden, archived, trashed or blocked."""

    model_config = example(share_id=SHARE_ID, album_id=ALBUM_ID, image_id=IMAGE_ID)

    share_id: str
    album_id: str
    image_id: str


class SharedAlbumSet(LibraryResponse):
    """Every shared album the person may read now: the snapshot the app keeps its shared albums to."""

    model_config = example(share_ids=[SHARE_ID])

    share_ids: list[str] = Field(max_length=MAX_SHARED_ALBUMS)


WIRE_MODELS = collect_wire_models(__name__, globals())
