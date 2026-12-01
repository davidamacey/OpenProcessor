"""Wire models of the storage page: the space each kind of file takes, per root (chapter 14).

Spec: ``INTERFACE.md`` decision D13 and sections 11 and 12. ``GET {L}/storage`` answers
``StorageUse`` from the statistics snapshot; it never walks a store in the request. Every label,
size and sentence is served (``src/domain/video_words.py``); a bucket root says its free space is
not known to the host. The base classes and example helpers come from ``library_organise`` (one
copy).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import (
    LibraryResponse,
    collect_wire_models,
    example,
    sample,
)


StorageKind = Literal[
    'photos',
    'videos',
    'live_clips',
    'thumbnails',
    'storyboards',
    'prepared_videos',
    'renders',
    'exports',
]
StorageRootKind = Literal['local', 'bucket']

MAX_BARS_PER_ROOT = 16
MAX_ROOTS = 20


class StorageBar(LibraryResponse):
    """The bytes one kind of file takes on one root."""

    model_config = example(
        kind='videos',
        label='Videos',
        size_bytes=48_200_000_000,
        size_words='48.2 GB',
        share=0.31,
    )

    kind: StorageKind
    label: str = Field(description='The served name of the kind.')
    size_bytes: int = Field(ge=0)
    size_words: str = Field(description='`size_bytes` as served words, e.g. `48.2 GB`.')
    share: float = Field(ge=0, le=1, description="Of the root's used bytes.")


class StorageRoot(LibraryResponse):
    """One place files live (a folder of this server or a bucket) and what is on it."""

    model_config = example(
        root_id='store',
        label='/mnt/photos',
        kind='local',
        kind_words='A folder on this server',
        bars=[sample(StorageBar)],
        used_bytes=155_000_000_000,
        used_words='155 GB',
        free_bytes=840_000_000_000,
        free_words='840 GB free',
    )

    root_id: str = Field(description='A stable name of the root within this library.')
    label: str
    kind: StorageRootKind
    kind_words: str = Field(description='The served words for `kind`.')
    bars: list[StorageBar] = Field(max_length=MAX_BARS_PER_ROOT, description='Largest first.')
    used_bytes: int = Field(ge=0)
    used_words: str
    free_bytes: int | None = Field(
        ge=0, description='Null for a bucket, and for a session that may not see host space.'
    )
    free_words: str = Field(
        description='The served sentence: the free space or why it is not shown.'
    )


class StorageUse(LibraryResponse):
    """``GET {L}/storage``."""

    model_config = example(roots=[sample(StorageRoot)], snapshot_at='2026-12-01T03:10:00Z', note='')

    roots: list[StorageRoot] = Field(max_length=MAX_ROOTS)
    snapshot_at: str | None = Field(description='UTC time the snapshot was taken; null before one.')
    note: str = Field(description='The served sentence when there is no snapshot yet; else empty.')


WIRE_MODELS = collect_wire_models(__name__, globals())
