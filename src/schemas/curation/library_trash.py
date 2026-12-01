"""Wire models of the library's trash: its page, the photo, video and track tiles, the move of media,
and emptying it. The base classes, example helpers and the photo tile come from ``library_organise``
(one copy); ``TrashRequest`` stays there because an album's add and remove take it too.
``WIRE_MODELS`` is every model of the file; the exporter writes them into
``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from src.schemas.curation.library_organise import (
    ALBUM_ID,
    IMAGE_ID,
    MAX_SELECTION_IDS,
    CountedPage,
    LibraryResponse,
    LibraryWire,
    PhotoTile,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.wire_base import examples


class TrashTile(PhotoTile):
    model_config = example(**sample(PhotoTile), trashed_at='2026-11-01T10:00:00', days_left=12)

    trashed_at: str
    days_left: int


class TrashVideoTile(LibraryResponse):
    """A video in the trash: the file's name (never its storage key) and the days it has left."""

    model_config = example(
        video_id=IMAGE_ID,
        file_name='IMG_0042.MOV',
        start_utc='2026-05-01T09:30:00',
        duration_s=12.5,
        trashed_at='2026-11-01T10:00:00',
        days_left=12,
    )

    video_id: str
    file_name: str
    start_utc: str | None
    duration_s: float | None
    trashed_at: str
    days_left: int


class TrashTrackTile(LibraryResponse):
    """A GPX track in the trash."""

    model_config = example(
        track_id=IMAGE_ID,
        file_name='walk.gpx',
        start_utc='2026-05-01T09:30:00',
        n_points=1200,
        trashed_at='2026-11-01T10:00:00',
        days_left=12,
    )

    track_id: str
    file_name: str
    start_utc: str | None
    n_points: int
    trashed_at: str
    days_left: int


class MediaTrashRequest(LibraryWire):
    """``POST {L}/videos/trash`` and ``/restore``, ``POST {L}/tracks/trash`` and ``/restore``."""

    model_config = example(ids=[IMAGE_ID], dry_run=False)

    ids: list[str] = Field(min_length=1, max_length=MAX_SELECTION_IDS)
    dry_run: bool = False


class MediaTrashResponse(LibraryResponse):
    """What a move changed (or, on a dry run, would change); the operation to undo it by."""

    model_config = example(n_changed=2, dry_run=False, op_id=ALBUM_ID)

    n_changed: int = Field(
        description='Rows moved; an id of another project or an unknown id is skipped.'
    )
    dry_run: bool
    op_id: str | None = Field(
        description='The recorded operation (undo it by id); null on a dry run.'
    )


class TrashPage(CountedPage):
    model_config = page_example(
        photos=[sample(TrashTile)],
        videos=[],
        tracks=[],
        n_videos=0,
        n_tracks=0,
        retention_days=30,
    )

    photos: list[TrashTile]
    videos: list[TrashVideoTile] = Field(
        default_factory=list, description='Filled for `kind=video`.'
    )
    tracks: list[TrashTrackTile] = Field(
        default_factory=list, description='Filled for `kind=track`.'
    )
    n_videos: int = Field(
        default=0, description='Trashed videos (the tab counts), capped at 10,001.'
    )
    n_tracks: int = Field(default=0, description='Trashed GPS tracks, capped at 10,001.')
    retention_days: int


class KeptProject(LibraryResponse):
    """A project whose trained model still uses copies of erased photos."""

    model_config = example(project='cars', n_photos=3)

    project: str
    n_photos: int


class KeptForModels(LibraryResponse):
    """Copies kept because a trained model used them; the backend writes the sentence."""

    model_config = examples(
        {'n_photos': 0, 'projects': [], 'sentence': ''},
        {
            'n_photos': 5,
            'projects': [
                {'project': 'cars', 'n_photos': 3},
                {'project': 'vans', 'n_photos': 2},
            ],
            'sentence': '5 photos stay as training data of the models of cars and vans.',
        },
    )

    n_photos: int
    projects: list[KeptProject]
    sentence: str = Field(description='The served sentence; empty when nothing is kept.')


class TrashEmptyRequest(LibraryWire):
    model_config = example(dry_run=True, confirm_count=None)

    dry_run: bool = False
    confirm_count: int | None = Field(
        default=None, ge=0, description='The count the person saw; required unless a dry run.'
    )

    @model_validator(mode='after')
    def _confirmed(self) -> Self:
        if not self.dry_run and self.confirm_count is None:
            raise ValueError('confirm_count is required unless dry_run')
        return self


class TrashEmptyJobResult(LibraryResponse):
    """The ``result`` of the empty-trash job."""

    model_config = example(
        n_photos=12,
        n_items=20,
        n_faces=9,
        n_videos=1,
        n_tracks=2,
        n_track_points=2400,
        kept_for_models=sample(KeptForModels),
    )

    n_photos: int
    n_items: int
    n_faces: int
    n_videos: int = 0
    n_tracks: int = 0
    n_track_points: int = 0
    kept_for_models: KeptForModels


class TrashEmptyResponse(LibraryResponse):
    """``POST {L}/trash/empty``: the dry-run counts, or the job that does it."""

    model_config = example(
        dry_run=True,
        n_photos=12,
        n_items=20,
        n_faces=9,
        n_videos=1,
        n_tracks=2,
        n_track_points=2400,
        n_quarantine=3,
        kept_for_models=sample(KeptForModels, 1),
        job_id=None,
    )

    dry_run: bool
    n_photos: int
    n_items: int
    n_faces: int
    n_videos: int = 0
    n_tracks: int = 0
    n_track_points: int = 0
    n_quarantine: int = Field(
        default=0,
        description='Folder originals emptying the trash moves into quarantine instead of leaving '
        'them where they are (they are never deleted); 0 with the library setting `quarantine` off.',
    )
    kept_for_models: KeptForModels
    job_id: str | None = Field(description='Null on a dry run.')


WIRE_MODELS = collect_wire_models(__name__, globals())
