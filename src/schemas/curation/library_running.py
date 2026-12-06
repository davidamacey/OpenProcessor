"""Wire models of chapter 9's running-the-server screens: the health report, the queues and the
stages that can run, the statistics snapshot and what leaves this host.

Spec: chapter 9's ``INTERFACE.md`` sections 6 to 8. Ids are wire ids, never integer keys; every
label, finding sentence, outbound entry and refusal is a served ``str``; sizes are bytes as
integers. A paged list (the findings) is a ``CountedPage``; a closed, bounded registry (the
queues, the outbound entries) is a plain answer. The base classes and the example helpers come
from ``library_organise`` (one copy). Every model is new; the routes come in later lanes.

Pydantic v2 models, one example each (``json_schema_extra``), exported to
``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from src.schemas.curation.library_organise import (
    IMAGE_ID,
    CountedPage,
    LibraryResponse,
    LibraryWire,
    PageQuery,
    collect_wire_models,
    example,
    page_example,
    sample,
)


FindingKind = Literal[
    'unknown_file', 'missing_original', 'checksum_mismatch', 'orphan_derived', 'root_unmounted'
]
FindingState = Literal['open', 'dismissed', 'resolved']
StageScope = Literal['missing', 'all']
OutboundState = Literal['on', 'off', 'not_configured']
OutboundScope = Literal['library', 'deployment']

FINDING_ID = '4a6c8e02-1b3d-4f57-9a8c-3d5f7b9d1e78'


# --- health report ----------------------------------------------------------------------


class HealthQuery(PageQuery):
    """``GET {L}/health_report``: the page query and whether the closed findings are listed too."""

    model_config = example(cursor=None, limit=50, closed=False)

    closed: bool = Field(
        default=False,
        description='False: the open findings. True: every finding, the dismissed and resolved ones too.',
    )


class HealthFinding(LibraryResponse):
    """One thing the nightly check found. The check only reports; it never repairs."""

    model_config = example(
        finding_id=FINDING_ID,
        kind='missing_original',
        kind_label='Originals that are missing',
        state='open',
        sentence='The original of IMG_0042.JPG is not on your folder any more.',
        image_id=IMAGE_ID,
        path='Trips/2019/IMG_0042.JPG',
        refusal=None,
        found_at='2026-11-27T02:10:00Z',
        closed_at=None,
    )

    finding_id: str = Field(description='Opaque; pass it back to dismiss or show again.')
    kind: FindingKind
    kind_label: str = Field(description='The section title of the kind, in words.')
    state: FindingState = Field(
        description='`dismissed` is a person hiding it; `resolved` is a later run seeing it fixed.'
    )
    sentence: str
    image_id: str | None = Field(description='The photo concerned; null for a file with none.')
    path: str | None
    refusal: str | None = Field(
        description='The refusal word of a video the library could not take in (`video_unreadable`); null for any other finding.'
    )
    found_at: str
    closed_at: str | None = Field(description='When it was dismissed or resolved.')


class HealthDismissRequest(LibraryWire):
    """``POST {L}/health_report/{finding_id}/dismiss``: hide the finding, or show it again (the undo)."""

    model_config = example(dismissed=True)

    dismissed: bool = Field(description='True hides the finding; false shows it again.')


class HealthReport(CountedPage):
    """``GET {L}/health_report``: open findings, or the closed ones behind "show all"."""

    model_config = page_example(
        findings=[sample(HealthFinding)],
        last_run_at='2026-11-27T02:00:00Z',
        stopped_at_limit=False,
        checked_share_30d=0.62,
        sentence='Last night 1 problem was found.',
    )

    findings: list[HealthFinding]
    last_run_at: str | None = Field(description='Null before the first run.')
    stopped_at_limit: bool = Field(description='The last run ran out of its time limit.')
    checked_share_30d: float = Field(
        ge=0, le=1, description='The share of photos whose checksum was checked in 30 days.'
    )
    sentence: str


# --- queues and stages ------------------------------------------------------------------


class GpuHold(LibraryResponse):
    """Why a queue is held by the GPU sequencer: the server holds the queues whose jobs call the GPU models
    while a training, test or bake-off run uses the card."""

    model_config = example(
        since='2026-12-06T15:04:05+00:00', reason='Paused while training uses the GPU.'
    )

    since: str | None = Field(
        description='When the sequencer started holding the queue (ISO 8601); null when unknown.'
    )
    reason: str = Field(description='The sentence to show, in plain words.')


class QueueState(LibraryResponse):
    """One work queue: held or running, and this library's jobs in it by state."""

    model_config = example(
        queue='library',
        label='Library work',
        paused=False,
        counts={'queued': 3, 'running': 1, 'failed': 0},
        gpu_hold=None,
    )

    queue: str = Field(description='The queue name the pause and resume routes take.')
    label: str
    paused: bool = Field(description='Held for every library on this server.')
    counts: dict[str, int] = Field(description='Jobs of this library in the queue, by job status.')
    gpu_hold: GpuHold | None = Field(
        description="Set while the GPU sequencer holds this queue (apart from a person's pause); null otherwise."
    )


class QueueStage(LibraryResponse):
    """A library stage that can run again, and the job kind it starts."""

    model_config = example(
        stage='places',
        label='Places',
        job_kind='library_places',
        scopes=['missing', 'all'],
        n_missing=120,
        n_all=48_000,
    )

    stage: str
    label: str
    job_kind: str
    scopes: list[StageScope] = Field(description='`all` is offered only where the kind takes it.')
    n_missing: int = Field(ge=0, description='The count `scope=missing` would run on.')
    n_all: int = Field(
        ge=0,
        description='The count `scope=all` would run on; confirm it. 0 where `all` is not offered.',
    )


class VideoBacklog(LibraryResponse):
    """How far the analysis of this library's videos has got, for the jobs page."""

    model_config = example(
        videos_done=1240,
        videos_total=9800,
        eta_s=21600,
        words='1,240 of 9,800 videos, about 6 hours left',
    )

    videos_done: int = Field(ge=0)
    videos_total: int = Field(ge=0)
    eta_s: int | None = Field(
        ge=0, description='Seconds left at the recent rate; null while no rate is known.'
    )
    words: str = Field(description='The served backlog line the page shows.')

    @model_validator(mode='after')
    def _done_is_part_of_total(self) -> Self:
        if self.videos_done > self.videos_total:
            raise ValueError('videos_done is above videos_total')
        return self


class Queues(LibraryResponse):
    """``GET {L}/queues`` (also the answer of pause, resume and clear failed)."""

    model_config = example(
        queues=[sample(QueueState)],
        stages=[sample(QueueStage)],
        count_labels={
            'queued': 'Waiting',
            'running': 'Running',
            'paused': 'Paused',
            'failed': 'Failed',
        },
        sentence='Pausing a queue holds it for every library on this server.',
        video_backlog=sample(VideoBacklog),
    )

    queues: list[QueueState]
    stages: list[QueueStage]
    count_labels: dict[str, str] = Field(
        description="The word for each key of a queue's `counts`; the screen shows these, never its own."
    )
    sentence: str
    video_backlog: VideoBacklog | None = Field(
        default=None,
        description='The video analysis backlog; null when there are no videos to analyze.',
    )


class ClearFailedRequest(LibraryWire):
    """``POST {L}/queues/{queue}/clear_failed``: removes this library's failed jobs of the queue. The count is
    the one the page showed; a different count now answers 409 ``confirm_mismatch``."""

    model_config = example(confirm_count=2)

    confirm_count: int = Field(ge=0)


class StageRunRequest(LibraryWire):
    """``POST {L}/stages/{stage}/run``: answers a job reference. ``all`` needs the count served."""

    model_config = example(scope='all', confirm_count=48_000)

    scope: StageScope
    confirm_count: int | None = Field(default=None, ge=0)

    @model_validator(mode='after')
    def _all_is_confirmed(self) -> Self:
        if self.scope == 'all' and self.confirm_count is None:
            raise ValueError('scope all needs confirm_count')
        return self


# --- statistics -------------------------------------------------------------------------


class StatisticsDay(LibraryResponse):
    """Photos added on one day."""

    model_config = example(day='2026-11-27', photos=42)

    day: str = Field(pattern=r'^\d{4}-\d{2}-\d{2}$', description='A date, no time.')
    photos: int = Field(ge=0)


class LibraryStatistics(LibraryResponse):
    """``GET {L}/statistics``: the last snapshot, with its time. Before the first one, every
    figure is 0 and ``computed_at`` is null."""

    model_config = example(
        computed_at='2026-11-27T03:00:00Z',
        n_photos=48_000,
        n_videos=310,
        n_live_photos=900,
        n_raw_pairs=1_200,
        bytes_uploaded=120_000_000_000,
        bytes_on_folders=410_000_000_000,
        bytes_videos=88_000_000_000,
        photos_by_year={'2018': 9_000, '2019': 12_000},
        days=[sample(StatisticsDay)],
        sentence='Computed last night.',
    )

    computed_at: str | None
    n_photos: int = Field(ge=0)
    n_videos: int = Field(ge=0)
    n_live_photos: int = Field(ge=0)
    n_raw_pairs: int = Field(ge=0)
    bytes_uploaded: int = Field(ge=0, description='Originals stored by the product.')
    bytes_on_folders: int = Field(ge=0, description='Originals read from watched folders.')
    bytes_videos: int = Field(ge=0)
    photos_by_year: dict[str, int] = Field(description='Photos per capture year.')
    days: list[StatisticsDay] = Field(description='Photos added per day, up to 365 days.')
    sentence: str


# --- what leaves this host --------------------------------------------------------------


class OutboundEntry(LibraryResponse):
    """One place the product can send data off this host."""

    model_config = example(
        entry_id='map_tiles',
        label='Map tiles',
        sends='The area of the map you look at, to the tile server.',
        state='off',
        state_label='Off',
        scope='deployment',
        scope_label='The whole server',
        setting='OP_MAP_TILE_URL',
        where_to_change='Set in the server settings file.',
    )

    entry_id: str
    label: str
    sends: str = Field(description='Served: what is sent.')
    state: OutboundState
    state_label: str = Field(description='Served: the state in words.')
    scope: OutboundScope
    scope_label: str = Field(description='Served: whether it is this library or the whole server.')
    setting: str = Field(description='The setting that turns it on.')
    where_to_change: str


class Outbound(LibraryResponse):
    """``GET {L}/outbound``."""

    model_config = example(
        entries=[sample(OutboundEntry)], sentence='Nothing else leaves this host.'
    )

    entries: list[OutboundEntry]
    sentence: str


WIRE_MODELS = collect_wire_models(__name__, globals())
