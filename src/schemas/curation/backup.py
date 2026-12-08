"""Wire models of chapter 11's backup screens: the targets, the runs, the restore points, the kept database
and the maintenance state.

Spec: chapter 11's ``INTERFACE.md`` sections 3, 5, 6 and 8. Ids are wire ids (``target_id``, ``run_id``), never
integer keys; every sentence a person reads (``state_message``, ``label``, ``message``, ``confirm_phrase``, the
reasons a run failed) is a served ``str``, never a frontend constant; sizes are bytes as integers; times are
ISO strings. The base classes and the example helpers come from ``library_organise`` (one copy), a job answer
is ``JobRefWire`` (``config_common``). No route is here: the routes come in later lanes, and the numbers they
check live in ``src/domain/backup_policy.py``.

Pydantic v2 models, every field with a default, one example each (``json_schema_extra``), exported to
``contracts/openapi/library_models.json`` and ``contracts/ts/libraryWire.ts``.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from src.domain import backup_policy as policy
from src.schemas.curation.library_organise import (
    CountedPage,
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    page_example,
    sample,
)


BackupTargetKind = Literal['local', 's3', 'rest']
BackupTargetState = Literal[
    'ok',
    'never_run',
    'overdue',
    'failing',
    'target_missing',
    'target_full',
    'wrong_password',
    'not_verified',
]
BackupRunKind = Literal['backup', 'verify', 'prune', 'restore', 'restore_undo', 'restore_discard']
BackupRunStatus = Literal['running', 'succeeded', 'failed', 'partial']
BackupErrorCode = Literal[
    'target_missing',
    'target_full',
    'wrong_password',
    'repository_locked',
    'dump_failed',
    'source_unreadable',
    'verify_mismatch',
    'not_enough_space',
    'pooler_in_path',
    'schema_too_new',
    'backup_queue_paused',
    'restore_running',
    'kept_database_exists',
    'jobs_still_running',
    'backup_interrupted',
]
BackupVerifyMode = Literal['restore', 'check']
"""The two ways a person starts a verify: restore a copy on a scratch server, or read the repository's data.
The schedule's own way, ``auto``, is never accepted from a person."""
BackupAct = Literal['run', 'check', 'runs']
BackupTone = Literal['ok', 'warn', 'bad', 'neutral']
"""How a screen colors a state: served, so the frontend never names a state to pick a color."""
MaintenanceLevel = Literal['off', 'read_only', 'offline']
BucketVersioning = Literal['enabled', 'suspended', 'off', 'unknown']

ScheduleHour = Annotated[int, Field(ge=policy.SCHEDULE_HOUR_MIN, le=policy.SCHEDULE_HOUR_MAX)]
EveryHours = Annotated[int, Field(ge=policy.EVERY_HOURS_MIN, le=policy.EVERY_HOURS_MAX)]
Keep = Annotated[int, Field(ge=policy.KEEP_MIN, le=policy.KEEP_MAX)]
VerifyEveryDays = Annotated[
    int, Field(ge=policy.VERIFY_EVERY_DAYS_MIN, le=policy.VERIFY_EVERY_DAYS_MAX)
]

TARGET_ID = '7c1e5a40-92d3-4b6f-8a1c-5e0d2f9b3a64'
RUN_ID = '2b9f6d18-4c07-4e35-a3d1-8f6e0c7b5d92'


# --- maintenance ------------------------------------------------------------------------


class MaintenanceState(LibraryResponse):
    """``GET /curation/maintenance``: whether the server asks everyone to wait, and why, in words."""

    model_config = example(
        level='read_only',
        reason='restore',
        run_id=RUN_ID,
        step=2,
        steps_total=11,
        label='Restoring your library',
        message='Photos can be looked at but nothing can be changed until the restore is done.',
        since='2026-11-30T03:12:00Z',
    )

    level: MaintenanceLevel = Field(
        default='off',
        description='`read_only` serves reads and refuses writes; `offline` refuses everything but the '
        'health routes and this one.',
    )
    reason: str | None = Field(
        default=None, description='A short code of why (`restore`, `maintenance_unreadable`).'
    )
    run_id: str | None = Field(default=None, description='The restore run that holds the mode.')
    step: int = Field(default=0, ge=0, description='The step of the restore now running.')
    steps_total: int = Field(default=0, ge=0)
    label: str = Field(default='', description='Served title of what is happening.')
    message: str = Field(default='', description='Served sentence for the person who has to wait.')
    since: str | None = Field(default=None, description='When the mode was entered.')


# --- a target's settings ----------------------------------------------------------------


class BackupSchedule(LibraryResponse):
    """When a target is backed up: the hour of the day in its time zone, and the least gap between runs."""

    model_config = example(time_zone='Europe/Lisbon', schedule_hour=3, every_hours=24)

    time_zone: str = Field(
        default=policy.DEFAULT_TIME_ZONE,
        description='One of the served `time_zones`; the service checks it.',
    )
    schedule_hour: ScheduleHour = policy.DEFAULT_SCHEDULE_HOUR
    every_hours: EveryHours = policy.DEFAULT_EVERY_HOURS


class RetentionPolicy(LibraryResponse):
    """How many restore points a target keeps (restic forget); 0 keeps none of that kind."""

    model_config = example(keep_daily=14, keep_weekly=8, keep_monthly=12)

    keep_daily: Keep = policy.DEFAULT_KEEP_DAILY
    keep_weekly: Keep = policy.DEFAULT_KEEP_WEEKLY
    keep_monthly: Keep = policy.DEFAULT_KEEP_MONTHLY


class BackupIncludes(LibraryResponse):
    """What a target copies besides the database, which is always copied."""

    model_config = example(
        originals=False,
        state_files=True,
        promoted_models=True,
        install_files=False,
        sources=[],
    )

    originals: bool = Field(
        default=policy.DEFAULT_INCLUDE_ORIGINALS,
        description='Uploaded originals and the readable tree.',
    )
    state_files: bool = Field(
        default=policy.DEFAULT_INCLUDE_STATE_FILES,
        description='Dataset-import copies, workspace uploads and training runs.',
    )
    promoted_models: bool = policy.DEFAULT_INCLUDE_PROMOTED_MODELS
    install_files: bool = Field(
        default=policy.DEFAULT_INCLUDE_INSTALL_FILES,
        description="The install folder's settings file and the files that adjust the install.",
    )
    sources: list[str] = Field(
        default_factory=list, description='Ids of the folder sources copied as well.'
    )


class BackupTargetPatch(LibraryWire):
    """``PATCH /curation/backup/targets/{target_id}``: only the fields sent change.

    The fields are those of ``BackupSchedule``, ``RetentionPolicy`` and ``BackupIncludes``, flat and optional:
    a model used both as a request and inside an answer cannot have two shapes in the exported schema. A target
    is made, and its credentials set, only by the server's command line.
    """

    model_config = example(
        enabled=True,
        time_zone='Europe/Lisbon',
        schedule_hour=3,
        every_hours=24,
        keep_daily=14,
        include_originals=False,
        include_sources=[],
        verify_every_days=7,
    )

    enabled: bool | None = None
    time_zone: str | None = None
    schedule_hour: ScheduleHour | None = None
    every_hours: EveryHours | None = None
    keep_daily: Keep | None = None
    keep_weekly: Keep | None = None
    keep_monthly: Keep | None = None
    include_originals: bool | None = None
    include_state_files: bool | None = None
    include_promoted_models: bool | None = None
    include_install_files: bool | None = None
    include_sources: list[str] | None = None
    verify_every_days: VerifyEveryDays | None = None


# --- runs, verify, restore points -------------------------------------------------------


class BackupVerifyRequest(LibraryWire):
    """``POST /curation/backup/targets/{target_id}/verify``: check one restore point, or the newest."""

    model_config = example(run_id=None, mode='restore')

    run_id: str | None = Field(
        default=None, description='The restore point to check; null is the newest.'
    )
    mode: BackupVerifyMode = Field(
        default='restore',
        description=(
            '`restore` restores the copy on a scratch server and counts it; `check` reads the'
            " repository's data (the same share as the scheduled check) and restores nothing."
        ),
    )


class BackupVerifyResult(LibraryResponse):
    """What a verify found, in numbers and words; the reason of a failure is served."""

    model_config = example(
        passed=True,
        error_code=None,
        message='This copy was restored on a scratch server and every count matched.',
        finished_at='2026-11-30T03:41:00Z',
        read_subset='3/28',
        tables_checked=84,
        originals_sampled=200,
        originals_matched=200,
    )

    passed: bool = False
    error_code: BackupErrorCode | None = None
    message: str = ''
    finished_at: str | None = None
    read_subset: str | None = Field(
        default=None, description='The rotating share of the repository read, "n/t".'
    )
    tables_checked: int = Field(default=0, ge=0)
    originals_sampled: int = Field(default=0, ge=0)
    originals_matched: int = Field(default=0, ge=0)


class BackupRun(LibraryResponse):
    """One run of a target: a backup, a verify, a prune or a step of a restore."""

    model_config = example(
        run_id=RUN_ID,
        target_id=TARGET_ID,
        kind='backup',
        status='succeeded',
        tone='ok',
        started_at='2026-11-30T03:00:00Z',
        finished_at='2026-11-30T03:09:00Z',
        bytes_added=184_000_000,
        error_code=None,
        message='Backed up 52,310 photos and what you decided about them.',
        verified_at='2026-11-30T03:41:00Z',
        verify=sample(BackupVerifyResult),
        forgotten=False,
        job_id=None,
    )

    run_id: str = ''
    target_id: str = ''
    kind: BackupRunKind = 'backup'
    status: BackupRunStatus = 'running'
    tone: BackupTone = Field(default='neutral', description='Served color of `status`.')
    started_at: str | None = None
    finished_at: str | None = None
    bytes_added: int | None = Field(default=None, ge=0)
    error_code: BackupErrorCode | None = None
    message: str = Field(default='', description='Served sentence: the result, or why it failed.')
    verified_at: str | None = None
    verify: BackupVerifyResult | None = None
    forgotten: bool = Field(
        default=False, description='Retention removed this run from the repository.'
    )
    job_id: str | None = Field(
        default=None, description='The job to follow while `status` is `running`.'
    )


class BackupRuns(CountedPage):
    """``GET /curation/backup/targets/{target_id}/runs``: newest first, by cursor."""

    model_config = page_example(runs=[sample(BackupRun)])

    runs: list[BackupRun] = Field(default_factory=list)


class RestorePoint(LibraryResponse):
    """One copy that can be restored: when it was made and how big it is, and what restoring it costs."""

    model_config = example(
        run_id=RUN_ID,
        taken_at='2026-11-30T03:09:00Z',
        label='Monday 30 November 2026, 03:09',
        size_bytes=48_000_000_000,
        verified=True,
        verified_at='2026-11-30T03:41:00Z',
        confirm_phrase='restore',
        estimate_minutes=25,
        lost_by_restoring='About 120 photos and 40 decisions you added since this copy was made.',
        while_running='Your library can be looked at but not changed while the copy is put back, '
        'and for a short time it is not available at all.',
        summary='52,310 photos, 1,204 faces named, 3 trained models.',
        note='',
    )

    run_id: str = ''
    taken_at: str | None = None
    label: str = Field(default='', description='Served: the point named for a person.')
    size_bytes: int = Field(default=0, ge=0)
    verified: bool = False
    verified_at: str | None = None
    confirm_phrase: str = Field(
        default='',
        description='The one short word a person types to confirm; the restore compares it as served.',
    )
    estimate_minutes: int | None = Field(
        default=None,
        ge=0,
        description='From the last measured restore, scaled by size; null before one.',
    )
    lost_by_restoring: str | None = Field(
        default=None,
        description='Served: what restoring this copy throws away, "about N photos and M decisions you '
        'added since this copy was made" or "nothing you added since ..."; from the manifest and the '
        'catalog estimate; null when it cannot be said.',
    )
    while_running: str = Field(
        default='', description='Served: what the person can and cannot do while the restore runs.'
    )
    summary: str = Field(default='', description='Served: what the copy holds, from its manifest.')
    note: str = Field(
        default='',
        description='Served: for a copy that missed files erased while it ran, which ones; empty otherwise.',
    )


class RestorePoints(CountedPage):
    """``GET /curation/backup/targets/{target_id}/restore_points``: newest first, by cursor."""

    model_config = page_example(points=[sample(RestorePoint)])

    points: list[RestorePoint] = Field(default_factory=list)


class RestoreRequest(LibraryWire):
    """``POST /curation/backup/restore``: the point to go back to, and the person's typed confirmation."""

    model_config = example(
        target_id=TARGET_ID, run_id=RUN_ID, confirm='Monday 30 November 2026, 03:09'
    )

    target_id: str
    run_id: str
    confirm: str = Field(
        description="Must equal the point's served `confirm_phrase`; the service compares."
    )


class KeptDatabase(LibraryResponse):
    """The library as it was before a restore, still on disk until the person undoes the restore or frees it."""

    model_config = example(
        run_id=RUN_ID,
        created_at='2026-11-30T04:10:00Z',
        size_bytes=21_000_000_000,
        sentence='Your library from before the restore is kept, using 21 GB.',
        undo_message='This puts your library back as it was before the restore.',
        discard_message='This frees 21 GB for good; you cannot undo the restore afterwards.',
        lost_by_undo='About 120 photos and 40 decisions you added since the restore.',
    )

    run_id: str = Field(default='', description='The restore that made it.')
    created_at: str | None = None
    size_bytes: int = Field(default=0, ge=0)
    sentence: str = ''
    undo_message: str = Field(
        default='', description='Served confirm sentence of "Undo the restore".'
    )
    discard_message: str = Field(
        default='', description='Served confirm sentence of "Free the space".'
    )
    lost_by_undo: str | None = Field(
        default=None,
        description='Served: what undoing the restore throws away, "about N photos and M decisions you '
        'added since the restore"; null when it cannot be said (a restore from before this was recorded).',
    )


# --- the targets and the page -----------------------------------------------------------


class BackupTarget(LibraryResponse):
    """A place copies go to, with its state and settings. Credentials never appear."""

    model_config = example(
        target_id=TARGET_ID,
        name='local',
        display_name='This server',
        kind='local',
        repository='/backup/local/repository',
        place_label='A folder on this server',
        enabled=True,
        state='ok',
        tone='ok',
        state_message='Backed up 9 minutes ago and checked 2 days ago.',
        copies_unavailable=None,
        see_runs_label=None,
        primary_act='run',
        schedule=sample(BackupSchedule),
        retention=sample(RetentionPolicy),
        includes=sample(BackupIncludes),
        verify_every_days=7,
        warnings=[
            (
                'Your uploaded photos are not copied by this place. Turn on "Photos you uploaded" in its '
                'settings to copy them, or keep another copy of them.'
            )
        ],
        not_included=['Thumbnails are made again when you look at a photo.'],
        last_run=sample(BackupRun),
        last_success_at='2026-11-30T03:09:00Z',
        last_verified_at='2026-11-30T03:41:00Z',
        next_due_at='2026-12-01T03:00:00Z',
        bytes_total=48_000_000_000,
        bucket_versioning=None,
        bucket_versioning_message=None,
    )

    target_id: str = ''
    name: str = Field(default='', description='The id the command line and the runs use.')
    display_name: str = Field(
        default='',
        description='Served: what the screen calls the target (the default local one reads "This server").',
    )
    kind: BackupTargetKind = 'local'
    repository: str = Field(default='', description='The repository string, without credentials.')
    place_label: str = Field(
        default='',
        description='Served: where the copies are kept, in plain words (the card shows this, not `repository`).',
    )
    enabled: bool = policy.DEFAULT_ENABLED
    state: BackupTargetState = 'never_run'
    tone: BackupTone = Field(default='neutral', description='Served color of `state`.')
    state_message: str = Field(default='', description='Served sentence for `state`.')
    copies_unavailable: str | None = Field(
        default=None,
        description='Served: why the copies of this place cannot be checked or restored now (nothing backed '
        'up yet, the place not found, its password refused); null when they can. The screen disables '
        '"Check now", "Check data now" and "Restore" with this sentence as their reason.',
    )
    see_runs_label: str | None = Field(
        default=None,
        description='Served label of the button beside the state sentence that opens the recent backups, '
        'where each run says why it ended; null for a state that is not a fault.',
    )
    primary_act: BackupAct = Field(
        default='run',
        description='Served: the act the state asks for first, `run` (back up now), `check` (restore a '
        'copy to test it) or `runs` (open the recent backups, where a failed one says why); the screen '
        'makes that one button its main one.',
    )
    schedule: BackupSchedule = Field(default_factory=BackupSchedule)
    retention: RetentionPolicy = Field(default_factory=RetentionPolicy)
    includes: BackupIncludes = Field(default_factory=BackupIncludes)
    verify_every_days: VerifyEveryDays = policy.DEFAULT_VERIFY_EVERY_DAYS
    warnings: list[str] = Field(
        default_factory=list,
        description='Served sentences the card shows as warnings, first: what a person would be '
        'surprised to find missing from this place (the uploaded photos, when it does not copy them). '
        'A sentence here is not repeated in `not_included`.',
    )
    not_included: list[str] = Field(
        default_factory=list, description='Served sentences: what else is left out and why.'
    )
    last_run: BackupRun | None = None
    last_success_at: str | None = None
    last_verified_at: str | None = Field(
        default=None,
        description='When the newest verified backup finished: the last good backup. It is the time '
        'of the backup that passed a restore test, not the time of the test.',
    )
    next_due_at: str | None = None
    bytes_total: int | None = Field(default=None, ge=0, description='Size of the last run.')
    bucket_versioning: BucketVersioning | None = Field(
        default=None, description='Of a bucket store; null for the other kinds.'
    )
    bucket_versioning_message: str | None = None


class BackupOverview(LibraryResponse):
    """``GET /curation/backup``: every target, the kept database, and the maintenance state."""

    model_config = example(
        targets=[sample(BackupTarget)],
        kept_database=None,
        maintenance=sample(MaintenanceState),
        add_target_hint='To add a place to back up to (another disk, a NAS, a bucket), run this on the '
        'server with your own name and place. Passwords are never typed here.',
        add_target_command='./openprocessor backup target add NAME --repository URL',
        time_zones=['UTC', 'Europe/Lisbon'],
    )

    targets: list[BackupTarget] = Field(default_factory=list)
    kept_database: KeptDatabase | None = None
    maintenance: MaintenanceState = Field(default_factory=MaintenanceState)
    add_target_hint: str = Field(
        default='', description='Served sentence that says how a target is added on the server.'
    )
    add_target_command: str = Field(
        default='', description='Served command line for adding a target, shown to copy.'
    )
    time_zones: list[str] = Field(default_factory=list, description='The names a schedule accepts.')


WIRE_MODELS = collect_wire_models(__name__, globals())
