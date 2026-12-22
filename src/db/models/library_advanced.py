"""The tables of the advanced library features (chapter 5): curate, create, calendar, music and meanings.

Created by ``0020_library_advanced``. Inside, rows join by their integer key; a ``uuid`` column is the
wire id of a row addressed from outside and is unique with the project. Every table carries
``project_id`` and the forced row-level-security policy of ``schema_0010``. A foreign key that no key
leads with has its own index named ``ix_<table>_<column>`` (partial when the column may be null). The
docstring of each class names the query its indexes serve.
"""

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    LargeBinary,
    SmallInteger,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import REAL

from src.db.base import Base
from src.db.models.accounts import user_key_column
from src.db.models.storage_common import fk_index, project_column
from src.db.types import NOW, UUIDV7, check, in_list
from src.domain.graph_model import AWAY_EVIDENCE
from src.domain.privacy_display import ACTION_COLUMNS, ACTION_ORDER


RULE_SUBJECT_KINDS = ('person', 'class', 'text', 'date_range', 'annual_date', 'place', 'album')
RULE_LEVELS = ('show_less', 'block', 'hide')
AUDIT_SWEEP_STATES = ('done', 'failed')
EXCLUSION_DECISIONS = ('forced', 'released')
CANDIDATE_EVIDENCE = ('face', 'context', 'body')
MEMORY_KINDS = (
    'on_this_day', 'trip', 'event', 'person', 'holiday', 'birthday', 'calendar', 'theme', 'prompt',
    'period', 'rediscover', 'tradition', 'group', 'last_seen',
)  # fmt: skip
MEMORY_STAGES = ('draft', 'ready')
MOODS = ('calm', 'warm', 'upbeat')
TITLE_SOURCES = ('calendar', 'holiday', 'birthday', 'vlm', 'template')
MEMORY_ROLES = ('cover', 'key', 'member')
CALENDAR_PROVIDERS = ('google', 'ics_file', 'ics_url', 'caldav')
CALENDAR_ACCOUNT_STATES = ('active', 'needs_reauth', 'disabled')
CALENDAR_MATCH_STATES = ('suggested', 'accepted', 'rejected')
CALENDAR_MATCH_DECIDERS = ('person', 'auto')
TRUST_OFFERS = ('disable', 'auto_accept')
RENDER_PRESETS = ('landscape_1080p', 'portrait_1080p', 'square_1080p')
RENDER_STATES = ('queued', 'running', 'done', 'failed', 'stale')
PLATE_TEXT_MODES = ('off', 'raw')
MEANING_KINDS = ('theme', 'event_kind', 'utility', 'setting')
MEANING_MODES = ('photo', 'group')


def _entity_fk(*, ondelete: str = 'CASCADE') -> ForeignKey:
    return ForeignKey('entities.entity_key', ondelete=ondelete)


def _photo_fk() -> ForeignKey:
    return ForeignKey('photos.photo_key', ondelete='CASCADE')


class ExclusionRule(Base):
    """A person's rule that keeps photos out of a view or out of created outputs.

    At most 200 rules per project (the rules route refuses more), so its reads need no index beyond
    the unique key that resolves a wire id: ``uq_exclusion_rules_rule_id`` (project, ``rule_id``)."""

    __tablename__ = 'exclusion_rules'
    __table_args__ = (
        UniqueConstraint('project_id', 'rule_id', name='uq_exclusion_rules_rule_id'),
        check('subject_kind', in_list('subject_kind', RULE_SUBJECT_KINDS)),
        check('level', in_list('level', RULE_LEVELS)),
    )

    rule_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    rule_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    subject_kind: Mapped[str]
    subject: Mapped[Any] = mapped_column(JSONB)
    level: Mapped[str]
    enabled: Mapped[bool] = mapped_column(server_default=text('true'))
    note: Mapped[str | None]
    revision: Mapped[int] = mapped_column(BigInteger)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class ExclusionAudit(Base):
    """One row per sweep and per nightly check of a rule: counts only.

    ``ix_exclusion_audit_rule`` serves the coverage route's latest audit of each rule (rule, newest
    first) and the cascade from ``exclusion_rules``."""

    __tablename__ = 'exclusion_audit'
    __table_args__ = (
        fk_index('exclusion_audit', 'project_id'),
        Index('ix_exclusion_audit_rule', 'rule_key', text('run_at DESC'), text('audit_key DESC')),
        check('sweep_state', in_list('sweep_state', AUDIT_SWEEP_STATES)),
    )

    audit_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    rule_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('exclusion_rules.rule_key', ondelete='CASCADE')
    )
    run_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    n_photos_excluded: Mapped[int] = mapped_column(Integer)
    n_candidates: Mapped[int] = mapped_column(Integer)
    n_reviewed: Mapped[int] = mapped_column(Integer)
    n_pending_faces: Mapped[int] = mapped_column(Integer)
    thresholds: Mapped[Any] = mapped_column(JSONB)
    face_model: Mapped[str | None]
    sweep_state: Mapped[str]


class PhotoExclusion(Base):
    """A person's decision on one photo and rule, folded from the ``exclusion_forced`` and
    ``exclusion_released`` claims. The primary key serves the per-photo anti-join of the person and
    class predicates; ``ix_photo_exclusions_rule`` serves the coverage counts per rule."""

    __tablename__ = 'photo_exclusions'
    __table_args__ = (
        fk_index('photo_exclusions', 'project_id'),
        Index('ix_photo_exclusions_rule', 'rule_key', 'decision'),
        check('decision', in_list('decision', EXCLUSION_DECISIONS)),
    )

    photo_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('photos.photo_key', ondelete='CASCADE'), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    rule_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('exclusion_rules.rule_key', ondelete='CASCADE'), primary_key=True
    )
    decision: Mapped[str]


class ExclusionCandidate(Base):
    """A photo a rule may cover, found by a sweep and waiting for a person.

    The unique key serves the person predicate (one rule, many photos);
    ``ix_exclusion_candidates_review`` serves the review list (rule, best score first, keyset);
    ``ix_exclusion_candidates_photo`` serves the foreign key and erasure."""

    __tablename__ = 'exclusion_candidates'
    __table_args__ = (
        Index(
            'uq_exclusion_candidates_rule_photo_evidence_face',
            'rule_key',
            'photo_key',
            'evidence',
            'face_key',
            unique=True,
            postgresql_nulls_not_distinct=True,
        ),
        fk_index('exclusion_candidates', 'project_id'),
        fk_index('exclusion_candidates', 'face_key', partial=True),
        Index('ix_exclusion_candidates_review', 'rule_key', text('score DESC'), 'candidate_key'),
        Index('ix_exclusion_candidates_photo', 'photo_key'),
        check('evidence', in_list('evidence', CANDIDATE_EVIDENCE)),
    )

    candidate_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    rule_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('exclusion_rules.rule_key', ondelete='CASCADE')
    )
    photo_key: Mapped[int] = mapped_column(BigInteger, _photo_fk())
    face_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('faces.face_key', ondelete='CASCADE')
    )
    evidence: Mapped[str]
    score: Mapped[float] = mapped_column(REAL)
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class EventDetail(Base):
    """The machine-made facts of an event or a trip (an ``entities`` row of that kind).

    ``ix_event_details_range`` serves the events list (project, newest start first, keyset), the
    matching window of the calendar and the memory candidates; ``ix_event_details_parent_trip_key``
    serves the events of one trip."""

    __tablename__ = 'event_details'
    __table_args__ = (
        Index(
            'ix_event_details_range',
            'project_id',
            text('start_local DESC'),
            text('entity_key DESC'),
        ),
        fk_index('event_details', 'parent_trip_key', partial=True),
        check(
            'away_evidence', 'away_evidence IS NULL OR ' + in_list('away_evidence', AWAY_EVIDENCE)
        ),
    )

    entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    start_local: Mapped[dt.datetime] = mapped_column(DateTime())
    end_local: Mapped[dt.datetime] = mapped_column(DateTime())
    photo_count: Mapped[int] = mapped_column(Integer)
    centre_lat: Mapped[float | None] = mapped_column(REAL)
    centre_lon: Mapped[float | None] = mapped_column(REAL)
    place_label: Mapped[str | None]
    away_from_home: Mapped[bool]
    parent_trip_key: Mapped[int | None] = mapped_column(BigInteger, _entity_fk(ondelete='SET NULL'))
    segmenter_version: Mapped[str]
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    away_evidence: Mapped[str | None]
    """Why the event or trip counts as away (``graph_model.AWAY_EVIDENCE``); ``NULL`` when it is not away."""


class MemoryDetail(Base):
    """The generator's facts of a memory (an ``entities`` row of kind ``memory``).

    ``ix_memory_details_period`` serves the memories list (project, newest period first, keyset).
    ``event_entity_key`` is the event or trip an event or trip memory is made from (null for every other kind,
    and once that event is gone); ``ix_memory_details_event`` serves the pin of the events job and the
    ``SET NULL`` of a deleted event."""

    __tablename__ = 'memory_details'
    __table_args__ = (
        Index(
            'ix_memory_details_period',
            'project_id',
            text('period_start DESC'),
            text('entity_key DESC'),
        ),
        Index(
            'ix_memory_details_event',
            'event_entity_key',
            postgresql_where=text('event_entity_key IS NOT NULL'),
        ),
        check('kind', in_list('kind', MEMORY_KINDS)),
        check('mood', 'mood IS NULL OR ' + in_list('mood', MOODS)),
        check('title_source', in_list('title_source', TITLE_SOURCES)),
        check('stage', in_list('stage', MEMORY_STAGES)),
    )

    entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    kind: Mapped[str]
    period_start: Mapped[dt.date]
    period_end: Mapped[dt.date]
    score: Mapped[float] = mapped_column(REAL)
    mood: Mapped[str | None]
    title_source: Mapped[str]
    subtitle: Mapped[str | None]
    reasons: Mapped[Any] = mapped_column(JSONB)
    generator_version: Mapped[str]
    seen_at: Mapped[dt.datetime | None]
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
    stage: Mapped[str] = mapped_column(server_default=text("'ready'"))
    ready_at: Mapped[dt.datetime | None]
    built_at: Mapped[dt.datetime | None]
    n_new_photos: Mapped[int] = mapped_column(Integer, server_default=text('0'))
    score_terms: Mapped[Any | None] = mapped_column(JSONB)
    event_entity_key: Mapped[int | None] = mapped_column(
        BigInteger, _entity_fk(ondelete='SET NULL')
    )


class MemoryChapter(Base):
    """One chapter of a memory, written only by the generator."""

    __tablename__ = 'memory_chapters'
    __table_args__ = (fk_index('memory_chapters', 'project_id'),)

    entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    idx: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    title: Mapped[str]
    caption: Mapped[str | None]


class MemberDetail(Base):
    """A memory's member photo with its chapter, place in the chapter and role.

    The row of role ``cover`` is the generator's cover. ``ix_memory_member_details_photo`` serves
    erasure by photo."""

    __tablename__ = 'memory_member_details'
    __table_args__ = (
        fk_index('memory_member_details', 'project_id'),
        Index('ix_memory_member_details_photo', 'photo_key'),
        check('role', in_list('role', MEMORY_ROLES)),
    )

    entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    photo_key: Mapped[int] = mapped_column(BigInteger, _photo_fk(), primary_key=True)
    chapter_idx: Mapped[int] = mapped_column(SmallInteger)
    position: Mapped[int] = mapped_column(Integer)
    role: Mapped[str]
    caption: Mapped[str | None]
    reasons: Mapped[Any] = mapped_column(JSONB)


class FeaturedLog(Base):
    """The photos featured on a day. The primary key serves the picks of a day and the "not featured
    in the last 90 days" read; ``ix_featured_log_photo`` serves erasure by photo."""

    __tablename__ = 'featured_log'
    __table_args__ = (Index('ix_featured_log_photo', 'photo_key'),)

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True
    )
    featured_on: Mapped[dt.date] = mapped_column(primary_key=True)
    photo_key: Mapped[int] = mapped_column(BigInteger, _photo_fk(), primary_key=True)


class MemoryTimeline(Base):
    """A person's edited timeline of a memory: a fold output of ``memory_timeline_set``."""

    __tablename__ = 'memory_timelines'
    __table_args__ = (fk_index('memory_timelines', 'project_id'),)

    entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    timeline: Mapped[Any] = mapped_column(JSONB)
    revision: Mapped[int] = mapped_column(BigInteger)


class CalendarAccount(Base):
    """A connected calendar account; the secret is sealed (``secret_key_id`` names the key).

    ``provider_subject`` is the provider's stable id of the person (Google's OpenID ``sub``) and is what
    makes two sign-ins one account; ``display_name`` is the address, shown and never compared.
    """

    __tablename__ = 'calendar_accounts'
    __table_args__ = (
        UniqueConstraint('project_id', 'account_id', name='uq_calendar_accounts_account_id'),
        Index(
            'uq_calendar_accounts_google_identity',
            'provider_subject',
            'project_id',
            unique=True,
            postgresql_where=text("provider = 'google'"),
        ),
        check('provider', in_list('provider', CALENDAR_PROVIDERS)),
        check('status', in_list('status', CALENDAR_ACCOUNT_STATES)),
    )

    account_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    account_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    provider: Mapped[str]
    display_name: Mapped[str]
    provider_subject: Mapped[str | None]
    status: Mapped[str]
    secret_ciphertext: Mapped[bytes | None] = mapped_column(LargeBinary)
    secret_key_id: Mapped[str | None]
    scopes: Mapped[list[str]] = mapped_column(ARRAY(Text()), server_default=text("'{}'"))
    last_sync_at: Mapped[dt.datetime | None]
    last_error: Mapped[str | None]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class CalendarSource(Base):
    """One calendar of an account. ``uq_calendar_sources_account_external`` is the upsert key of a
    sync and also serves the foreign key to the account."""

    __tablename__ = 'calendar_sources'
    __table_args__ = (
        UniqueConstraint('project_id', 'source_id', name='uq_calendar_sources_source_id'),
        UniqueConstraint('account_key', 'external_id', name='uq_calendar_sources_account_external'),
        check(
            'auto_album_min_photos', 'auto_album_min_photos IS NULL OR auto_album_min_photos >= 1'
        ),
        check(
            'auto_accept_min_score',
            'auto_accept_min_score IS NULL OR auto_accept_min_score BETWEEN 0.5 AND 1',
        ),
        check(
            'trust_offer_dismissed',
            'trust_offer_dismissed IS NULL OR ' + in_list('trust_offer_dismissed', TRUST_OFFERS),
        ),
    )

    source_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    source_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    account_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('calendar_accounts.account_key', ondelete='CASCADE')
    )
    external_id: Mapped[str]
    title: Mapped[str]
    enabled: Mapped[bool] = mapped_column(server_default=text('true'))
    time_zone: Mapped[str]
    sync_token: Mapped[str | None]
    full_synced_at: Mapped[dt.datetime | None]
    instances_from: Mapped[dt.datetime | None]
    instances_to: Mapped[dt.datetime | None]
    auto_album_min_photos: Mapped[int | None] = mapped_column(Integer)
    auto_accept_min_score: Mapped[float | None] = mapped_column(REAL)
    trust_offer_dismissed: Mapped[str | None]


class CalendarEvent(Base):
    """An entry of a calendar; the provider's own words for type, status and visibility are kept.

    ``ix_calendar_events_start`` and ``ix_calendar_events_date`` serve the window reads of
    ``GET calendar/events`` and of the matching (timed entries, all-day entries);
    ``recurrence`` holds the RRULE, RDATE and EXDATE lines of a recurring entry (the master, which a
    read leaves out: its occurrences are stored as entries of their own, listed by Google, with
    ``recurring_event_id`` set to the master) and ``ix_calendar_events_recurring`` finds the masters of a
    calendar when the window of its occurrences is widened;
    ``uq_calendar_events_source_external`` is the upsert key of a sync and serves the foreign key.
    ``calendar_sources.instances_from`` and ``instances_to`` are the window the occurrences were listed for."""

    __tablename__ = 'calendar_events'
    __table_args__ = (
        UniqueConstraint('project_id', 'calendar_event_id', name='uq_calendar_events_event_id'),
        UniqueConstraint('source_key', 'external_id', name='uq_calendar_events_source_external'),
        fk_index('calendar_events', 'person_entity_key', partial=True),
        Index('ix_calendar_events_start', 'project_id', 'start_at'),
        Index(
            'ix_calendar_events_described',
            'project_id',
            postgresql_where=text('description IS NOT NULL'),
        ),
        Index(
            'ix_calendar_events_instances',
            'source_key',
            'recurring_event_id',
            postgresql_where=text('recurring_event_id IS NOT NULL'),
        ),
        Index(
            'ix_calendar_events_recurring',
            'project_id',
            'calendar_event_key',
            postgresql_where=text('recurrence IS NOT NULL'),
        ),
        Index(
            'ix_calendar_events_date',
            'project_id',
            'start_date',
            postgresql_where=text('start_date IS NOT NULL'),
        ),
    )

    calendar_event_key: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    calendar_event_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    source_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('calendar_sources.source_key', ondelete='CASCADE')
    )
    external_id: Mapped[str]
    recurring_event_id: Mapped[str | None]
    original_start: Mapped[dt.datetime | None]
    recurrence: Mapped[list[str] | None] = mapped_column(ARRAY(Text()))
    summary: Mapped[str]
    description: Mapped[str | None]
    location_text: Mapped[str | None]
    start_at: Mapped[dt.datetime | None]
    end_at: Mapped[dt.datetime | None]
    start_date: Mapped[dt.date | None]
    end_date: Mapped[dt.date | None]
    time_zone: Mapped[str]
    event_type: Mapped[str]
    status: Mapped[str]
    visibility: Mapped[str]
    person_entity_key: Mapped[int | None] = mapped_column(
        BigInteger, _entity_fk(ondelete='SET NULL')
    )
    updated_at: Mapped[dt.datetime]


class CalendarMatch(Base):
    """A calendar entry matched to an event. ``uq_calendar_matches_pair`` leads with the entry;
    ``ix_calendar_matches_event_entity_key`` serves the matches of one event."""

    __tablename__ = 'calendar_matches'
    __table_args__ = (
        UniqueConstraint('project_id', 'match_id', name='uq_calendar_matches_match_id'),
        UniqueConstraint('calendar_event_key', 'event_entity_key', name='uq_calendar_matches_pair'),
        fk_index('calendar_matches', 'event_entity_key'),
        check('state', in_list('state', CALENDAR_MATCH_STATES)),
        check(
            'decided_by', 'decided_by IS NULL OR ' + in_list('decided_by', CALENDAR_MATCH_DECIDERS)
        ),
    )

    match_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    match_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    calendar_event_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('calendar_events.calendar_event_key', ondelete='CASCADE')
    )
    event_entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk())
    score: Mapped[float] = mapped_column(REAL)
    reasons: Mapped[Any] = mapped_column(JSONB)
    state: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    decided_by: Mapped[str | None]
    decided_at: Mapped[dt.datetime | None]


class MusicTrack(Base):
    """A track a slideshow may use, with its licence. ``music_track_key`` is the identity (not
    ``track_key``: that is a GPX track's key)."""

    __tablename__ = 'music_tracks'
    __table_args__ = (
        UniqueConstraint('project_id', 'track_id', name='uq_music_tracks_track_id'),
        check('mood', 'mood IS NULL OR ' + in_list('mood', MOODS)),
    )

    music_track_key: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = project_column()
    track_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    title: Mapped[str]
    artist: Mapped[str]
    mood: Mapped[str | None]
    licence: Mapped[str]
    licence_url: Mapped[str]
    attribution: Mapped[str | None]
    storage_key: Mapped[str]
    duration_s: Mapped[float] = mapped_column(REAL)
    bpm: Mapped[float | None] = mapped_column(REAL)
    beats_key: Mapped[str | None]
    analysed_at: Mapped[dt.datetime | None]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    analysis_attempted_at: Mapped[dt.datetime | None]


class Render(Base):
    """A rendered slideshow of a memory. ``ix_renders_memory`` serves the renders of a memory (newest
    first); ``ix_renders_file`` serves the sweep's walk over the done renders that still have a file."""

    __tablename__ = 'renders'
    __table_args__ = (
        UniqueConstraint('project_id', 'render_id', name='uq_renders_render_id'),
        Index('ix_renders_memory', 'memory_entity_key', text('render_key DESC')),
        Index(
            'ix_renders_file',
            'project_id',
            'render_key',
            postgresql_where=text("status = 'done' AND file_deleted_at IS NULL"),
        ),
        fk_index('renders', 'music_track_key', partial=True),
        fk_index('renders', 'job_id', partial=True),
        check('preset', in_list('preset', RENDER_PRESETS)),
        check('status', in_list('status', RENDER_STATES)),
    )

    render_key: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    render_id: Mapped[uuid.UUID] = mapped_column(server_default=UUIDV7)
    memory_entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk())
    timeline: Mapped[Any] = mapped_column(JSONB)
    preset: Mapped[str]
    music_track_key: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey('music_tracks.music_track_key', ondelete='SET NULL')
    )
    n_photos: Mapped[int] = mapped_column(Integer)
    status: Mapped[str]
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey('jobs.id', ondelete='SET NULL'))
    output_key: Mapped[str | None]
    duration_s: Mapped[float | None] = mapped_column(REAL)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    stale_at: Mapped[dt.datetime | None]
    file_deleted_at: Mapped[dt.datetime | None]
    created_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class RenderMember(Base):
    """A photo a render holds; an erased photo cascades its row away, so a render with fewer rows
    than ``renders.n_photos`` is stale. ``ix_render_members_photo`` serves erasure by photo."""

    __tablename__ = 'render_members'
    __table_args__ = (
        fk_index('render_members', 'project_id'),
        Index('ix_render_members_photo', 'photo_key'),
    )

    render_key: Mapped[int] = mapped_column(
        BigInteger, ForeignKey('renders.render_key', ondelete='CASCADE'), primary_key=True
    )
    photo_key: Mapped[int] = mapped_column(BigInteger, _photo_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()


class PrivacyPolicy(Base):
    """The privacy settings of a project, one row per project: the plate text mode and its retention, and the display
    action of faces and plates on each surface of the person's account (plan 15 section 4.2). No row reads as plate mode
    ``raw`` and every action ``show``."""

    __tablename__ = 'privacy_policies'
    __table_args__ = (
        check('plate_mode', in_list('plate_mode', PLATE_TEXT_MODES)),
        check('raw_retention_days', 'raw_retention_days IS NULL OR raw_retention_days >= 1'),
        *(check(column, in_list(column, ACTION_ORDER)) for column in ACTION_COLUMNS.values()),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey('projects.id', ondelete='CASCADE'), primary_key=True
    )
    plate_mode: Mapped[str]
    raw_retention_days: Mapped[int | None] = mapped_column(Integer)
    revision: Mapped[int] = mapped_column(BigInteger, server_default='1')
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)
    updated_by: Mapped[str]
    updated_by_user_key: Mapped[int | None] = user_key_column()
    face_in_app: Mapped[str] = mapped_column(server_default='show')
    face_shares: Mapped[str] = mapped_column(server_default='show')
    face_exports: Mapped[str] = mapped_column(server_default='show')
    plate_in_app: Mapped[str] = mapped_column(server_default='show')
    plate_shares: Mapped[str] = mapped_column(server_default='show')
    plate_exports: Mapped[str] = mapped_column(server_default='show')


class MeaningDetail(Base):
    """What a meaning entity adds to its row. At most 300 rows per project (the document refuses
    more); the join from ``membership_state`` probes the primary key."""

    __tablename__ = 'meaning_details'
    __table_args__ = (
        fk_index('meaning_details', 'project_id'),
        check('meaning_kind', in_list('meaning_kind', MEANING_KINDS)),
        check('mode', in_list('mode', MEANING_MODES)),
    )

    entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    meaning_kind: Mapped[str]
    mode: Mapped[str]
    active: Mapped[bool] = mapped_column(server_default=text('true'))
    document_revision: Mapped[int] = mapped_column(BigInteger)
    updated_at: Mapped[dt.datetime] = mapped_column(server_default=NOW)


class MeaningKeepOut(Base):
    """A photo a utility meaning keeps out of created outputs without listing it: its score is at or
    above the meaning's keep-out limit and below its photo threshold (revision 0020b). The primary key
    leads with the photo, the probe of the created-output clause."""

    __tablename__ = 'meaning_keep_out'
    __table_args__ = (
        fk_index('meaning_keep_out', 'project_id'),
        fk_index('meaning_keep_out', 'entity_key'),
    )

    photo_key: Mapped[int] = mapped_column(BigInteger, _photo_fk(), primary_key=True)
    entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    score: Mapped[float] = mapped_column(REAL)


class EventMeaning(Base):
    """The meanings an event matches. The primary key serves a batch of events
    (``entity_key = ANY(:keys)``); ``ix_event_meanings_meaning`` serves the foreign key and the
    erasure of a meaning."""

    __tablename__ = 'event_meanings'
    __table_args__ = (
        fk_index('event_meanings', 'project_id'),
        Index('ix_event_meanings_meaning', 'meaning_entity_key'),
    )

    entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    meaning_entity_key: Mapped[int] = mapped_column(BigInteger, _entity_fk(), primary_key=True)
    project_id: Mapped[uuid.UUID] = project_column()
    score: Mapped[float] = mapped_column(REAL)
    share: Mapped[float | None] = mapped_column(REAL)
    analyser_id: Mapped[int] = mapped_column(ForeignKey('analysers.analyser_id'))
