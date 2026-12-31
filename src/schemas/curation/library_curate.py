"""Wire models of the gallery's "curate" phase: exclusion rules, burst stacks and assisted culling.

Spec: ``20_p2b_curate.md`` section 6, with chapter 5's ``INTERFACE.md`` winning where they differ:
a rule's subject is stored by key and served by wire id (a person or an album by its id, a class by
its name), a list answers ``next_cursor``, ``total``, ``total_capped`` and ``total_unknown``, and
ids are wire ids. The shared bases, examples, ``PhotoTile``, ``LibrarySelection`` and
``LibraryOpResponse`` come from ``library_organise`` (one copy); a job answer is ``JobRefWire``. ``WIRE_MODELS`` is every model of the file; the exporter
writes them into ``contracts/openapi/library_models.json``.

Routes of the phase (``{L}`` is ``/curation/projects/{project}/library``):

======================================== ==================================== ==============================
Route                                    Request                              Response
======================================== ==================================== ==============================
``GET {L}/exclusions``                                                        ``ExclusionRules``
``POST {L}/exclusions``                  ``ExclusionRuleCreate``              ``ExclusionCreated``
``GET {L}/exclusions/{rule_id}``                                              ``ExclusionRule``
``PATCH {L}/exclusions/{rule_id}``       ``ExclusionRulePatch``               ``ExclusionRule``
``DELETE {L}/exclusions/{rule_id}``                                           ``LibraryOpResponse``
``POST {L}/exclusions/preview``          ``ExclusionPreviewRequest``          ``ExclusionPreview``
``GET {L}/exclusions/{rule_id}/coverage``                                     ``ExclusionCoverage``
``POST {L}/exclusions/{rule_id}/sweep``                                       ``JobRefWire``
``GET .../{rule_id}/candidates``         ``PageQuery``                        ``ExclusionCandidates``
``POST .../{rule_id}/candidates/decide`` ``ExclusionDecisionRequest``         ``LibraryOpResponse``
``POST {L}/exclusions/reset``            ``ExclusionResetRequest``            ``ExclusionResetResponse``
``GET {L}/stacks``                       ``StacksQuery``                      ``Stacks``
``GET {L}/stacks/{group_id}``                                                 ``Stack``
``POST {L}/stacks/{group_id}/top``       ``StackTopRequest``                  ``Stack``
``POST {L}/stacks/{group_id}/keep_top``  ``StackKeepTopRequest``              ``LibraryOpResponse``
``POST {L}/stacks``                      ``StackMakeRequest``                 ``Stack``
``DELETE {L}/stacks/{group_id}``                                              ``LibraryOpResponse``
``GET {L}/culling/profile``                                                   ``CullingProfile``
``PUT {L}/culling/profile``              ``CullingProfilePut``                ``CullingProfile``
``GET {L}/culling/suggestions``          ``CullingSuggestionsQuery``          ``CullingSuggestions``
``POST {L}/culling/apply``               ``CullingApplyRequest``              ``LibraryOpResponse``
======================================== ==================================== ==============================
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from src.schemas.curation.library_organise import (
    ALBUM_ID,
    FACE_ID,
    IMAGE_ID,
    MAX_SELECTION_IDS,
    PERSON_ID,
    CountedPage,
    ExclusionLevel,
    LibraryFilter,
    LibraryResponse,
    LibrarySelection,
    LibraryWire,
    PageQuery,
    PhotoTile,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.wire_base import StoredText


ExclusionSubjectKind = Literal[
    'person', 'class', 'text', 'date_range', 'annual_date', 'place', 'album'
]
SweepState = Literal['done', 'failed']
Evidence = Literal['face', 'context', 'body']
CandidateDecision = Literal['forced', 'released']
TopSource = Literal['auto', 'human']
StackReason = Literal['near_copy', 'edited_copy', 'raw_pair']
Suggestion = Literal['pick', 'reject', 'none']
CullAccept = Literal['pick', 'reject', 'both']

GROUP_ID = '2c8f4b06-7a1e-4d52-9f0a-6a1d0b7c3e55'
RULE_ID = '6e2a9c1d-3b7f-4f08-8a5d-2f4c1b9d7e30'
OTHER_IMAGE_ID = '8d1e5f72-0a4b-4c39-b6e8-5c7d2a1f9b03'
UPDATED_AT = '2026-11-24T08:00:00Z'
MAX_NOTE = 500
DATE_PATTERN = r'^\d{4}-\d{2}-\d{2}$'
MAX_SUBJECT_TEXT = 200


# --- exclusion subjects: one model per kind -----------------------------------


class PersonSubject(LibraryWire):
    """``subject_kind`` ``person``: the person, by wire id."""

    model_config = example(person_id=PERSON_ID)

    person_id: str


class ClassSubject(LibraryWire):
    """``subject_kind`` ``class``: a detector class, by name (never by index)."""

    model_config = example(class_name='car')

    class_name: StoredText = Field(min_length=1, max_length=MAX_SUBJECT_TEXT)


class TextSubject(LibraryWire):
    """``subject_kind`` ``text``: photos whose text read in the picture holds the phrase."""

    model_config = example(text='invoice')

    text: StoredText = Field(min_length=1, max_length=MAX_SUBJECT_TEXT)


class DateRangeSubject(LibraryWire):
    """``subject_kind`` ``date_range``: photos taken from one local date to another, both included."""

    model_config = ConfigDict(
        populate_by_name=True, **example(**{'from': '2019-06-01'}, to='2019-06-30')
    )

    from_date: str = Field(
        alias='from', pattern=DATE_PATTERN, description='First local date, `YYYY-MM-DD`.'
    )
    to: str = Field(
        pattern=DATE_PATTERN, description='Last local date, `YYYY-MM-DD`; not before `from`.'
    )

    @model_validator(mode='after')
    def _in_order(self) -> Self:
        try:
            first, last = dt.date.fromisoformat(self.from_date), dt.date.fromisoformat(self.to)
        except ValueError as exc:
            raise ValueError('from and to are dates of the calendar') from exc
        if last < first:
            raise ValueError('to is before from')
        return self


class AnnualDateSubject(LibraryWire):
    """``subject_kind`` ``annual_date``: a date of every year (``month`` and ``day``, widened by
    ``span_days``) or a holiday of the library's country (``holiday``), never both."""

    model_config = example(month=12, day=24, span_days=1, holiday=None)

    month: int | None = Field(default=None, ge=1, le=12)
    day: int | None = Field(default=None, ge=1, le=31)
    span_days: int = Field(
        default=0,
        ge=0,
        le=30,
        description='Days after the date the rule also covers; 0 is that day.',
    )
    holiday: str | None = Field(default=None, min_length=1, max_length=MAX_SUBJECT_TEXT)

    @model_validator(mode='after')
    def _one_form(self) -> Self:
        by_date = self.month is not None and self.day is not None
        if self.holiday is not None:
            if self.month is not None or self.day is not None or self.span_days:
                raise ValueError('a holiday takes no month, day or span_days')
        elif not by_date:
            raise ValueError('give a holiday, or a month and a day')
        return self


class PlaceSubject(LibraryWire):
    """``subject_kind`` ``place``: a country, a region or a locality by code, or a box, never both."""

    model_config = example(country_code='PT', admin1='14', locality=None, bbox=None)

    country_code: str | None = Field(default=None, pattern=r'^[A-Z]{2}$')
    admin1: StoredText | None = Field(default=None, min_length=1, max_length=40)
    locality: StoredText | None = Field(
        default=None, min_length=1, max_length=40, description='A geonames id.'
    )
    bbox: list[float] | None = Field(
        default=None, min_length=4, max_length=4, description='West, south, east, north.'
    )

    @model_validator(mode='after')
    def _one_form(self) -> Self:
        named = any(v is not None for v in (self.country_code, self.admin1, self.locality))
        if named == (self.bbox is not None):
            raise ValueError('give a country, a region or a locality, or a bbox, not both')
        return self


class AlbumSubject(LibraryWire):
    """``subject_kind`` ``album``: the album, by wire id."""

    model_config = example(album_id=ALBUM_ID)

    album_id: str


ExclusionSubject = (
    PersonSubject
    | ClassSubject
    | TextSubject
    | DateRangeSubject
    | AnnualDateSubject
    | PlaceSubject
    | AlbumSubject
)

SUBJECT_MODELS: dict[str, type[LibraryWire]] = {
    'person': PersonSubject,
    'class': ClassSubject,
    'text': TextSubject,
    'date_range': DateRangeSubject,
    'annual_date': AnnualDateSubject,
    'place': PlaceSubject,
    'album': AlbumSubject,
}


# --- exclusion rules ----------------------------------------------------------


class ExclusionPreviewRequest(LibraryWire):
    """``POST {L}/exclusions/preview``: what a rule would do, before it is saved. ``subject`` is
    the model of ``subject_kind``."""

    model_config = example(subject_kind='person', subject=sample(PersonSubject), level='hide')

    subject_kind: ExclusionSubjectKind
    subject: ExclusionSubject
    level: ExclusionLevel

    @model_validator(mode='after')
    def _subject_of_the_kind(self) -> Self:
        if type(self.subject) is not SUBJECT_MODELS[self.subject_kind]:
            raise ValueError(f'subject is not the subject of kind {self.subject_kind}')
        return self


class ExclusionRuleCreate(ExclusionPreviewRequest):
    """``POST {L}/exclusions``."""

    model_config = example(
        subject_kind='person', subject=sample(PersonSubject), level='hide', note=None
    )

    note: StoredText | None = Field(default=None, max_length=MAX_NOTE)


class ExclusionRulePatch(LibraryWire):
    """``PATCH {L}/exclusions/{rule_id}``: only what is sent changes; a `note` sent as null clears it."""

    model_config = example(level='block', enabled=None, expected_revision=3)

    level: ExclusionLevel | None = None
    enabled: bool | None = None
    note: StoredText | None = Field(default=None, max_length=MAX_NOTE)
    expected_revision: int = Field(description='The `revision` edited against; 409 on a mismatch.')

    @model_validator(mode='after')
    def _changes_something(self) -> Self:
        if self.level is None and self.enabled is None and 'note' not in self.model_fields_set:
            raise ValueError('give level, enabled or note')
        return self


class ExclusionRule(LibraryResponse):
    model_config = example(
        rule_id=RULE_ID,
        subject_kind='person',
        subject=sample(PersonSubject),
        subject_label='Ana',
        cover_url=f'/curation/projects/holiday/library/faces/{FACE_ID}/thumbnail',
        level='hide',
        enabled=True,
        note=None,
        n_excluded=412,
        n_candidates=9,
        n_waiting=0,
        revision=3,
        updated_at=UPDATED_AT,
    )

    rule_id: str
    subject_kind: ExclusionSubjectKind
    subject: ExclusionSubject
    subject_label: str = Field(
        description='Served: the person\'s name or "Unnamed person", the class name, the holiday name.'
    )
    cover_url: str | None = Field(
        description="A person rule: the person's cover face, to tell look-alike rows apart; null for "
        'any other subject or a person with no face picture.'
    )
    level: ExclusionLevel
    enabled: bool
    note: str | None
    n_excluded: int | None = Field(
        description='Photos the rule leaves out of what it covers; null when the count ran over '
        'its time budget (unknown).'
    )
    n_candidates: int = Field(description='Photos waiting for a decision under this rule.')
    n_waiting: int | None = Field(
        description='Photos not yet processed, so not yet judged by the rule; null when unknown.'
    )
    revision: int
    updated_at: str


class LevelWord(LibraryResponse):
    """The words of one level: its label and what it does to the photos a rule covers."""

    model_config = example(value='hide', label='Hide', help='Photos are removed from every view.')

    value: ExclusionLevel
    label: str
    help: str


class KindWord(LibraryResponse):
    """The words of one kind of subject: its label and the photos it names."""

    model_config = example(value='person', label='Person', help='Photos of one person.')

    value: ExclusionSubjectKind
    label: str
    help: str


class EvidenceWord(LibraryResponse):
    model_config = example(
        value='face', label='A face matches', help='The percentage is how alike the faces are.'
    )

    value: Evidence
    label: str
    help: str = Field(description='What the evidence and its percentage mean, in plain words.')


class SweepStateWord(LibraryResponse):
    model_config = example(value='done', label='Finished')

    value: SweepState
    label: str


class ExclusionOptions(LibraryResponse):
    """The words the exclusion screens show for each code of the closed sets, in their order."""

    model_config = example(
        levels=[sample(LevelWord)],
        subject_kinds=[sample(KindWord)],
        evidence=[sample(EvidenceWord)],
        sweep_states=[sample(SweepStateWord)],
    )

    levels: list[LevelWord]
    subject_kinds: list[KindWord]
    evidence: list[EvidenceWord]
    sweep_states: list[SweepStateWord]


class ExclusionRules(LibraryResponse):
    """``GET {L}/exclusions``: every rule of the library (at most 200), and the words the exclusion
    screens show for the levels, the kinds of subject, the evidence and the sweep results."""

    model_config = example(rules=[sample(ExclusionRule)], options=sample(ExclusionOptions))

    rules: list[ExclusionRule]
    options: ExclusionOptions


class ExclusionCreated(LibraryResponse):
    """``POST {L}/exclusions``: the rule, and the sweep job a person rule starts."""

    model_config = example(rule=sample(ExclusionRule), sweep_job_id='job-31', identity_note=None)

    rule: ExclusionRule
    sweep_job_id: str | None = Field(description='Null for a rule that needs no sweep.')
    identity_note: str | None = Field(
        description="A sentence when the person's faces are hard to recognize (masked, blurred), so the "
        'rule may bring up more photos to review than usual; else null.'
    )


class ExclusionPreview(LibraryResponse):
    model_config = example(by_surface={'timeline': 412, 'search': 412}, n_candidates=9, n_waiting=0)

    by_surface: dict[str, int | None] = Field(
        description='Photos the rule would leave out, by surface; null where the count ran over its '
        'time budget (unknown).'
    )
    n_candidates: int
    n_waiting: int | None


class AuditRow(LibraryResponse):
    """One sweep or nightly check of a rule: counts only, never ids or names."""

    model_config = example(
        run_at=UPDATED_AT,
        n_photos_excluded=412,
        n_candidates=9,
        n_reviewed=3,
        n_pending_faces=0,
        thresholds={'t_exclude': 0.42},
        face_model='arcface_r100@1',
        sweep_state='done',
    )

    run_at: str
    n_photos_excluded: int
    n_candidates: int
    n_reviewed: int
    n_pending_faces: int
    thresholds: dict[str, float]
    face_model: str
    sweep_state: SweepState


class ExclusionCoverage(LibraryResponse):
    """``GET {L}/exclusions/{rule_id}/coverage``: never says done while photos are waiting."""

    model_config = example(
        n_excluded=412,
        n_candidates=9,
        n_reviewed=3,
        n_waiting_faces=0,
        waiting_note=None,
        identity_note=None,
        last_sweep_at=UPDATED_AT,
        last_sweep_state='done',
        thresholds={'t_exclude': 0.42},
        audit=[sample(AuditRow)],
    )

    n_excluded: int | None = Field(description='Null when the count ran over its time budget.')
    n_candidates: int
    n_reviewed: int
    n_waiting_faces: int | None = Field(description='Null when the count ran over its time budget.')
    waiting_note: str | None = Field(
        description='Why photos wait without end (face detection is off), for a person rule; else null.'
    )
    identity_note: str | None = Field(
        description="A sentence when the rule's person has faces that are hard to recognize (masked, "
        'blurred), so the rule may bring up more photos to review than usual; else null.'
    )
    last_sweep_at: str | None
    last_sweep_state: SweepState | None
    thresholds: dict[str, float]
    audit: list[AuditRow]


class CandidateEvidence(LibraryResponse):
    model_config = example(
        kind='face',
        score=0.47,
        face_id=FACE_ID,
        face_url=f'/curation/projects/holiday/library/faces/{FACE_ID}/thumbnail',
    )

    kind: Evidence
    score: float
    face_id: str | None = Field(description='The face, for evidence of kind `face`.')
    face_url: str | None = Field(
        description='The face cropped from the photo, for evidence that names a face.'
    )


class ExclusionCandidatePhoto(PhotoTile):
    """A photo tile with why the rule might cover it."""

    model_config = example(**sample(PhotoTile), evidence=[sample(CandidateEvidence)])

    evidence: list[CandidateEvidence]


class ExclusionCandidates(CountedPage):
    """``GET {L}/exclusions/{rule_id}/candidates``: highest score first."""

    model_config = page_example(photos=[sample(ExclusionCandidatePhoto)])

    photos: list[ExclusionCandidatePhoto]


class ExclusionDecisionRequest(LibraryWire):
    """``POST {L}/exclusions/{rule_id}/candidates/decide``: answers a ``LibraryOpResponse``."""

    model_config = example(image_ids=[IMAGE_ID], decision='forced')

    image_ids: list[str] = Field(min_length=1, max_length=MAX_SELECTION_IDS)
    decision: CandidateDecision = Field(
        description='`forced` keeps the photos under the rule, `released` takes them out of it.'
    )


class ExclusionResetRequest(LibraryWire):
    """``POST {L}/exclusions/reset``: deletes every rule; the person confirms the count they saw."""

    model_config = example(dry_run=True, confirm_count=None)

    dry_run: bool = False
    confirm_count: int | None = Field(
        default=None, ge=0, description='The rule count the person saw; required unless a dry run.'
    )

    @model_validator(mode='after')
    def _confirmed(self) -> Self:
        if not self.dry_run and self.confirm_count is None:
            raise ValueError('confirm_count is required unless dry_run')
        return self


class ExclusionResetResponse(LibraryResponse):
    model_config = example(dry_run=True, n_rules_deleted=4)

    dry_run: bool
    n_rules_deleted: int = Field(description='What a dry run would delete, or what was deleted.')


# --- stacks -------------------------------------------------------------------


class StacksQuery(LibraryFilter, PageQuery):
    """``GET {L}/stacks``: the stacks that hold a photo the filter keeps."""

    model_config = example(place=['country:PT'], limit=100)


class StackSummary(LibraryResponse):
    model_config = example(
        group_id=GROUP_ID,
        size=5,
        top=sample(PhotoTile),
        top_source='auto',
        reason='near_copy',
        reason_label='Near copies',
    )

    group_id: str
    size: int
    top: PhotoTile
    top_source: TopSource
    reason: StackReason = Field(
        default='near_copy',
        description='Why the photos are one stack: near copies of one shot, or an edit made in '
        'another app stacked with its unedited original.',
    )
    reason_label: str = Field(default='Near copies', description='Served: the words for `reason`.')


class Stacks(CountedPage):
    model_config = page_example(stacks=[sample(StackSummary)])

    stacks: list[StackSummary]


class StackMember(PhotoTile):
    """A member of a stack with its rank, score and why it ranks there."""

    model_config = example(
        **sample(PhotoTile),
        rank=1,
        score=0.82,
        contributions={'face_sharpness': 0.4, 'exposure': 0.1},
        reasons=['Sharper faces', 'Fewer clipped pixels'],
    )

    rank: int = Field(description='1 is the top.')
    score: float
    contributions: dict[str, float] = Field(description="Each signal's share of the score.")
    reasons: list[str] = Field(description='Served sentences, best reason first.')


class Stack(LibraryResponse):
    """One stack with its members, best first."""

    model_config = example(
        group_id=GROUP_ID,
        members=[sample(StackMember)],
        top_image_id=IMAGE_ID,
        top_source='auto',
        reason='near_copy',
        reason_label='Near copies',
        revision=1,
    )

    group_id: str
    members: list[StackMember]
    top_image_id: str
    top_source: TopSource
    reason: StackReason = Field(
        default='near_copy',
        description='Why the photos are one stack: near copies of one shot, or an edit made in '
        'another app stacked with its unedited original (its top is the original).',
    )
    reason_label: str = Field(default='Near copies', description='Served: the words for `reason`.')
    revision: int = Field(description='Pass as `expected_revision` when the top is changed.')


class StackTopRequest(LibraryWire):
    """``POST {L}/stacks/{group_id}/top``: a person's pick, which every re-run keeps."""

    model_config = example(image_id=IMAGE_ID, expected_revision=1)

    image_id: str
    expected_revision: int = Field(description='The `revision` edited against; 409 on a mismatch.')


class StackKeepTopRequest(LibraryWire):
    """``POST {L}/stacks/{group_id}/keep_top``: trashes the other members; answers a
    ``LibraryOpResponse``."""

    model_config = example(dry_run=True, image_id=IMAGE_ID)

    dry_run: bool = False
    image_id: str | None = Field(
        default=None,
        description="The photo to keep instead of the stack's top; null keeps the top. 422 for a "
        'photo that is not in the stack.',
    )


class StackMakeRequest(LibraryWire):
    """``POST {L}/stacks``: a stack of the named photos by hand."""

    model_config = example(image_ids=[IMAGE_ID, OTHER_IMAGE_ID])

    image_ids: list[str] = Field(min_length=2, max_length=MAX_SELECTION_IDS)


# --- assisted culling ---------------------------------------------------------


class CullingProfile(LibraryResponse):
    """``GET`` and ``PUT {L}/culling/profile``: the visible thresholds and top-pick weights."""

    model_config = example(
        thresholds={'blur_max': 0.3, 'duplicate_of_top': True},
        weights={'face_sharpness': 0.4, 'exposure': 0.2},
        revision=2,
        json_schema={'type': 'object'},
    )

    thresholds: dict[str, float | bool]
    weights: dict[str, float]
    revision: int
    json_schema: dict[str, Any] = Field(
        description='The JSON Schema of the profile document, from the model the server validates with.'
    )


class CullingProfilePut(LibraryWire):
    model_config = example(
        thresholds={'blur_max': 0.3, 'duplicate_of_top': True},
        weights={'face_sharpness': 0.4, 'exposure': 0.2},
        expected_revision=2,
    )

    thresholds: dict[str, float | bool]
    weights: dict[str, float]
    expected_revision: int = Field(description='The `revision` edited against; 409 on a mismatch.')


class CullingSuggestionsQuery(LibraryFilter, PageQuery):
    """``GET {L}/culling/suggestions``: suggestions for the photos the filter keeps."""

    model_config = example(place=['country:PT'], limit=100)


class CullingReason(LibraryResponse):
    model_config = example(
        label='Blurry',
        text='Blurry: it is less sharp than your culling limit allows',
        value=0.12,
        threshold=0.3,
    )

    label: str = Field(description='Served.')
    text: str = Field(description='The reason in plain words, without the numbers; show this.')
    value: float | None = Field(description='The measured value; null when none was measured.')
    threshold: float | None = Field(description='The limit it was compared with.')


class CullingSuggestion(PhotoTile):
    """A photo tile with what culling suggests and why. Never applied without the person."""

    model_config = example(**sample(PhotoTile), suggest='reject', reasons=[sample(CullingReason)])

    suggest: Suggestion
    reasons: list[CullingReason]


class CullingCounts(LibraryResponse):
    model_config = example(pick=40, reject=120, none=9000, pick_capped=False, reject_capped=False)

    pick: int
    reject: int
    none: int
    pick_capped: bool = Field(
        description='True when more suggestions follow this page and it holds at least one pick: '
        'the count is the least there are, so a screen shows "100+", not "100". Never true on a zero.'
    )
    reject_capped: bool = Field(
        description='The same for the rejects: true only when more follow and the page holds one.'
    )


class CullingSuggestions(CountedPage):
    model_config = page_example(photos=[sample(CullingSuggestion)], counts=sample(CullingCounts))

    photos: list[CullingSuggestion]
    counts: CullingCounts


class CullingApplyRequest(LibraryWire):
    """``POST {L}/culling/apply``: writes the accepted picks and rejects as one undoable
    operation; a flag a person set is never overwritten. Answers a ``LibraryOpResponse``."""

    model_config = example(selection=sample(LibrarySelection), accept='both', dry_run=True)

    selection: LibrarySelection
    accept: CullAccept
    dry_run: bool = False


WIRE_MODELS = collect_wire_models(__name__, globals())
