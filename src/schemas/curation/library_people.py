"""Wire models of the gallery's "people" phase.

Spec: ``15_p2a2_people.md`` section 3, with chapter 4's ``INTERFACE.md`` winning where they differ:
a list answers ``next_cursor``, ``total``, ``total_capped`` and ``total_unknown``; a person is an
entity and confirm and reject are claims, so a write that the spec gives ``expected_revision`` keeps
it; ids are wire ids. The photo models people share (``LibraryFilter``, ``LibrarySelection``,
``TimelinePhotos`` for ``GET {L}/people/{person_id}/photos``, ``ObjectCount``, ``KeptForModels``)
come from ``library_organise``; ``JobRef`` is ``JobRefWire``.
"""

from __future__ import annotations

import datetime as dt
from typing import Literal, Self

from pydantic import Field, model_validator

from src.domain.graph_served import GROUPS_MAX, OFTEN_WITH_MAX
from src.schemas.curation.library_organise import (
    FACE_ID,
    IMAGE_ID,
    MAX_SELECTION_IDS,
    PERSON_ID,
    CountedPage,
    LibraryFilter,
    LibraryResponse,
    LibrarySelection,
    LibraryWire,
    ObjectCount,
    PageQuery,
    TitledPageQuery,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.library_photo_detail import PhotoFaceWire
from src.schemas.curation.library_today import BirthDate
from src.schemas.curation.library_trash import KeptForModels
from src.schemas.curation.wire_base import StoredText


PersonSort = Literal['photos', 'name', 'recent']
FaceState = Literal['unassigned', 'suggested', 'assigned', 'confirmed']
GroupingMode = Literal['incremental', 'full']

OP_ID = 'op-9'
OTHER_PERSON_ID = '1a9e3c44-7d0b-4c43-8b0e-6f2f0d3b5c22'


# --- people -----------------------------------------------------------------


class PeopleQuery(TitledPageQuery):
    model_config = example(include_hidden=False, named=True, sort='photos', limit=100)

    include_hidden: bool = False
    named: bool | None = Field(default=None, description='True: named people only; false: unnamed.')
    sort: PersonSort = 'photos'


class PersonPhotosQuery(LibraryFilter, PageQuery):
    """``GET {L}/people/{person_id}/photos``: the person's photos narrowed by any other filter term
    (a `person` term adds a person who must be in the photo too), newest first."""

    model_config = example(place=['country:PT'], limit=100)


class PersonCard(LibraryResponse):
    model_config = example(
        person_id=PERSON_ID,
        name='Ana',
        hidden=False,
        photo_count=412,
        cover_url=f'/curation/projects/holiday/library/faces/{FACE_ID}/thumbnail',
        pinned=False,
    )

    person_id: str
    name: str | None = Field(description='Null while the person is unnamed.')
    hidden: bool
    photo_count: int
    cover_url: str | None = Field(
        description="The person's cover face crop; null for a person with no face picture, and while the in-app "
        'display action of faces is `blur` or `hide` (the crop is the covered subject whole).'
    )
    pinned: bool = Field(default=False, description='Pinned people are listed first.')


class People(CountedPage):
    model_config = page_example(people=[sample(PersonCard)])

    people: list[PersonCard]


class PersonRelationFact(LibraryResponse):
    """A person who is often in the photos with another one (the graph's `with` relation)."""

    model_config = example(
        person_id=OTHER_PERSON_ID, name='Rui', n_days=41, last_date=dt.date(2026, 8, 14).isoformat()
    )

    person_id: str
    name: str | None = Field(description='Null while the person is unnamed.')
    n_days: int = Field(ge=1, description='The days they were photographed together.')
    last_date: dt.date | None = Field(description='The last day they were photographed together.')


class GroupMemberFact(LibraryResponse):
    model_config = example(person_id=OTHER_PERSON_ID, name='Rui')

    person_id: str
    name: str | None = Field(description='Null while the person is unnamed.')


class GroupFact(LibraryResponse):
    """A social group the graph found: people who are photographed together on enough days over a long enough
    span. A group with a person the library's rules keep out is never served."""

    model_config = example(
        group_id='6f1b2a3c-0d4e-4f55-8a66-7b8c9d0e1f20',
        members=[sample(GroupMemberFact)],
        n_days=17,
    )

    group_id: str
    members: list[GroupMemberFact] = Field(
        description='Every live member (the person of the page too), named members first.'
    )
    n_days: int = Field(ge=1, description='The days the group was photographed together.')


class Person(PersonCard):
    """``GET {L}/people/{person_id}``: the card with the counts and the revision to edit against."""

    model_config = example(
        **sample(PersonCard),
        face_count=455,
        suggested_count=7,
        state='named',
        revision=4,
        birth_date=sample(BirthDate),
        age_years=7,
        often_with=[sample(PersonRelationFact)],
        groups=[sample(GroupFact)],
    )

    face_count: int
    suggested_count: int = Field(description='Faces in the review band, waiting for a yes or a no.')
    state: str = Field(description='The grouping state of the person, as the backend names it.')
    revision: int
    birth_date: BirthDate | None = Field(default=None, description='Null until the person sets it.')
    age_years: int | None = Field(
        default=None, ge=0, description='Today, from the birth date; null without a birth year.'
    )
    often_with: list[PersonRelationFact] = Field(
        default_factory=list,
        max_length=OFTEN_WITH_MAX,
        description='The people most often photographed with this one, most first; never a person a '
        'rule keeps out. `[]` before the first graph build.',
    )
    groups: list[GroupFact] = Field(
        default_factory=list,
        max_length=GROUPS_MAX,
        description='The groups this person is in, the one with most days first; never a group with a '
        'person a rule keeps out. `[]` before the first graph build.',
    )


class PersonPatch(LibraryWire):
    model_config = example(name='Ana Maria', expected_revision=4)

    name: StoredText | None = Field(default=None, min_length=1, max_length=200)
    hidden: bool | None = None
    cover_face_id: str | None = None
    birth_date: BirthDate | None = Field(
        default=None, description='A date sets it; an explicit null clears it.'
    )
    pinned: bool | None = Field(default=None, description='Pin or unpin: pinned people come first.')
    expected_revision: int = Field(description='The `revision` edited against; 409 on a mismatch.')

    @model_validator(mode='after')
    def _changes_something(self) -> Self:
        unset = (
            self.name is None
            and self.hidden is None
            and self.cover_face_id is None
            and self.pinned is None
        )
        if unset and 'birth_date' not in self.model_fields_set:
            raise ValueError('give name, hidden, cover_face_id, birth_date or pinned')
        return self


# --- faces ------------------------------------------------------------------


class FacesQuery(PageQuery):
    model_config = example(state='confirmed', limit=100)

    state: FaceState | None = None


class FaceCard(LibraryResponse):
    model_config = example(
        face_id=FACE_ID,
        image_id=IMAGE_ID,
        thumbnail_url=f'/curation/projects/holiday/library/faces/{FACE_ID}/thumbnail',
        score=0.91,
        state='confirmed',
        quality=0.88,
    )

    face_id: str
    image_id: str
    thumbnail_url: str
    score: float | None = Field(
        description='How close the face is to the person; null when unscored.'
    )
    state: FaceState
    quality: float | None


class Faces(CountedPage):
    """Faces of a person; the suggestions route answers the review band, highest score first."""

    model_config = page_example(faces=[sample(FaceCard)])

    faces: list[FaceCard]


class FaceThumbnailQuery(LibraryWire):
    model_config = example(size=160)

    size: int = Field(default=160, ge=32, le=512, description='Edge of the square crop in pixels.')
    c: str | None = Field(
        default=None,
        max_length=64,
        description='The photo content cache key the served url carries: a cache key only, the server ignores it.',
    )


FaceSource = Literal['faces', 'suggestions']


class FaceSelect(LibraryWire):
    """Every face of a list the person sees, chosen by the list instead of by id ("Select all 4,200"),
    less the faces the person turned off. The server reads the faces itself, so no id travels."""

    model_config = example(source='suggestions', state=None, except_face_ids=[FACE_ID])

    source: FaceSource = Field(
        description="`faces`: the person's faces (`state` narrows them); `suggestions`: the review band."
    )
    state: FaceState | None = Field(
        default=None, description='The state asked of `faces`; refused with `suggestions`.'
    )
    except_face_ids: list[str] = Field(default_factory=list, max_length=MAX_SELECTION_IDS)

    @model_validator(mode='after')
    def _state_belongs_to_faces(self) -> Self:
        if self.source == 'suggestions' and self.state is not None:
            raise ValueError('state narrows the faces of a person, not its suggestions')
        return self


class FaceBatch(LibraryWire):
    """The faces of a bulk act on a person's faces: by id, or by `select` (the whole list). A `dry_run`
    writes nothing and answers the counts the act would have; the write that follows a `select` sends
    the `n_faces` seen as `expected_count` (409 `confirm_mismatch` when the list changed)."""

    face_ids: list[str] | None = Field(default=None, min_length=1, max_length=MAX_SELECTION_IDS)
    select: FaceSelect | None = None
    dry_run: bool = False
    expected_count: int | None = Field(default=None, ge=0)

    @model_validator(mode='after')
    def _one_way_to_name_the_faces(self) -> Self:
        if (self.face_ids is None) == (self.select is None):
            raise ValueError('give face_ids or select, one of the two')
        if self.select is None and self.expected_count is not None:
            raise ValueError('expected_count belongs to select')
        if self.select is not None and not self.dry_run and self.expected_count is None:
            raise ValueError('expected_count is required with select unless dry_run')
        return self


class FaceActRequest(FaceBatch):
    """``POST {L}/people/{person_id}/faces/confirm`` and ``/reject``."""

    model_config = example(face_ids=[FACE_ID])


class FaceMoveRequest(FaceBatch):
    """``POST {L}/people/{person_id}/faces/move``: faces the person holds go to `into_person_id`."""

    model_config = example(face_ids=[FACE_ID], into_person_id=OTHER_PERSON_ID)

    into_person_id: str


class PeopleWriteResponse(LibraryResponse):
    model_config = example(
        n_faces=3, n_photos=3, n_skipped=0, dry_run=False, person_id=PERSON_ID, op_id=OP_ID
    )

    n_faces: int = Field(description='The faces the act changes (a dry run: would change).')
    n_photos: int = Field(description='The photos those faces are in.')
    n_skipped: int = Field(
        description='Faces named and left as they are: already so, so no claim is written for them.'
    )
    dry_run: bool
    person_id: str = Field(
        description='The person acted on: the one the faces are confirmed to, refused by or, for a move, taken to.'
    )
    op_id: str | None = Field(
        description='The recorded operation (undo it by id); null for a dry run.'
    )


class PeopleMergeRequest(LibraryWire):
    """``POST {L}/people/merge``: ``person_ids`` are merged into ``into_person_id``;
    ``expected_revisions`` is the revision seen of every person named."""

    model_config = example(
        person_ids=[OTHER_PERSON_ID],
        into_person_id=PERSON_ID,
        expected_revisions={OTHER_PERSON_ID: 2, PERSON_ID: 4},
    )

    person_ids: list[str] = Field(min_length=1, max_length=100)
    into_person_id: str
    expected_revisions: dict[str, int]

    @model_validator(mode='after')
    def _every_person_has_a_revision(self) -> Self:
        named = {*self.person_ids, self.into_person_id}
        if set(self.expected_revisions) != named:
            raise ValueError('expected_revisions must name every person of the merge, and no other')
        return self


class SplitRequest(LibraryWire):
    """``POST {L}/people/{person_id}/split``."""

    model_config = example(face_ids=[FACE_ID], new_name='Ana (child)')

    face_ids: list[str] = Field(min_length=1, max_length=MAX_SELECTION_IDS)
    new_name: StoredText | None = Field(default=None, min_length=1, max_length=200)


class SplitResponse(LibraryResponse):
    model_config = example(person=sample(Person), new_person=sample(Person))

    person: Person
    new_person: Person


class ForgetRequest(LibraryWire):
    """``POST {L}/people/{person_id}/forget``: needs the count the person saw unless a dry run."""

    model_config = example(dry_run=True, confirm_count=None)

    dry_run: bool = False
    confirm_count: int | None = Field(default=None, ge=0)

    @model_validator(mode='after')
    def _confirmed(self) -> Self:
        if not self.dry_run and self.confirm_count is None:
            raise ValueError('confirm_count is required unless dry_run')
        return self


class ForgetResponse(LibraryResponse):
    """The dry-run counts of "forget this person", or the erasure job that does it."""

    model_config = example(
        dry_run=True,
        n_faces=455,
        n_photos=412,
        n_rules=1,
        n_memories=3,
        kept_for_models=sample(KeptForModels),
        job_id=None,
    )

    dry_run: bool
    n_faces: int
    n_photos: int
    n_rules: int
    n_memories: int
    kept_for_models: KeptForModels
    job_id: str | None = Field(description='Null on a dry run.')


# --- grouping ---------------------------------------------------------------


class GroupingRunRequest(LibraryWire):
    """``POST {L}/people/grouping/runs``: answers a ``JobRefWire``."""

    model_config = example(mode='incremental')

    mode: GroupingMode = 'incremental'


class GroupingStatus(LibraryResponse):
    model_config = example(
        last_run_at='2026-11-20T09:00:00Z',
        faces_total=5200,
        faces_total_capped=False,
        faces_unassigned=140,
        faces_unassigned_capped=False,
        faces_unassigned_unknown=False,
        thresholds={'assign': 0.62, 'suggest': 0.5},
        model='arcface',
    )

    last_run_at: str | None
    faces_total: int
    faces_total_capped: bool
    """At least ``faces_total`` faces (the count stops at the list cap)."""
    faces_unassigned: int
    faces_unassigned_capped: bool
    faces_unassigned_unknown: bool
    """The count did not finish inside its time budget: ``faces_unassigned`` means nothing."""
    thresholds: dict[str, float]
    model: str


class ReviewCounts(LibraryResponse):
    """``GET {L}/people/review_counts``: what waits for the person; each count equals the list it
    opens, with the same cap."""

    model_config = example(
        unnamed_people=18,
        unnamed_people_capped=False,
        unnamed_people_unknown=False,
        review_faces=140,
        review_faces_capped=False,
        review_faces_unknown=False,
        review_person_id=PERSON_ID,
        unassigned_faces=2300,
        unassigned_faces_capped=False,
        unassigned_faces_unknown=False,
    )

    unnamed_people: int = Field(ge=0, description='People with faces and no name.')
    unnamed_people_capped: bool = Field(description='At least `unnamed_people`.')
    unnamed_people_unknown: bool = Field(description='The count timed out; it means nothing.')
    review_faces: int = Field(
        ge=0, description='Faces in the review band, waiting for a yes or no.'
    )
    review_faces_capped: bool
    review_faces_unknown: bool
    review_person_id: str | None = Field(
        default=None,
        description='The first listed person (most photos first) with faces in the review band: '
        'where the banner link opens. Null when none, or when the read ran over its time budget.',
    )
    unassigned_faces: int = Field(ge=0, description='Faces that belong to no person yet.')
    unassigned_faces_capped: bool
    unassigned_faces_unknown: bool


# --- a face drawn by hand ----------------------------------------------------


class PhotoFaceDrawRequest(LibraryWire):
    """``POST {L}/photos/{image_id}/faces``: a face the detector missed, drawn by the person and
    given to an existing person or a new name."""

    model_config = example(box=[0.05, 0.6, 0.15, 0.78], person_id=PERSON_ID)

    box: list[float] = Field(
        min_length=4, max_length=4, description='Normalized x1, y1, x2, y2 of the displayed photo.'
    )
    person_id: str | None = None
    name: StoredText | None = Field(
        default=None, min_length=1, max_length=200, description='A new person.'
    )

    @model_validator(mode='after')
    def _a_box_and_one_person(self) -> Self:
        x1, y1, x2, y2 = self.box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError('box must be x1 < x2 and y1 < y2, inside 0 to 1')
        if (self.person_id is None) == (self.name is None):
            raise ValueError('give person_id or name, not both and not neither')
        return self


class PhotoFaceDrawn(LibraryResponse):
    """The face a person drew. It is human-confirmed: regrouping never moves it."""

    model_config = example(
        face=sample(PhotoFaceWire),
        person=sample(PersonCard),
        has_vector=False,
        sentence='Saved. This face has no match data, so it is not used to find more of Ana.',
        op_id=OP_ID,
    )

    face: PhotoFaceWire
    person: PersonCard
    has_vector: bool = Field(description='False when the engine found no landmarks in the box.')
    sentence: str = Field(
        description='Served, shown as it is: who the face was added to, or what to know when it has no vector.'
    )
    op_id: str = Field(description='The recorded operation (undo it by id).')


# --- send to project --------------------------------------------------------


class ExistingProjectTarget(LibraryWire):
    model_config = example(slug='cars')

    slug: str


class NewProject(LibraryWire):
    model_config = example(slug='cars', display_name='Cars')

    slug: str
    display_name: StoredText


class NewProjectTarget(LibraryWire):
    model_config = example(new=sample(NewProject))

    new: NewProject


class SendToProjectRequest(LibraryWire):
    """``POST {L}/send_to_project``: copy a selection into a workspace project."""

    model_config = example(
        selection=sample(LibrarySelection),
        target={'slug': 'cars'},
        include_items=True,
        dry_run=True,
    )

    selection: LibrarySelection
    target: ExistingProjectTarget | NewProjectTarget
    include_items: bool = True
    dry_run: bool = False


class SendToProjectResponse(LibraryResponse):
    """The dry-run counts of a send, or the copy job."""

    model_config = example(
        dry_run=True,
        n_photos=120,
        n_items=180,
        n_video_stills=14,
        n_still_boxes=31,
        classes=[sample(ObjectCount)],
        n_left_out_by_rules=0,
        n_left_out_trashed=0,
        job_id=None,
    )

    dry_run: bool
    n_photos: int = Field(description='Photos the target does not hold yet (a video is never one).')
    n_items: int
    n_video_stills: int = Field(
        default=0,
        description='Kept stills of the selected videos that hold boxes: each is sent as a photo.',
    )
    n_still_boxes: int = Field(
        default=0, description='Boxes on those stills: each becomes an item in the target.'
    )
    classes: list[ObjectCount] = Field(
        description='Classes by name of the items the copy brings: the photos objects and the stills boxes.'
    )
    n_left_out_by_rules: int = Field(
        default=0, description='Photos left out by rules; 0 until the rules of chapter 5 exist.'
    )
    n_left_out_trashed: int = Field(
        default=0, description='Photos of the selection that are in the trash: never sent.'
    )
    job_id: str | None = Field(description='Null on a dry run.')


class SendToProjectJobResult(LibraryResponse):
    """The ``result`` of the send job."""

    model_config = example(
        n_photos_copied=120,
        n_photos_failed=0,
        n_items_copied=180,
        n_classes_copied=3,
        n_left_out_by_rules=0,
        n_video_stills_copied=14,
        n_still_items_copied=31,
        n_video_stills_failed=0,
    )

    n_photos_copied: int
    n_photos_failed: int = Field(
        default=0, description='Photos of the selection that could not be copied.'
    )
    n_items_copied: int
    n_classes_copied: int
    n_left_out_by_rules: int = Field(
        description=(
            'Photos and videos left out of the send: by the library rules, or hidden, moved to'
            ' the trash or erased after the send was asked for.'
        )
    )
    n_video_stills_copied: int = Field(
        default=0, description='Kept stills of videos now in the target with their boxes as items.'
    )
    n_still_items_copied: int = Field(
        default=0, description='Items made from the boxes of those stills.'
    )
    n_video_stills_failed: int = Field(
        default=0,
        description='Stills that could not be landed, ingested or indexed (each is in the log with its reason).',
    )


WIRE_MODELS = collect_wire_models(__name__, globals(), frozenset({FaceBatch}))
