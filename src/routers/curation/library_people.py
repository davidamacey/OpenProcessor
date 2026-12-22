"""Curation router sub-module: the people of a library (``{L}`` is ``/library`` of a project).

``GET {L}/people`` lists the people with a photo, ``GET {L}/people/{person_id}`` is one person's page,
``.../faces`` and ``.../suggestions`` list its faces and the faces waiting for a yes or a no, and
``GET {L}/faces/{face_id}/thumbnail`` serves a face crop. ``PATCH`` a person names, hides and sets its
cover, ``POST .../merge``, ``.../split``, ``.../faces/confirm``, ``.../faces/reject`` and ``.../faces/move`` change who is
who; each is one operation the library's undo takes back. ``POST .../forget`` counts and starts the
erasure job of a person. ``POST .../people/import_regions`` reads the names photo files gave their faces. Thin adapters over
:mod:`src.services.library.people`; every route needs a library project (409 ``project_not_library``).
A person merged into another answers as the person it was merged into; a forgotten one is 404.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query, Response

from src.config.project_context import current_project_id
from src.core.cache_headers import KEYED_PRIVATE
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.db.queries.item_filter import FilterNotMovedError
from src.db.session import async_session_factory, project_tx
from src.domain.wire_ids import parse_wire
from src.routers.curation._common import router
from src.routers.curation._cursor_params import cursor_refused
from src.routers.curation._derived_send import send_derived
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_moment import MomentPhotos
from src.schemas.curation.library_people import (
    FaceActRequest,
    FaceMoveRequest,
    Faces,
    FacesQuery,
    FaceThumbnailQuery,
    ForgetRequest,
    ForgetResponse,
    GroupingRunRequest,
    GroupingStatus,
    People,
    PeopleMergeRequest,
    PeopleQuery,
    PeopleWriteResponse,
    Person,
    PersonPatch,
    PersonPhotosQuery,
    PhotoFaceDrawn,
    PhotoFaceDrawRequest,
    ReviewCounts,
    SplitRequest,
    SplitResponse,
)
from src.services.curation.image_serving import derived_photo, find_photo
from src.services.curation.list_cursor import CursorError
from src.services.library.metadata import face_regions
from src.services.library.people import (
    edits,
    face_purge,
    face_switch,
    faces,
    faces_drawn,
    forget,
    grouping,
    listing,
    photos,
    review_counts,
)
from src.services.library.scope import require_library
from src.services.privacy.cover_redaction import faces_covered
from src.services.rejections import rejection


TAG = 'Library people'
LIBRARY = [Depends(require_library)]


async def _require_faces_on(session: DbSessionDep) -> None:
    await face_switch.require_faces_on(session, current_project_id())


FACES_ON = [*LIBRARY, Depends(_require_faces_on)]
"""The library guard, then face recognition on for this library (409 `faces_off` while it is off). The
grouping status, the forget of a person, a face crop and the purge need no recognition: they stay on `LIBRARY`."""
# the crop is written once under a key of the box and size, so its bytes at a URL never change
_THUMBNAIL_HEADERS = {'Cache-Control': KEYED_PRIVATE}


@router.get('/library/people', response_model=People, tags=[TAG], dependencies=FACES_ON)
async def list_people(session: DbSessionDep, q: Annotated[PeopleQuery, Query()]) -> People:
    """The people with at least one photo, most photos first (or by name, or most recently changed);
    `q` keeps those whose name has a word beginning with each typed word, ignoring case and accents.
    A person whose faces were all moved away is not listed; its id still answers."""
    try:
        return await listing.list_people(session, current_project_id(), q)
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.post('/library/people/merge', response_model=Person, tags=[TAG], dependencies=FACES_ON)
async def merge_people(body: PeopleMergeRequest) -> Person:
    """Merge `person_ids` into `into_person_id`; every person is checked against its revision
    (409 `revision_conflict`) and a person being forgotten is 409 `in_use`. One operation; undo gives
    each person its faces back."""
    return await edits.merge_people(current_project_id(), body)


# the grouping routes are declared before `/library/people/{person_id}`, which would take `grouping`
# for a person id
@router.post(
    '/library/people/grouping/runs',
    status_code=202,
    response_model=JobRefWire,
    tags=[TAG],
    dependencies=FACES_ON,
)
async def start_grouping_run(
    body: GroupingRunRequest, session: DbSessionDep, _job_key: JobStartKey = None
) -> JobRefWire:
    """Queue a grouping run: `full` regroups every face into people, `incremental` places the faces
    ingest left pending, and on a library with no person yet an `incremental` request runs the full
    grouping (the answer's `kind` says which ran). Named people and the answers a person gave are kept.
    409 `job_busy` while one runs."""
    return await grouping.start_run(session, current_project_id(), body)


@router.get(
    '/library/people/grouping/status',
    response_model=GroupingStatus,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_grouping_status(session: DbSessionDep) -> GroupingStatus:
    """The faces, how many no person holds, when grouping last finished, the cosine thresholds
    (`assign`: a face joins a person by itself from here; `suggest`: a "same person?" question from
    here up to it) and the face model."""
    return await grouping.status(session, current_project_id())


@router.get(
    '/library/people/review_counts', response_model=ReviewCounts, tags=[TAG], dependencies=FACES_ON
)
async def get_review_counts(session: DbSessionDep) -> ReviewCounts:
    """What waits for the person: the unnamed people, the faces in the review band and the faces no
    person holds. Each count equals the total of the list it opens (capped as that list is; `*_unknown`
    says a count ran over its time budget)."""
    return await review_counts.review_counts(session, current_project_id())


@router.get('/library/people/{person_id}', response_model=Person, tags=[TAG], dependencies=FACES_ON)
async def get_person(person_id: str, session: DbSessionDep) -> Person:
    """One person with its face counts and the `revision` to edit against. A person merged into
    another answers as that one; 404 for a deleted or forgotten person."""
    return await listing.person_detail(session, current_project_id(), person_id)


@router.patch(
    '/library/people/{person_id}', response_model=Person, tags=[TAG], dependencies=FACES_ON
)
async def patch_person(person_id: str, body: PersonPatch) -> Person:
    """Name, hide or unhide, and set the cover (one of the person's faces) in one operation, edited
    against `expected_revision` (409 `revision_conflict`)."""
    return await edits.edit_person(current_project_id(), person_id, body)


@router.post(
    '/library/people/purge', response_model=ForgetResponse, tags=[TAG], dependencies=LIBRARY
)
async def purge_faces(body: ForgetRequest, _job_key: JobStartKey = None) -> ForgetResponse:
    """Remove every face and person face recognition found in this library: the "Remove faces found so
    far" of a library whose face recognition is off. A dry run serves the face count (`n_faces`) the
    person confirms by sending it back as `confirm_count`; without `dry_run` the answer carries the
    `job_id` of the erasure job (subject `faces_all`, this library only). 409 `faces_on` while face
    recognition is on, 409 `confirm_mismatch` when the faces are not the number confirmed."""
    return await face_purge.purge_faces(current_project_id(), body)


@router.post(
    '/library/people/import_regions', response_model=JobRefWire, tags=[TAG], dependencies=FACES_ON
)
async def import_face_regions(session: DbSessionDep) -> JobRefWire:
    """Read the names photo files gave their faces (Metadata Working Group regions of the file or its
    sidecar) for every photo of the library and turn them into people: a region matched to a detected
    face confirms it to the person of that name, an unmatched one becomes a face of its own. Answers
    the job; 409 `validation_failed` (the sentence says the setting is off) while the library setting
    `face_regions_import` is off, 409 `job_busy` while a read runs. A second run changes nothing."""
    return await face_regions.start_import(session, current_project_id())


@router.post(
    '/library/people/{person_id}/faces/confirm',
    response_model=PeopleWriteResponse,
    tags=[TAG],
    dependencies=FACES_ON,
)
async def confirm_faces(person_id: str, body: FaceActRequest) -> PeopleWriteResponse:
    """Say these faces are this person: a later grouping run keeps them there. The faces are `face_ids` or
    a whole list (`select`, less `except_face_ids`, at most 5,000; the write sends the `n_faces` its
    `dry_run` answered as `expected_count`, 409 `confirm_mismatch` when the list changed). A `dry_run`
    writes nothing and answers the counts; a face the person already confirmed is left (`n_skipped`)."""
    return await edits.decide_faces(current_project_id(), person_id, body, confirm=True)


@router.post(
    '/library/people/{person_id}/faces/reject',
    response_model=PeopleWriteResponse,
    tags=[TAG],
    dependencies=FACES_ON,
)
async def reject_faces(person_id: str, body: FaceActRequest) -> PeopleWriteResponse:
    """Say these faces are not this person: no grouping run puts them back. The faces and the `dry_run`
    are those of the confirm."""
    return await edits.decide_faces(current_project_id(), person_id, body, confirm=False)


@router.post(
    '/library/people/{person_id}/faces/move',
    response_model=PeopleWriteResponse,
    tags=[TAG],
    dependencies=FACES_ON,
)
async def move_faces(person_id: str, body: FaceMoveRequest) -> PeopleWriteResponse:
    """Move faces the person holds (or is suggested) to `into_person_id`: they leave the person for good
    and are confirmed there, in one operation the undo takes back. The faces and the `dry_run` are those
    of the confirm; 422 for a face the person does not hold or the same person twice."""
    return await edits.move_faces(current_project_id(), person_id, body)


@router.post(
    '/library/people/{person_id}/split',
    response_model=SplitResponse,
    tags=[TAG],
    dependencies=FACES_ON,
)
async def split_person(person_id: str, body: SplitRequest) -> SplitResponse:
    """Move faces of the person to a new person (named `new_name` when given); 422 for a face the
    person does not hold."""
    return await edits.split_person(current_project_id(), person_id, body)


@router.post(
    '/library/people/{person_id}/forget',
    response_model=ForgetResponse,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def forget_person(
    person_id: str, body: ForgetRequest, _job_key: JobStartKey = None
) -> ForgetResponse:
    """Forget a person: its faces and their vectors and files go, the photos and their other faces
    stay, and the smart albums that name it stop matching. `dry_run` answers the counts; the write
    needs `confirm_count` (the face count seen, 409 `confirm_mismatch` when it changed) and answers
    the erasure job (`job_id`). 409 `in_use` while a forget of the person runs; 404 afterwards."""
    return await forget.forget_person(current_project_id(), person_id, body)


@router.get(
    '/library/people/{person_id}/photos',
    response_model=MomentPhotos,
    tags=[TAG],
    dependencies=FACES_ON,
)
async def list_person_photos(
    person_id: str, session: DbSessionDep, q: Annotated[PersonPhotosQuery, Query()]
) -> MomentPhotos:
    """The photos that hold a face of the person (a merged person lists the photos of the person it
    was merged into), newest first, narrowed by any other filter term. `bucket` is empty: it is one
    list."""
    try:
        return await photos.list_person_photos(session, current_project_id(), person_id, q)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    except (ValueError, FilterNotMovedError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    '/library/people/{person_id}/faces', response_model=Faces, tags=[TAG], dependencies=FACES_ON
)
async def list_person_faces(
    person_id: str, session: DbSessionDep, q: Annotated[FacesQuery, Query()]
) -> Faces:
    """The faces of the person (`assigned` and `confirmed`, or the one `state` asked for)."""
    try:
        return await faces.list_person_faces(session, current_project_id(), person_id, q)
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.get(
    '/library/people/{person_id}/suggestions',
    response_model=Faces,
    tags=[TAG],
    dependencies=FACES_ON,
)
async def list_person_suggestions(
    person_id: str, session: DbSessionDep, q: Annotated[FacesQuery, Query()]
) -> Faces:
    """The faces that may be the person, highest score first: the review band's questions."""
    try:
        return await faces.list_suggestions(session, current_project_id(), person_id, q)
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.get(
    '/library/faces/{face_id}/thumbnail',
    response_class=Response,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_face_thumbnail(
    face_id: str,
    q: Annotated[FaceThumbnailQuery, Query()],
) -> Response:
    """The crop of one face, a square-ish JPEG with a margin around the box, at most `size` pixels
    long. Written once on its first request and kept; no database session is open while the image
    engine works, a busy engine answers 503 with `Retry-After`. While the in-app display action of faces
    is `blur` or `hide` the crop is the covered subject whole: 404 `not_found`."""
    project = current_project_id()
    wanted = parse_wire(face_id)
    if wanted is None:
        raise rejection(404, 'not_found', f'no face {face_id!r} in this library')
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            covered = await faces_covered(session, project)
        if covered:
            raise rejection(
                404, 'not_found', 'face pictures are not shown while faces are blurred or covered'
            )
        found, image_id = await faces.face_crop(session, project, wanted)
        photo = faces.face_source(
            derived_photo(await find_photo(session, project, image_id)), found
        )
    return await send_derived(
        faces.crop_key(photo, found, q.size),
        photo.image_path,
        _THUMBNAIL_HEADERS,
        'face crop render failed',
        locked=photo.locked,
    )


@router.post(
    '/library/photos/{image_id}/faces',
    response_model=PhotoFaceDrawn,
    tags=[TAG],
    dependencies=FACES_ON,
)
async def draw_face(image_id: str, body: PhotoFaceDrawRequest) -> PhotoFaceDrawn:
    """Add a face the detector missed: a box drawn on the photo, given to an existing person
    (`person_id`) or to a new one (`name`). The engine looks for the face in the box; its vector is
    stored when it finds one, and `has_vector` is false (with a `sentence`) when it does not: the face is
    kept and named either way. The face is the person's own, so no regrouping moves it. One operation
    (`op_id`): its undo removes the face. 404 for an unknown photo or person, 409 `in_use` while the
    person is being forgotten, 409 `face_exists` (naming the person, if any) when the box lies on a face
    the photo already holds (overlap of at least one half), 422 for a box outside the photo."""
    return await faces_drawn.draw_face(current_project_id(), image_id, body)
