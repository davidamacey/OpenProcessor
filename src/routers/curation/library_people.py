"""Curation router sub-module: the people of a library (``{L}`` is ``/library`` of a project).

``GET {L}/people`` lists the people with a photo, ``GET {L}/people/{person_id}`` is one person's page,
``.../faces`` and ``.../suggestions`` list its faces and the faces waiting for a yes or a no, and
``GET {L}/faces/{face_id}/thumbnail`` serves a face crop. Thin adapters over
:mod:`src.services.library.people`; every route needs a library project (409 ``project_not_library``).
A person merged into another answers as the person it was merged into; a forgotten one is 404.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query, Response

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.session import async_session_factory
from src.routers.curation._common import router
from src.routers.curation._cursor_params import cursor_refused
from src.routers.curation._derived_send import send_derived
from src.schemas.curation.library_people import (
    Faces,
    FacesQuery,
    FaceThumbnailQuery,
    People,
    PeopleQuery,
    Person,
)
from src.services.curation.image_serving import derived_photo, find_photo
from src.services.curation.list_cursor import CursorError
from src.services.library.people import faces, listing
from src.services.library.scope import require_library
from src.services.rejections import rejection


TAG = 'Library people'
LIBRARY = [Depends(require_library)]
# the crop is written once under a key of the box and size, so its bytes at a URL never change
_THUMBNAIL_HEADERS = {'Cache-Control': 'public, max-age=31536000, immutable'}


@router.get('/library/people', response_model=People, tags=[TAG], dependencies=LIBRARY)
async def list_people(session: DbSessionDep, q: Annotated[PeopleQuery, Query()]) -> People:
    """The people with at least one photo, most photos first (or by name, or most recently changed).
    A person whose faces were all moved away is not listed; its id still answers."""
    try:
        return await listing.list_people(session, current_project_id(), q)
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.get('/library/people/{person_id}', response_model=Person, tags=[TAG], dependencies=LIBRARY)
async def get_person(person_id: str, session: DbSessionDep) -> Person:
    """One person with its face counts and the `revision` to edit against. A person merged into
    another answers as that one; 404 for a deleted or forgotten person."""
    return await listing.person_detail(session, current_project_id(), person_id)


@router.get(
    '/library/people/{person_id}/faces', response_model=Faces, tags=[TAG], dependencies=LIBRARY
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
    dependencies=LIBRARY,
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
async def get_face_thumbnail(face_id: str, q: Annotated[FaceThumbnailQuery, Query()]) -> Response:
    """The crop of one face, a square-ish JPEG with a margin around the box, at most `size` pixels
    long. Written once on its first request and kept; no database session is open while the image
    engine works, a busy engine answers 503 with `Retry-After`."""
    project = current_project_id()
    try:
        wanted = faces.face_uuid(face_id)
    except ValueError:
        raise rejection(404, 'not_found', f'no face {face_id!r} in this library') from None
    async with async_session_factory()() as session:
        found, image_id = await faces.face_crop(session, project, wanted)
        photo = derived_photo(await find_photo(session, project, image_id))
    return await send_derived(
        faces.crop_key(photo, found, q.size),
        photo.image_path,
        _THUMBNAIL_HEADERS,
        'face crop render failed',
    )
