"""The owner's side of sharing: ``{L}`` is ``/curation/projects/{project}/library``.

Album shares and their grants, links, partners and shared-people links of one library, for the
library's owner. Each lane of chapter 15 appends its own routes (``INTERFACE.md`` section 11).
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Request, Response

from src.config.curation_accessors import base_curation_config
from src.config.project_context import current_project_id
from src.core.auth import request_context
from src.core.db_session import DbSessionDep
from src.routers.curation.library_people import FACES_ON
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.sharing import (
    AlbumShare,
    AlbumShareSettings,
    GrantCreate,
    GrantEdit,
    PersonLinks,
    ShareChoices,
    ShareOptout,
)
from src.services.library.scope import require_library
from src.services.sharing import albums, people


router = APIRouter(prefix='/library', tags=['Sharing'], dependencies=[Depends(require_library)])

# --- album shares (lane L-AL): who an album is shared with, and what they may do ---


@router.get('/shares/choices', response_model=ShareChoices)
async def get_share_choices() -> ShareChoices:
    """What the share dialog offers in this library: the roles, the details choices (each with whether the
    library's location policy allows it), the expiries, every bound, and the address links are built from."""
    return await albums.share_choices()


@router.get('/albums/{album_id}/share', response_model=AlbumShare)
async def get_album_share(album_id: str) -> AlbumShare:
    """The share of an album: its settings, who it is shared with and what it leaves out. An album that is
    not shared is answered with the default settings and no grants (`shared` false)."""
    return await albums.read_share(current_project_id(), album_id)


@router.put('/albums/{album_id}/share', response_model=AlbumShare)
async def put_album_share(album_id: str, body: AlbumShareSettings, request: Request) -> AlbumShare:
    """Set what everyone the album is shared with is allowed (details, download, comments). The first call
    shares the album with nobody. 422 `share_details_refused` for a choice the location policy does not allow."""
    return await albums.put_settings(current_project_id(), album_id, body, request_context(request))


@router.post('/albums/{album_id}/share/grants', response_model=AlbumShare)
async def post_album_grant(album_id: str, body: GrantCreate, request: Request) -> AlbumShare:
    """Share the album with a person or a group as viewer, contributor or editor. Someone who has a grant
    already gets the new role. 422 `share_self`, `share_unknown_user`."""
    return await albums.add_grant(current_project_id(), album_id, body, request_context(request))


@router.patch('/albums/{album_id}/share/grants/{grant_id}', response_model=AlbumShare)
async def patch_album_grant(
    album_id: str, grant_id: uuid.UUID, body: GrantEdit, request: Request
) -> AlbumShare:
    """Change a role; it holds at the person's next request."""
    return await albums.edit_grant(
        current_project_id(), album_id, grant_id, body, request_context(request)
    )


@router.delete('/albums/{album_id}/share/grants/{grant_id}', response_model=AlbumShare)
async def delete_album_grant(album_id: str, grant_id: uuid.UUID, request: Request) -> AlbumShare:
    """The person or group loses the album at once."""
    return await albums.remove_grant(
        current_project_id(), album_id, grant_id, request_context(request)
    )


@router.delete('/albums/{album_id}/share', status_code=204)
async def delete_album_share(album_id: str, request: Request) -> Response:
    """Stop sharing the album: its grants, links, activity and who-added-what go with the share."""
    await albums.stop_sharing(current_project_id(), album_id, request_context(request))
    return Response(status_code=204)


# --- shared people (lane L-SP): the links of a person of this library to persons of libraries shared with it ---


@router.get('/people/{person_id}/links', response_model=PersonLinks, dependencies=FACES_ON)
async def get_person_links(person_id: str) -> PersonLinks:
    """The links this person may have to a person of a library shared with you: each carries the owner, the
    state and a picture of a photo that share shows, never a name or score of the other person. `sentence`
    says why there is nothing to propose."""
    return await people.person_links(
        current_project_id(), person_id, base_curation_config().api_prefix
    )


@router.post(
    '/people/{person_id}/links/find',
    status_code=202,
    response_model=JobRefWire,
    dependencies=FACES_ON,
)
async def find_person_links(person_id: str, session: DbSessionDep) -> JobRefWire:
    """Queue the search for this person in the libraries shared with you. 409 `job_busy` while it runs."""
    return await people.start_find(session, current_project_id(), person_id)


@router.post(
    '/people/{person_id}/links/{link_id}/accept', response_model=PersonLinks, dependencies=FACES_ON
)
async def accept_person_link(person_id: str, link_id: str, request: Request) -> PersonLinks:
    """Say the person is the same: your name for them is shown in photos of that library shared with you."""
    return await _decide(request, person_id, link_id, 'accepted')


@router.post(
    '/people/{person_id}/links/{link_id}/refuse', response_model=PersonLinks, dependencies=FACES_ON
)
async def refuse_person_link(person_id: str, link_id: str, request: Request) -> PersonLinks:
    """Say the person is not the same: the pair is not proposed again."""
    return await _decide(request, person_id, link_id, 'refused')


@router.delete(
    '/people/{person_id}/links/{link_id}', response_model=PersonLinks, dependencies=FACES_ON
)
async def undo_person_link(person_id: str, link_id: str, request: Request) -> PersonLinks:
    """Undo an accept or a refusal: the link is a proposal again and your name is no longer shown."""
    return await _decide(request, person_id, link_id, 'proposed')


@router.put('/people/{person_id}/share_optout', response_model=PersonLinks, dependencies=FACES_ON)
async def put_share_optout(person_id: str, body: ShareOptout) -> PersonLinks:
    """Mark a person of this library never-share (or take the mark off): they are never proposed to anyone and
    every link to them ends at once."""
    project = current_project_id()
    await people.set_never_share(project, person_id, body.never_share)
    return await people.person_links(project, person_id, base_curation_config().api_prefix)


async def _decide(request: Request, person_id: str, link_id: str, to_state: str) -> PersonLinks:
    project = current_project_id()
    await people.decide_link(project, person_id, link_id, to_state, request_context(request))
    return await people.person_links(project, person_id, base_curation_config().api_prefix)
