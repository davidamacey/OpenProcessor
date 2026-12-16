"""The owner's side of sharing: ``{L}`` is ``/curation/projects/{project}/library``.

Album shares and their grants, links, partners and shared-people links of one library, for the
library's owner. Each lane of chapter 15 appends its own routes (``INTERFACE.md`` section 11).
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query, Request, Response

from src.config.curation_accessors import base_curation_config
from src.config.project_context import current_project_id
from src.core.auth import PrincipalDep, request_context
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.core.sign_in_settings import password_min_length_for
from src.routers.curation._cursor_params import CursorQ
from src.routers.curation._project_deps import require_project_owner
from src.routers.curation.library_people import FACES_ON
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_organise import LibraryOpResponse
from src.schemas.curation.sharing import (
    AlbumShare,
    AlbumShareSettings,
    GrantCreate,
    GrantEdit,
    LinkCreate,
    LinkEdit,
    LinkUploads,
    PartnerCreate,
    PartnerEdit,
    PartnerShare,
    PartnerShares,
    PersonLinks,
    ShareChoices,
    ShareLink,
    ShareLinkCreated,
    ShareLinks,
    ShareOptout,
)
from src.services.library.scope import require_library
from src.services.sharing import activity, albums, links, partners, people, uploads


router = APIRouter(prefix='/library', tags=['Sharing'], dependencies=[Depends(require_library)])
OWNER_ONLY = [Depends(require_project_owner)]
"""Sharing is the library owner's act (chapter 13: a library has exactly one owner)."""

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


@router.delete(
    '/albums/{album_id}/share/activity/{activity_id}', status_code=204, dependencies=OWNER_ONLY
)
async def delete_album_activity(
    album_id: str, activity_id: str, principal: PrincipalDep
) -> Response:
    """Take any comment or like out of the album's share (the owner moderates; a recipient deletes their own
    through `DELETE /curation/shared/albums/{share_id}/activity/{activity_id}`). 404 for a line that is not there."""
    await activity.delete_as_owner(
        current_project_id(), album_id, person=principal.user_key, activity_id=activity_id
    )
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
async def find_person_links(
    person_id: str, session: DbSessionDep, _job_key: JobStartKey = None
) -> JobRefWire:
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


# --- partner sharing (lane L-PA): a read-only view of the whole library for one person; the owner only ---


@router.get('/partners', response_model=PartnerShares)
async def list_partners(principal: PrincipalDep) -> PartnerShares:
    """The people this library is shared with as a partner, oldest first."""
    return await partners.list_partners(current_project_id(), principal.user_key)


@router.post('/partners', response_model=PartnerShare, status_code=201)
async def create_partner(
    body: PartnerCreate, principal: PrincipalDep, request: Request
) -> PartnerShare:
    """Share the whole library with one person, read-only: every photo shown under the details choice and
    nothing hidden, archived, trashed, unprocessed or kept out. 422 `share_self`, `share_unknown_user` or
    `share_details_refused`; 409 when it is already shared with that person."""
    return await partners.create_partner(
        current_project_id(), principal.user_key, body, request_context(request)
    )


@router.patch('/partners/{partner_id}', response_model=PartnerShare)
async def edit_partner(partner_id: str, body: PartnerEdit, principal: PrincipalDep) -> PartnerShare:
    """Change the details choice or the download switch of a partner share."""
    return await partners.edit_partner(current_project_id(), principal.user_key, partner_id, body)


@router.delete('/partners/{partner_id}', status_code=204)
async def revoke_partner(partner_id: str, principal: PrincipalDep, request: Request) -> Response:
    """Stop sharing the library with this person; their next request is refused."""
    await partners.revoke_partner(
        current_project_id(), principal.user_key, partner_id, request_context(request)
    )
    return Response(status_code=204)


# --- public links (lane L-SL): the library owner makes, changes and stops them ---


def _no_store(response: Response) -> None:
    """An answer that holds a link address is never kept by a browser or a proxy."""
    response.headers['Cache-Control'] = 'no-store'


@router.post(
    '/shares/links', status_code=201, response_model=ShareLinkCreated, dependencies=OWNER_ONLY
)
async def post_link(
    body: LinkCreate,
    request: Request,
    response: Response,
    session: DbSessionDep,
) -> ShareLinkCreated:
    """Make a link to an album or to chosen photos. The answer holds the address once; only its hash is kept.
    409 `share_public_url_missing` or `share_needs_https`; 422 `share_slug_taken`, `share_slug_needs_password`
    or `share_details_refused`."""
    _no_store(response)
    return await links.create_link(
        session,
        current_project_id(),
        body,
        request_context(request),
        await password_min_length_for(password_is_set=body.password is not None),
    )


@router.get('/shares/links', response_model=ShareLinks, dependencies=OWNER_ONLY)
async def get_links(
    session: DbSessionDep,
    share_id: str | None = Query(default=None, description='Only the links of this album share.'),
    cursor: CursorQ = None,
    limit: int = Query(default=links.PAGE_DEFAULT, ge=1, le=links.PAGE_MAX),
) -> ShareLinks:
    """The library's links, newest first, a keyset page at a time; never a key."""
    return await links.list_links(
        session, current_project_id(), share_id=share_id, after=cursor, limit=limit
    )


@router.patch('/shares/links/{link_id}', response_model=ShareLink, dependencies=OWNER_ONLY)
async def patch_link(
    link_id: str, body: LinkEdit, request: Request, session: DbSessionDep
) -> ShareLink:
    """Change a link. A new, changed or removed password ends every visitor session of the link."""
    return await links.edit_link(
        session,
        current_project_id(),
        link_id,
        body,
        request_context(request),
        await password_min_length_for(password_is_set=body.password is not None),
    )


@router.post(
    '/shares/links/{link_id}/rotate', response_model=ShareLinkCreated, dependencies=OWNER_ONLY
)
async def rotate_link(
    link_id: str, request: Request, response: Response, session: DbSessionDep
) -> ShareLinkCreated:
    """A new key: the old address stops working at once and every visitor session ends."""
    _no_store(response)
    return await links.rotate_link(session, current_project_id(), link_id, request_context(request))


@router.delete('/shares/links/{link_id}', status_code=204, dependencies=OWNER_ONLY)
async def delete_link(link_id: str, request: Request, session: DbSessionDep) -> Response:
    """Stop a link: its next request answers 404."""
    await links.revoke_link(session, current_project_id(), link_id, request_context(request))
    return Response(status_code=204)


@router.get('/shares/links/{link_id}/uploads', response_model=LinkUploads, dependencies=OWNER_ONLY)
async def get_link_uploads(link_id: str) -> LinkUploads:
    """What guests added through a link: its counts and, for each name a guest typed, how many photos and when
    they last sent one."""
    return await uploads.link_uploads(current_project_id(), link_id)


@router.delete(
    '/shares/links/{link_id}/uploads', response_model=LibraryOpResponse, dependencies=OWNER_ONLY
)
async def delete_link_uploads(link_id: str, _job_key: JobStartKey = None) -> LibraryOpResponse:
    """Move every photo the link's guests added to the trash, as one operation that can be undone (`op_id`);
    more than 200 photos run as a job (`job_id`). The photos stay in the album until the trash is emptied."""
    return await uploads.remove_link_uploads(current_project_id(), link_id)
