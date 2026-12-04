"""The owner's side of sharing: ``{L}`` is ``/curation/projects/{project}/library``.

Album shares and their grants, links, partners and shared-people links of one library, for the
library's owner. No route yet: each lane of chapter 15 appends its own (``INTERFACE.md`` section 11).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response

from src.config.curation_accessors import base_curation_config
from src.config.project_context import current_project_id
from src.core.auth import PrincipalDep, request_context
from src.core.db_session import DbSessionDep
from src.routers.curation.library_people import FACES_ON
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.sharing import (
    PartnerCreate,
    PartnerEdit,
    PartnerShare,
    PartnerShares,
    PersonLinks,
    ShareOptout,
)
from src.services.library.scope import require_library
from src.services.sharing import partners, people


router = APIRouter(prefix='/library', tags=['Sharing'], dependencies=[Depends(require_library)])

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
