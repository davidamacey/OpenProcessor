"""
Person Management Router - Face Clustering and Identity Management.

Provides endpoints for organizing detected faces into person groups:
- Auto-clustering faces into persons based on embedding similarity
- Person lifecycle management (rename, merge, delete)
- Listing persons with face counts

Endpoints:
- POST /persons/cluster - Queue the grouping of faces into persons (202 + job id)
- GET /persons/cluster - The last grouping run, from the library's grouping status
- GET /persons - List all persons with face counts
- GET /persons/{person_id} - Get a single person with their faces
- PUT /persons/{person_id}/name - Rename a person
- POST /persons/merge - Merge two persons into one
- DELETE /persons/{person_id} - Delete a person
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, Field

from src.config.faces import require_faces
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.core_binding import bind_core
from src.services import core_people


router = APIRouter(
    prefix='/persons',
    tags=['Person Management'],
    dependencies=[Depends(require_faces), Depends(bind_core)],
)


# =============================================================================
# Response Models
# =============================================================================


class ClusterAccepted(BaseModel):
    """The grouping job was queued."""

    job_id: str = Field(..., description='Poll GET /jobs/{job_id} for progress and the result')


class ClusterResult(BaseModel):
    """The last grouping run of the library's faces."""

    partition_id: str = Field(..., description='The id of the grouping job that finished last')
    n_faces: int = Field(
        ..., description='Faces of the library, counted up to 10,000 (the library status cap)'
    )
    n_persons: int = Field(..., description='Persons that hold at least one photo')
    similarity_threshold: float | None = Field(
        default=None, description='The cosine floor the grouping merges at (fixed by the product)'
    )
    min_faces_per_person: int | None = Field(
        default=None, description='The faces a group needs to be a person (fixed by the product)'
    )
    created_at: str = Field(..., description='When that job finished')


class PersonFace(BaseModel):
    """Face belonging to a person."""

    face_id: str = Field(..., description='Unique face identifier')
    image_id: str | None = Field(default=None, description='Source image ID')
    image_path: str | None = Field(default=None, description='Source image path')
    box: list[float] | None = Field(
        default=None, description='Face box in source image [x1, y1, x2, y2]'
    )
    confidence: float | None = Field(
        default=None,
        description='Detection confidence; null for a box a person drew (no detector score)',
    )
    quality_score: float | None = Field(default=None, description='Face quality score')
    is_reference: bool | None = Field(
        default=None, description='Whether this is the reference face for the person'
    )
    thumbnail_b64: str | None = Field(
        default=None,
        description='The stored crop of the face as base64 JPEG; null only when no crop of the '
        'face has been stored yet (the library face thumbnail route writes it on its first '
        'request). Read from the store, never made by this route',
    )
    indexed_at: str | None = Field(default=None, description='When face was indexed')


class PersonSummary(BaseModel):
    """Summary of a person (for listing)."""

    person_id: str = Field(..., description='Unique person identifier')
    person_name: str | None = Field(default=None, description='Friendly name if assigned')
    face_count: int = Field(..., description='Number of faces for this person')
    reference_face_id: str | None = Field(default=None, description='ID of the reference face')
    reference_thumbnail: str | None = Field(
        default=None,
        description='The stored crop of the reference face as base64 JPEG; null only when no '
        'crop of that face has been stored yet',
    )


class ListPersonsResponse(BaseModel):
    """Response for list persons endpoint."""

    status: str = Field(..., description="'success' or 'error'")
    total_persons: int = Field(..., description='Total number of persons')
    persons: list[PersonSummary] = Field(default_factory=list, description='List of persons')
    error: str | None = Field(default=None, description='Error message if failed')


class PersonDetailResponse(BaseModel):
    """Response for get person endpoint with faces."""

    status: str = Field(..., description="'success' or 'error'")
    person_id: str = Field(..., description='Person identifier')
    person_name: str | None = Field(default=None, description='Friendly name if assigned')
    face_count: int = Field(..., description='Number of faces')
    faces: list[PersonFace] = Field(
        default_factory=list,
        description='The first 1,000 faces of the person; `face_count` is the true number',
    )
    error: str | None = Field(default=None, description='Error message if failed')


class RenameRequest(BaseModel):
    """Request body for renaming a person."""

    name: str = Field(..., min_length=1, max_length=255, description='New name for the person')


class RenameResponse(BaseModel):
    """Response for rename person endpoint."""

    status: str = Field(..., description="'success' or 'error'")
    person_id: str = Field(..., description='Person identifier')
    person_name: str = Field(..., description='New name assigned')
    faces_updated: int = Field(..., description='Number of faces updated')
    error: str | None = Field(default=None, description='Error message if failed')


class MergeRequest(BaseModel):
    """Request body for merging persons."""

    source_person_id: str = Field(..., description='Person ID to merge from (will be dissolved)')
    target_person_id: str = Field(
        ..., description='Person ID to merge into (will receive all faces)'
    )


class MergeResponse(BaseModel):
    """Response for merge persons endpoint."""

    status: str = Field(..., description="'success' or 'error'")
    source_person_id: str = Field(..., description='Person ID merged from')
    target_person_id: str = Field(..., description='Person ID merged into')
    faces_merged: int = Field(..., description='Number of faces moved')
    error: str | None = Field(default=None, description='Error message if failed')


class DeleteResponse(BaseModel):
    """Response for delete person endpoint."""

    status: str = Field(..., description="'success' or 'error'")
    person_id: str = Field(..., description='Person identifier')
    faces_deleted: int | None = Field(
        default=None, description='Number of faces deleted (if delete_faces=true)'
    )
    faces_unassigned: int | None = Field(
        default=None, description='Number of faces unassigned (if delete_faces=false)'
    )
    job_id: str | None = Field(
        default=None,
        description='The erasure job that does the work; the counts are those known before it. '
        'Poll GET /jobs/{job_id}',
    )
    error: str | None = Field(default=None, description='Error message if failed')


# =============================================================================
# Endpoints
# =============================================================================


@router.post('/cluster', response_model=ClusterAccepted, status_code=202)
async def cluster_faces(_job_key: JobStartKey = None) -> ClusterAccepted:
    """
    Queue the grouping of every indexed face into persons.

    The grouping thresholds are fixed by the product, so the request takes no parameters. A named
    or merged person keeps its faces and new matching faces join it. The work runs in a worker;
    the answer is 202 with the job id, and `GET /persons/cluster` reads the run once it finished.
    A second request while one is queued or running is 409 `job_busy`.
    """
    return ClusterAccepted(job_id=await core_people.start_grouping())


@router.get('/cluster', response_model=ClusterResult)
async def get_cluster_result(session: DbSessionDep) -> ClusterResult:
    """The last finished grouping run; 404 before the first run."""
    found = await core_people.grouping_result(session)
    if found is None:
        raise HTTPException(status_code=404, detail='no grouping has run yet')
    return ClusterResult(
        partition_id=found.partition_id,
        n_faces=found.n_faces,
        n_persons=found.n_persons,
        similarity_threshold=found.similarity_threshold,
        min_faces_per_person=found.min_faces_per_person,
        created_at=found.created_at,
    )


@router.get('', response_model=ListPersonsResponse)
async def list_persons(
    session: DbSessionDep,
    limit: Annotated[
        int,
        Query(ge=1, le=1000, description='Maximum number of persons to return'),
    ] = 100,
) -> ListPersonsResponse:
    """
    List the persons that hold a photo, most photos first, with their face counts.

    Hidden persons are left out. `reference_face_id` is the person's cover face.
    """
    persons = await core_people.list_persons(session, limit)
    return ListPersonsResponse(
        status='success',
        total_persons=len(persons),
        persons=[
            PersonSummary(
                person_id=p.person_id,
                person_name=p.name,
                face_count=p.face_count,
                reference_face_id=p.reference_face_id,
                reference_thumbnail=p.reference_thumbnail,
            )
            for p in persons
        ],
    )


@router.get('/{person_id}', response_model=PersonDetailResponse)
async def get_person(
    session: DbSessionDep,
    person_id: Annotated[str, Path(description='Person identifier')],
) -> PersonDetailResponse:
    """
    Get a single person with its faces (the first 1,000; `face_count` is the true number).

    A person merged into another answers as that one; 404 for an unknown, deleted or forgotten
    person.
    """
    found = await core_people.person_detail(session, person_id)
    return PersonDetailResponse(
        status='success',
        person_id=found.person_id,
        person_name=found.name,
        face_count=found.face_count,
        faces=[
            PersonFace(
                face_id=f.face_id,
                image_id=f.image_id,
                image_path=f.image_path,
                box=f.box,
                confidence=f.confidence,
                quality_score=f.quality,
                is_reference=f.is_reference,
                thumbnail_b64=f.thumbnail_b64,
                indexed_at=f.indexed_at,
            )
            for f in found.faces
        ],
    )


@router.put('/{person_id}/name', response_model=RenameResponse)
async def rename_person(
    person_id: Annotated[str, Path(description='Person identifier')],
    request: RenameRequest,
) -> RenameResponse:
    """Assign or update the name of a person; `faces_updated` is the person's face count."""
    pid, name, faces = await core_people.rename_person(person_id, request.name)
    return RenameResponse(status='success', person_id=pid, person_name=name, faces_updated=faces)


@router.post('/merge', response_model=MergeResponse)
async def merge_persons(request: MergeRequest) -> MergeResponse:
    """
    Merge the source person into the target person.

    The target receives every face of the source and the source is dissolved; an undo of the
    operation in the library gives them back. `faces_merged` is the source's face count.
    """
    if request.source_person_id == request.target_person_id:
        raise HTTPException(
            status_code=400, detail='Source and target person IDs must be different'
        )
    sid, tid, moved = await core_people.merge_persons(
        request.source_person_id, request.target_person_id
    )
    return MergeResponse(
        status='success', source_person_id=sid, target_person_id=tid, faces_merged=moved
    )


@router.delete('/{person_id}', response_model=DeleteResponse, status_code=202)
async def delete_person(
    person_id: Annotated[str, Path(description='Person identifier')],
    delete_faces: Annotated[
        bool,
        Query(
            description='If true, erase the faces with the person. If false, they stay unassigned.'
        ),
    ] = False,
    _job_key: JobStartKey = None,
) -> DeleteResponse:
    """
    Delete a person; the work is a queued erasure job (202).

    `delete_faces=false` (default) dissolves the person and keeps its faces, which become
    unassigned. `delete_faces=true` erases the faces with their vectors and files; the photos stay.
    Either way the answer is 409 `person_has_exclusion_rules` while an enabled exclusion rule names
    the person: forget removes a person and its rules together. The answer carries the counts known before the job and the `job_id` to follow.
    """
    out = await core_people.delete_person(person_id, delete_faces=delete_faces)
    return DeleteResponse(
        status='success',
        person_id=out.person_id,
        faces_deleted=out.faces if out.delete_faces else None,
        faces_unassigned=None if out.delete_faces else out.faces,
        job_id=out.job_id,
    )
