"""
Clusters Router - the clusters of the core library's serving clustering run.

The record clusters by runs (``cluster_run`` jobs, started by the beat tick), so a cluster is read
from the run the library serves for its item space; nothing here trains, assigns or rebalances an
index. ``vehicles`` and ``people`` are the items of those detector categories.

Endpoints:
- GET /clusters/stats/{index} - Statistics of the serving run for an index
- GET /clusters/balance/{index} - Whether the serving run still fits the index
- GET /clusters/{index}/{cluster_id} - Members of one cluster
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, Field

from src.core.db_session import DbSessionDep
from src.routers.core_binding import bind_core
from src.services import core_clusters


router = APIRouter(
    prefix='/clusters',
    tags=['Clustering & Albums'],
    dependencies=[Depends(bind_core)],
)

NO_RUN = 'No clustering run serves this index yet'
NO_CLUSTER = 'No such cluster in the serving run (or no run serves this index yet)'


# =============================================================================
# Response Models
# =============================================================================


class FaissStats(BaseModel):
    """FAISS index statistics."""

    is_trained: bool = Field(..., description='Whether index is trained')
    n_clusters: int = Field(..., description='Number of clusters')
    n_vectors: int = Field(..., description='Number of vectors indexed')
    avg_cluster_size: float = Field(..., description='Average cluster size')
    min_cluster_size: int = Field(..., description='Minimum cluster size')
    max_cluster_size: int = Field(..., description='Maximum cluster size')
    empty_clusters: int = Field(..., description='Number of empty clusters')
    trained_at: str | None = Field(default=None, description='Training timestamp')


class ClusterInfo(BaseModel):
    """Single cluster info from OpenSearch aggregation."""

    cluster_id: int = Field(..., description='Cluster ID')
    count: int = Field(..., description='Number of items in cluster')


class ClusterStatsResponse(BaseModel):
    """Response for cluster statistics endpoint."""

    status: str = Field(..., description="'success' or 'error'")
    index_name: str = Field(..., description='Index name')
    faiss: FaissStats | None = Field(default=None, description='FAISS index statistics')
    opensearch_clusters: list[ClusterInfo] = Field(
        default_factory=list, description='Top clusters from OpenSearch'
    )
    total_clusters_in_opensearch: int = Field(
        default=0, description='Total clusters with documents'
    )
    error: str | None = Field(default=None, description='Error message if failed')


class ClusterMember(BaseModel):
    """Single member of a cluster."""

    image_id: str = Field(..., description='Image identifier')
    image_path: str | None = Field(default=None, description='Image file path')
    cluster_distance: float | None = Field(default=None, description='Distance to centroid')
    score: float | None = Field(default=None, description='Detection confidence (if applicable)')
    class_id: int | None = Field(default=None, description='COCO class ID (if applicable)')


class ClusterMembersResponse(BaseModel):
    """Response for cluster members endpoint."""

    status: str = Field(..., description="'success' or 'error'")
    index_name: str = Field(..., description='Index name')
    cluster_id: int = Field(..., description='Cluster ID')
    page: int = Field(..., description='Page number')
    size: int = Field(..., description='Page size')
    count: int = Field(..., description='Number of members returned')
    members: list[ClusterMember] = Field(default_factory=list, description='Cluster members')
    error: str | None = Field(default=None, description='Error message if failed')


class BalanceCheckResponse(BaseModel):
    """Response for cluster balance check."""

    status: str = Field(..., description="'success' or 'error'")
    index_name: str = Field(..., description='Index name')
    is_balanced: bool = Field(..., description='Whether clusters are balanced')
    imbalance_ratio: float = Field(..., description='Max/min cluster size ratio')
    empty_ratio: float = Field(..., description='Ratio of empty clusters')
    vectors_since_training: int = Field(..., description='New vectors since training')
    needs_rebalance: bool = Field(..., description='Whether rebalancing is recommended')
    reason: str | None = Field(default=None, description='Reason for rebalance recommendation')
    error: str | None = Field(default=None, description='Error message if failed')


VALID_INDEXES = frozenset(core_clusters.INDEX_CATEGORY)


def validate_index_name(index: str) -> str:
    """Validate index name parameter."""
    index_lower = index.lower()
    if index_lower not in VALID_INDEXES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid index '{index}'. Must be one of: {sorted(VALID_INDEXES)}",
        )
    return index_lower


IndexPath = Annotated[str, Path(description='Index to query: vehicles or people')]


@router.get('/stats/{index}', response_model=ClusterStatsResponse)
async def get_cluster_stats(session: DbSessionDep, index: IndexPath) -> ClusterStatsResponse:
    """
    Statistics of the clusters the serving run holds for an index.

    A cluster of the index is a cluster of the library's serving run that holds at least one item
    of its category. `faiss` describes those clusters (`is_trained` is true while a run serves,
    `trained_at` is when it finished, `empty_clusters` is 0 because a cluster of a run is never
    empty); `opensearch_clusters` lists the 100 largest. Sizes count the live items of a cluster
    (not excluded, not held out), read from kept summaries. While no run serves the index, or the
    first run's summaries are still being written, the answer has `status` `error` and no clusters.
    """
    name = validate_index_name(index)
    stats = await core_clusters.cluster_stats(session, name)
    if stats is None:
        return ClusterStatsResponse(status='error', index_name=name, error=NO_RUN)
    sizes = [n for _, n in stats.sizes]
    finished = stats.run.finished_at
    return ClusterStatsResponse(
        status='success',
        index_name=name,
        faiss=FaissStats(
            is_trained=True,
            n_clusters=len(sizes),
            n_vectors=stats.in_clusters,
            avg_cluster_size=stats.in_clusters / len(sizes) if sizes else 0.0,
            min_cluster_size=min(sizes, default=0),
            max_cluster_size=max(sizes, default=0),
            empty_clusters=0,
            trained_at=None if finished is None else finished.isoformat(),
        ),
        opensearch_clusters=[
            ClusterInfo(cluster_id=no, count=n)
            for no, n in stats.sizes[: core_clusters.TOP_CLUSTERS]
        ],
        total_clusters_in_opensearch=len(sizes),
    )


@router.get('/balance/{index}', response_model=BalanceCheckResponse)
async def check_cluster_balance(session: DbSessionDep, index: IndexPath) -> BalanceCheckResponse:
    """
    Whether the serving run still fits the index.

    A new run is advised when the largest cluster is over 10 times the smallest, or when the items
    of the category outside the run's clusters exceed half of those inside (`vectors_since_training`
    counts them: items added since the run, or left unclustered by it). `empty_ratio` is 0: a
    cluster of a run is never empty. The beat tick starts new runs by itself.
    """
    name = validate_index_name(index)
    stats = await core_clusters.cluster_stats(session, name)
    if stats is None:
        return BalanceCheckResponse(
            status='error',
            index_name=name,
            is_balanced=False,
            imbalance_ratio=0,
            empty_ratio=0,
            vectors_since_training=0,
            needs_rebalance=False,
            error=NO_RUN,
        )
    balance = core_clusters.balance_of(stats)
    return BalanceCheckResponse(
        status='success',
        index_name=name,
        is_balanced=not balance.needs_rebalance,
        imbalance_ratio=round(balance.imbalance_ratio, 2),
        empty_ratio=balance.empty_ratio,
        vectors_since_training=balance.unplaced,
        needs_rebalance=balance.needs_rebalance,
        reason=balance.reason,
    )


# Declared last: `/{index}/{cluster_id}` is two free path segments, so any literal two-segment
# route registered after it (`/balance/{index}`) would be captured by it.
@router.get('/{index}/{cluster_id}', response_model=ClusterMembersResponse)
async def get_cluster_members(
    session: DbSessionDep,
    index: IndexPath,
    cluster_id: Annotated[int, Path(ge=0, description='Cluster ID to retrieve')],
    page: Annotated[int, Query(ge=0, description='Page number (0-indexed)')] = 0,
    size: Annotated[int, Query(ge=1, le=100, description='Page size')] = 50,
) -> ClusterMembersResponse:
    """
    Members of one cluster of the serving run, best score first.

    `cluster_distance` is the cosine distance (1 minus the score) to the cluster's nearest
    prototype, `score` the detector's confidence for the item. A page is found by a keyset walk,
    so `page * size` is at most 10,000; a deeper page is a 400. A run with no such cluster, or no
    run, answers `status` `error`.
    """
    name = validate_index_name(index)
    members = await core_clusters.cluster_members(session, name, cluster_id, page, size)
    if members is None:
        return ClusterMembersResponse(
            status='error',
            index_name=name,
            cluster_id=cluster_id,
            page=page,
            size=size,
            count=0,
            error=NO_CLUSTER,
        )
    return ClusterMembersResponse(
        status='success',
        index_name=name,
        cluster_id=cluster_id,
        page=page,
        size=size,
        count=len(members),
        members=[
            ClusterMember(
                image_id=m.image_id,
                image_path=m.image_path,
                cluster_distance=m.cluster_distance,
                score=m.score,
                class_id=m.class_id,
            )
            for m in members
        ],
    )
