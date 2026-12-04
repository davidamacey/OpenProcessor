"""Wire models for the item pages other than ``GET /crops``: the review queue,
its locate twin and the semantic search.

Documentation/OpenAPI models only (routes declare them through ``responses=``):
handlers return the serialized items directly, so a stored value of an
unexpected type never 500s a page. Leaf module.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.routers.curation._item_models import ItemDoc
from src.schemas.curation.views import HiddenCounts, SortOption


class ReviewItemDoc(ItemDoc):
    reason: str = Field(description="Why the item is in this tab's queue.")


class ReviewQueuePage(BaseModel):
    """``GET /review/{tab}``."""

    total: int = Field(description='Items in the queue; at most 10,000 when `total_capped`.')
    total_capped: bool = Field(
        default=False, description='The queue has more items than `total` says.'
    )
    total_unknown: bool = Field(
        default=False, description='The count did not finish in time; `total` means nothing.'
    )
    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null on the last page.'
    )
    limit: int
    items: list[ReviewItemDoc]
    sort_applied: str
    sort_options: list[SortOption] = Field(
        description='The sorts this queue can be read in, as `{id, label}`; any id is a valid '
        '`sort`. A sort whose field no item carries is not listed.'
    )
    sort_fallback_reason: str | None = Field(
        description="Set when the default sort's field has no coverage and sort_applied is its fallback."
    )
    empty_reason: str | None = Field(
        description='Why a zero-result queue is empty (probe never run, scores never computed, ...); null otherwise.'
    )
    hidden: HiddenCounts = Field(
        description='Items this queue hides: the test holdout and ignored items.'
    )


class ReviewLocateResponse(BaseModel):
    """``GET /review/{tab}/locate``: where an item sits in the queue the same
    filters and sort would serve."""

    crop_id: str
    in_queue: bool
    index: int | None = Field(description='0-based position in the queue; null when not in it.')
    total: int = Field(description='Items in the queue; at most 10,000 when `total_capped`.')
    total_capped: bool = Field(
        default=False, description='The queue has more items than `total` says.'
    )
    total_unknown: bool = Field(
        default=False, description='The count did not finish in time; `total` means nothing.'
    )
    index_capped: bool = Field(
        default=False,
        description='`index` is a lower bound: more than 10,000 items come before this one.',
    )
    cursor_before: str | None = Field(
        description='Pass as `cursor` to `GET /review/{tab}` for the page that starts at this '
        'item; null for the first row and when not in the queue.'
    )
    cursor_after: str | None = Field(
        description='Pass as `cursor` for the page right after this item; null when not in the queue.'
    )
    reason: Literal['not_found', 'filtered_out', 'region_profile_off'] | None = Field(
        description='Why it is not in the queue; null when in_queue.'
    )
    sort_applied: str
    sort_fallback_reason: str | None


class SearchItemDoc(ItemDoc):
    semantic_score: float | None = Field(description='Raw kNN similarity of the item to the query.')
    score_space: str | None = Field(
        default=None,
        description='The space key `semantic_score` was measured in (the first space that found it).',
    )
    matched_box_id: str | None = Field(
        default=None,
        description='`target=box` only: the box of this item whose vector matched best.',
    )
    matched_box_stale: bool | None = Field(
        default=None,
        description=(
            '`target=box` only: true when the matched vector was computed from geometry the '
            'box no longer has (or the box is gone).'
        ),
    )


class SearchTextResponse(BaseModel):
    """``GET /search/text``."""

    items: list[SearchItemDoc]
    total: int
    page: int
    page_size: int
    space: str = Field(description='The space key searched (the target primary unless named).')
    fuse: list[str] = Field(
        default_factory=list, description='The space keys fused in by reciprocal rank fusion.'
    )
    unembedded_in_scope: int = Field(
        description=(
            'In-scope items the search cannot see because they have no vector: '
            'an empty result with a non-zero count is not "no matches".'
        )
    )


class SearchSimilarResponse(SearchTextResponse):
    """``GET /search/similar``: the ``/search/text`` page; ``semantic_score`` is the
    kNN similarity to the source crop's stored vector."""

    source_thumbnail_url: str = Field(
        description="The source crop's served thumbnail, with its `c` cache key."
    )


class SearchImageResponse(SearchTextResponse):
    """``POST /search/image``: the ``/search/text`` page; ``semantic_score`` is the kNN
    similarity to the encoded picture (or to its ``box``)."""


__all__ = [
    'ReviewItemDoc',
    'ReviewLocateResponse',
    'ReviewQueuePage',
    'SearchImageResponse',
    'SearchSimilarResponse',
    'SearchTextResponse',
]
