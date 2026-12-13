"""Wire shapes of the cluster list (``GET {P}/clusters``).

TypedDicts, not models: the route answers with the plain dicts the service builds
(one card per cluster, ~600 per request), and validating that many models per call
cost more than the aggregation itself. The route documents them through
``responses=``; the tests validate real responses against them.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from pydantic import Field

from src.schemas.curation.views import HiddenCounts, SortOption


class ClusterRepresentative(TypedDict):
    crop_id: str
    cluster_score: Annotated[
        float | None, Field(description='Similarity to the cluster; higher is closer.')
    ]
    class_name: str | None
    thumbnail_url: Annotated[
        str, Field(description="The item's served thumbnail, with its `c` cache key.")
    ]


class ClusterCard(TypedDict):
    cluster_uid: str
    display_no: Annotated[
        int | None,
        Field(
            description='The number the serving partition gave the cluster (r<display_no>); '
            'null when no serving partition names it.'
        ),
    ]
    size: int
    validated_count: int
    labelled_count: int
    dominant_class_name: str | None
    dominant_count: int
    display_name: Annotated[
        str,
        Field(
            description='The one name a page shows for the cluster: its dominant class, else the '
            "detector's most common class, else empty. The same rule an item's `display_name` "
            'follows.'
        ),
    ]
    display_name_kind: Annotated[
        Literal['class', 'detector', 'none'],
        Field(description='Where `display_name` came from.'),
    ]
    near_dup_group_count: Annotated[
        int,
        Field(
            description='How many near-duplicate groups the members belong to; 0 when none of '
            'them is in a group.'
        ),
    ]
    label_agreement: Annotated[
        float | None, Field(description="The top class's share of the labeled members.")
    ]
    labelled_share: float | None
    is_unlabeled: bool
    updated_at: str | None
    representatives: list[ClusterRepresentative]
    detector_top_class: Annotated[
        str | None, Field(description="The detector's most common class among the members.")
    ]
    detector_top_share: Annotated[
        float | None,
        Field(description='That class as a share of the members that have a detector class.'),
    ]
    detector_conf_mean: float | None
    validation_state: Literal['none', 'partial', 'complete']
    review_counts: Annotated[
        dict[str, int],
        Field(
            description=(
                'Members each review tab would show for this cluster, by tab id. A tab the store '
                'has not counted for this cluster is left out, never 0.'
            )
        ),
    ]
    needs_review_count: Annotated[
        int,
        Field(
            description=(
                'The review queue sort key: the live objects in the cluster that no person '
                'confirmed yet (not validated). An import-validated label counts as confirmed, '
                'the same as the lock rule treats it.'
            )
        ),
    ]
    flags: Annotated[list[str], Field(description='Quality flag codes, see flag_vocabulary.')]


class ClusterFlag(TypedDict):
    id: str
    label: str
    description: str


class PendingPartition(TypedDict):
    partition_id: str
    clusters: int
    items: int


class ClusterListResponse(TypedDict):
    items: list[ClusterCard]
    total: Annotated[
        int, Field(description='Cards after the filters, before representatives paging.')
    ]
    representatives_offset: int
    representatives_limit: int
    sort: Annotated[str, Field(description='The sort applied.')]
    sort_options: list[SortOption]
    flag_vocabulary: list[ClusterFlag]
    truncated: Annotated[
        bool,
        Field(
            description=(
                'The read returned max_clusters clusters, so the list may be '
                'incomplete: raise max_clusters or narrow the filters.'
            )
        ),
    ]
    filling: Annotated[
        bool,
        Field(
            description="The serving partition's summaries are still being written: no card is "
            'served yet and every count is unknown, never a partial number.'
        ),
    ]
    hidden: Annotated[
        HiddenCounts,
        Field(description='Items matching the filter that the cards leave out (holdout, ignored).'),
    ]
    empty_reason: Annotated[
        Literal['no_partition', 'pending_activation', 'filling', 'filtered_empty'] | None,
        Field(description='Why `items` is empty; null when cards are served.'),
    ]
    empty_message: Annotated[str | None, Field(description='The text to show for `empty_reason`.')]
    pending_partition: Annotated[
        PendingPartition | None,
        Field(
            description='The newest built partition not serving yet (newer than the serving one); '
            'activate it with `PUT /clusters/activation`.'
        ),
    ]


class FacetCount(TypedDict):
    value: str
    count: int
    label: Annotated[
        str | None,
        Field(
            description='The served name to show for `value`; null when the value is its own name.'
        ),
    ]


class ValidationCounts(TypedDict):
    validated: int
    unvalidated: int


class ConfidenceBin(TypedDict):
    min: Annotated[float, Field(description='Send as `detector_conf_min` (inclusive).')]
    max: Annotated[
        float | None,
        Field(
            description='Send as `detector_conf_max` (exclusive); null on the last bin: no upper bound.'
        ),
    ]
    count: int


class ClusterFacets(TypedDict):
    """What a cluster's members look like, to render filter chips with counts.

    Every count is the ``total`` of the matching filtered ``GET /crops`` call:
    ``detector_classes[].value`` is ``detector_class_name``, ``class_sources[].value`` is
    ``class_source``, ``validation`` is ``label_validated`` true or false,
    ``review_tabs[tab]`` is ``review_tab``, and a ``detector_confidence`` bin is
    ``detector_conf_min`` / ``detector_conf_max``.
    """

    cluster_uid: str
    total: Annotated[
        int, Field(description='Members, without the test holdout and excluded items.')
    ]
    detector_classes: Annotated[list[FacetCount], Field(description='Top 20 by count.')]
    class_sources: list[FacetCount]
    validation: ValidationCounts
    review_tabs: Annotated[
        list[FacetCount],
        Field(
            description='One entry per review filter: `value` is the `review_tab` id, `label` its name.'
        ),
    ]
    detector_confidence: Annotated[
        list[ConfidenceBin], Field(description='Ten fixed bins of 0.1; members with a confidence.')
    ]
    detector_confidence_missing: Annotated[
        int, Field(description='Members with no detector confidence (in no bin).')
    ]


class ClusterRepresentativesPage(TypedDict):
    """``GET {P}/clusters/representatives``: one page of clusters, keyed by ``cluster_uid``."""

    clusters: dict[str, list[ClusterRepresentative]]
    count: int
    next_cursor: str | None
    max_clusters: int
