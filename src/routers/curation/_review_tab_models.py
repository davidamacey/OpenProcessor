"""Response model for ``GET {prefix}/review/tabs``.

Typed so the OpenAPI contract (``contracts/openapi/curation.json``) carries
the shape a client renders from; the values come from
:func:`src.services.curation.review_tabs.review_tab_catalog`.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.services.curation.reprocess_models import ReprocessRequest


ReviewFilterKind = Literal[
    'enum', 'multi_enum', 'class_names', 'bool', 'number', 'integer', 'text', 'date'
]


class ReviewFilterOption(BaseModel):
    value: str
    label: str


class ReviewFilterSpec(BaseModel):
    param: str = Field(description='Query parameter on GET /review/{queue} and its locate route.')
    kind: ReviewFilterKind
    label: str
    options: list[ReviewFilterOption] = Field(
        description='The fixed values of an enum / multi_enum filter; empty for every other kind.'
    )
    min: float | None = Field(description='Lower bound of a number / integer filter.')
    max: float | None = Field(description='Upper bound of a number / integer filter.')
    description: str = Field(description='How to fill the filter; empty when the label says it.')
    default: Any = Field(
        description=(
            'Value applied when the parameter is omitted, read off the filter model: '
            'null = no filter, [] = none selected, false = off.'
        )
    )
    allows_unset: bool = Field(
        description=(
            'True when the default is null (no filter). An enum then lists an explicit '
            '`{value: "", label: "Any"}` option: when it is selected, omit the parameter '
            '(never send an empty string).'
        )
    )


class ReviewTab(BaseModel):
    """One queue. A queue that cannot fill is not listed; its reason is a next step."""

    id: str
    label: str
    description: str
    filters: list[str] = Field(description='Query parameters the tab honours.')
    filter_defaults: dict[str, Any] = Field(
        description='Value the tab applies when a parameter is omitted.'
    )
    filter_specs: list[ReviewFilterSpec] = Field(
        description='Self-describing spec for each honoured filter with a fixed value set.'
    )
    count: int = Field(
        description='Items the queue matches under the filter the request carried; at least this '
        'many when `count_capped`, meaningless when `count_unknown` or not `available`.'
    )
    count_capped: bool = Field(description='`count` stops at the cap: show "10,000+".')
    count_unknown: bool = Field(description='The count did not finish in its budget: show "many".')
    available: bool = Field(
        description='False when the queue cannot be read yet (its filter family has not moved): '
        'show it disabled with `unavailable_reason`; it never counts as empty.'
    )
    unavailable_reason: str | None = Field(
        description='The served sentence naming what is not available; null when `available`.'
    )


class ReviewEmptyState(BaseModel):
    """Underlying-state flags a client uses to word ANY tab's
    zero-result state without a per-tab round trip -- the same signals
    ``GET /review/{tab}``'s own ``empty_reason`` is derived from."""

    has_probe_predictions: bool
    has_item_scores: bool
    has_unembedded_items: bool | None = Field(
        description='Some item in the project has no vector, so a queue that skips them can be '
        'empty; null while the vector state is not readable yet.'
    )
    suggested_reprocess: ReprocessRequest | None = Field(
        description=(
            'The embed request to POST to /reprocess (dry run first) when '
            'has_unembedded_items; null otherwise.'
        )
    )


class ReviewTabsResponse(BaseModel):
    tabs: list[ReviewTab]
    default_tab: str | None = Field(
        description='The first queue in `tabs` order with `count` above zero, null when every '
        'queue is empty: the queue Review opens on when none is named.'
    )
    empty_state: ReviewEmptyState


__all__ = [
    'ReviewEmptyState',
    'ReviewFilterOption',
    'ReviewFilterSpec',
    'ReviewTab',
    'ReviewTabsResponse',
]
