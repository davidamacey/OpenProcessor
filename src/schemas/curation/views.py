"""Response models shared by the item list routes."""

from __future__ import annotations

from typing import TypedDict

from pydantic import BaseModel, Field


class HiddenCounts(BaseModel):
    """Items a list leaves out, counted over the items that match the request's filter."""

    test_holdout: int = Field(
        description='Items matching the filter that the frozen test holdout hides (0 when included).'
    )
    excluded: int = Field(
        description='Items matching the filter that are ignored (0 when included).'
    )
    capped: bool = Field(
        default=False,
        description='A count above is a lower bound: it stopped at 10,000 or did not finish in time.',
    )


class SortOption(TypedDict):
    """One order a list serves: ``id`` is what the ``sort`` parameter takes, ``label`` is for people."""

    id: str
    label: str
