"""Embedding breakdown wire model of the dataset stats."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EmbeddingByState(BaseModel):
    """Items per recorded ``embedding_state``; every key is always present."""

    embedded: int = 0
    not_selected: int = 0
    deferred: int = 0
    failed: int = 0
    unknown: int = Field(
        default=0,
        description=(
            'Items written before embedding_state existed that have no vector (no recorded '
            'state; not a value of the filter). A legacy item with a vector counts as embedded.'
        ),
    )


class EmbeddingBreakdown(BaseModel):
    embedded: int
    not_embedded: int
    by_state: EmbeddingByState
