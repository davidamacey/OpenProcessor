"""Embedding breakdown wire model of the dataset stats."""

from __future__ import annotations

from pydantic import BaseModel


class EmbeddingByState(BaseModel):
    """Items per ``embedding_state`` (the four values of the filter); every key is always present."""

    embedded: int = 0
    not_selected: int = 0
    deferred: int = 0
    failed: int = 0


class EmbeddingBreakdown(BaseModel):
    embedded: int
    not_embedded: int
    by_state: EmbeddingByState
