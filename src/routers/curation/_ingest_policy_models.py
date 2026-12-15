"""Wire models of the ingest-policy routes (the policy shapes themselves live in
:mod:`src.services.curation.ingest_policy`)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, computed_field

from src.domain.display_names import class_display_name
from src.services.curation.ingest_policy import IngestPolicy, IngestPolicyBody


class IngestPolicyUpdate(IngestPolicyBody):
    """``PUT`` body: the policy plus the revision the caller read."""

    expected_revision: int = Field(ge=0)


class IngestPolicyPutResponse(IngestPolicy):
    # Class names the policy mentions that match no detector label or registry
    # class. Accepted (a model switch or a later class can make them valid).
    unknown_names: list[str] = Field(default_factory=list)


class PolicyPreviewClass(BaseModel):
    name: str = Field(description='The class NAME as stored / as the detector labels it.')
    would_embed: int
    would_not_embed: int

    # A plain method: computed_field wraps it in the property itself, and mypy rejects any decorator above an
    # explicit @property (mypy issue 14461). Read it through model_dump.
    @computed_field(description='The name to show; `name` is the id.')
    def display_name(self) -> str:
        return class_display_name(self.name)


class IngestPolicyPreview(BaseModel):
    """What a candidate policy would embed, over the items already stored."""

    model_config = ConfigDict(extra='forbid')

    total_items: int
    scanned: int
    # True when the scan stopped at its cap; the counts then describe the scanned items.
    truncated: bool
    would_embed: int
    would_not_embed: int
    embedded_because_labeled: int = Field(
        description=(
            'Of would_embed, the items that embed only because a human or validated label '
            'always embeds, counted only for items stored with a vector (a label given later '
            'does not embed a vectorless item); a fresh ingest of the same images has none.'
        )
    )
    estimated_vector_mb: float
    by_class: list[PolicyPreviewClass]
