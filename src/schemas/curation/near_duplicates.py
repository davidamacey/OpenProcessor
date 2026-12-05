"""Wire models of the near-duplicate service and the body of the ``near_dup_profile`` document.

The profile body is validated on write and on read (``extra='forbid'``: a misspelt option is a
422). The cuts are cosines of unit-norm vectors; the vector field is never named here: the
service reads the project's primary space of the level's target (``embedding_space``), or the
live space named by ``space_key``.
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.domain import near_dup as rules


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


class _LevelCuts(_Strict):
    space_key: str | None = Field(
        default=None, description='A live space of the level; null: the primary space.'
    )
    dedup_cosine: float = Field(le=1.0, description='Members at or above it are duplicates.')
    leak_cosine: float = Field(
        ge=rules.MIN_LEAK_COSINE, description='Members at or above it must stay on one split side.'
    )
    max_group_size: int = Field(
        default=rules.DEFAULT_MAX_GROUP_SIZE,
        ge=rules.MIN_GROUP_SIZE_GUARD,
        description='Largest group kept whole; a bigger one is split.',
    )

    @model_validator(mode='after')
    def _leak_is_not_stricter_than_dedup(self) -> Self:
        if self.leak_cosine > self.dedup_cosine:
            msg = 'leak_cosine must not exceed dedup_cosine'
            raise ValueError(msg)
        return self


class NearDupImageProfile(_LevelCuts):
    dedup_cosine: float = Field(
        default=rules.DEFAULT_IMAGE_DEDUP_COSINE,
        le=1.0,
        description='Images at or above it are duplicates.',
    )
    leak_cosine: float = Field(
        default=rules.DEFAULT_IMAGE_DEDUP_COSINE,
        ge=rules.MIN_LEAK_COSINE,
        description='Images at or above it must stay on one split side.',
    )
    k: int = Field(
        default=rules.DEFAULT_K,
        ge=rules.MIN_K,
        le=rules.MAX_K,
        description='Nearest neighbours searched per image.',
    )


class NearDupItemProfile(_LevelCuts):
    dedup_cosine: float = Field(
        default=rules.DEFAULT_ITEM_DEDUP_COSINE,
        le=1.0,
        description='Items at or above it are duplicates.',
    )
    leak_cosine: float = Field(
        default=rules.DEFAULT_ITEM_DEDUP_COSINE,
        ge=rules.MIN_LEAK_COSINE,
        description='Items at or above it must stay on one split side.',
    )
    scope: Literal['image_leak_groups'] = Field(
        default='image_leak_groups',
        description='Items are compared only inside the leak groups of their images.',
    )
    same_detector_class: bool = Field(
        default=True, description='Compare only items of one detector class.'
    )


class NearDupProfileBody(_Strict):
    version: Literal[1] = Field(default=1, description='The body format version.')
    image: NearDupImageProfile = Field(
        default_factory=NearDupImageProfile, description='Cuts for whole images.'
    )
    item: NearDupItemProfile = Field(
        default_factory=NearDupItemProfile, description='Cuts for items (region boxes).'
    )


# --- the wire of the routes -----------------------------------------------------------------

Level = Literal['image', 'item']
Purpose = Literal['dedup', 'leak']
StaleReason = Literal['pending', 'rebuild_required', 'no_run']


class NearDupRunView(BaseModel):
    id: str
    level: str
    mode: str
    status: str
    space: str
    algorithm_version: str
    profile_revision: int | None
    params: dict[str, Any]
    members_scored: int
    dedup_groups: int
    leak_groups: int
    grouped_members: int
    largest_group: int
    oversized_split: int
    holdout_absorbed: int
    started_at: str
    finished_at: str | None


class NearDupRunPage(BaseModel):
    items: list[NearDupRunView]


class NearDupLevelStatus(BaseModel):
    level: Level
    current_run: NearDupRunView | None
    pending_count: int
    stale_reasons: list[StaleReason]


class NearDupActiveProfile(BaseModel):
    name: str
    revision: int


class NearDupStatus(BaseModel):
    profile: NearDupActiveProfile | None
    levels: list[NearDupLevelStatus]


class NearDupRunRequest(_Strict):
    level: Level
    mode: Literal['full', 'incremental'] = 'full'


class NearDupRunStarted(BaseModel):
    job_id: str
    kind: str


class NearDupGroupSummary(BaseModel):
    group_id: str = Field(description='The lineage id: stable while the group keeps its members.')
    purpose: Purpose
    size: int
    representative_id: str
    min_edge_cosine: float
    min_cosine_to_rep: float
    has_holdout: bool
    representative_thumbnail_url: str = Field(
        description="The representative's picture: an image thumbnail at the image level, "
        'an item crop thumbnail at the item level.'
    )


class NearDupGroupPage(BaseModel):
    items: list[NearDupGroupSummary]
    next_cursor: str | None
    empty_reason: str | None = Field(
        description='Why a first page is empty (the cut and the number scored), else null.'
    )
    empty_title: str | None = Field(
        default=None,
        description='The heading of the empty state when no run has been made yet ("Duplicates not '
        'searched yet"); null otherwise, when the screen says nothing was found.',
    )


class NearDupPin(BaseModel):
    id: str = Field(description='The decision id: `DELETE .../decisions/{id}` undoes it.')
    kind: Literal['same', 'different']


SimilarityBand = Literal['nearly_identical', 'very_similar', 'similar']


class NearDupSimilarity(BaseModel):
    band: SimilarityBand = Field(description="The member's plain band against the run's cut.")
    words: str = Field(
        description='Served words for the band: "Nearly identical", "Very similar", "Similar".'
    )
    percent: int = Field(
        ge=0,
        le=100,
        description='The meter fill, 0 to 100: where the cosine sits from the loosest cut a profile may set to identical.',
    )


class NearDupPhotoFacts(BaseModel):
    """What decides which of two copies to keep; served at the image level only."""

    file_name: str
    file_format: str = Field(description='The kind of the original file in words: JPEG, HEIC, CR2.')
    width: int
    height: int
    size_bytes: int
    taken_local: str | None = Field(description='Local capture time, ISO 8601; null when unknown.')
    edited: bool = Field(
        description='The photo has an edited copy or a recipe beside its original.'
    )


class NearDupMemberView(BaseModel):
    member_id: str
    is_representative: bool
    cosine_to_rep: float
    similarity: NearDupSimilarity | None = Field(
        description='Plain similarity to the representative; null for the representative itself '
        'and for a run that did not record its cut.'
    )
    photo: NearDupPhotoFacts | None = Field(
        description='The photo facts of an image member; null at the item level.'
    )
    thumbnail_url: str
    image_id: str | None = Field(description='The image: the member itself at the image level.')
    crop_id: str | None = Field(description='The item: the member itself at the item level.')
    class_name: str | None = Field(description="The item's class; null at the image level.")
    in_holdout: bool = Field(
        description='Frozen into the test holdout (an image: any item standing on it is).'
    )
    decision: NearDupPin | None = Field(
        description='The pin between this member and the representative, if one exists.'
    )


class NearDupGroupDetail(BaseModel):
    group: NearDupGroupSummary
    members: list[NearDupMemberView]


class NearDupDecisionIn(_Strict):
    level: Level
    a_id: str = Field(min_length=1)
    b_id: str = Field(min_length=1)
    decision: Literal['same', 'different']

    @model_validator(mode='after')
    def _two_members(self) -> Self:
        if self.a_id == self.b_id:
            msg = 'a decision names two different members'
            raise ValueError(msg)
        return self


class NearDupDecisionView(BaseModel):
    id: str
    level: Level
    a_id: str
    b_id: str
    decision: Literal['same', 'different']
    decided_by: str
    decided_at: str
    a_thumbnail_url: str | None = Field(
        description='null when that photo is no longer in the library'
    )
    b_thumbnail_url: str | None = Field(
        description='null when that photo is no longer in the library'
    )


class NearDupDecisionPage(BaseModel):
    items: list[NearDupDecisionView]
    next_cursor: str | None
