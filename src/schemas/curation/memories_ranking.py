"""The body of the config kind ``memories_ranking`` (document ``default``): the fit of the memory score's weights
to a person's saved and dismissed memories, and whether it is on.

The kind is registered in ``RESEARCH_BODY_MODELS`` only: it has no generic document routes, so no ``PUT`` can set
the state to ``on`` or write weights past the verdict and the bounds. The state changes only through
``src/services/library/memories/ranking.py``. A body that holds a weight outside its bounds, or a state that
needs a fit it does not hold, fails to load, and the library then uses the weights of its profile.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.domain.memory_ranking import FITTED, within_bounds


class KindTally(BaseModel):
    """The choices a person made on the memories of one kind."""

    model_config = ConfigDict(extra='forbid')

    saved: int = Field(default=0, ge=0, description='Memories of the kind the person saved.')
    dismissed: int = Field(
        default=0, ge=0, description='Memories of the kind the person dismissed.'
    )


class MemoriesRankingBody(BaseModel):
    """What the last fit found and whether the learned weights are in use."""

    model_config = ConfigDict(extra='forbid')

    state: Literal['not_enough', 'no_gain', 'offered', 'on', 'off'] = Field(
        default='off', description='`on` is the person`s choice; no fit sets it.'
    )
    verdict: Literal['not_enough', 'no_gain', 'offered'] | None = Field(
        default=None,
        description='What the last fit was worth; null before any fit and after a reset.',
    )
    fitted_at: str | None = Field(default=None, description='When the last fit ran (ISO time).')
    n_decisions: int = Field(
        default=0, ge=0, description='Saved and dismissed memories the last fit read.'
    )
    n_saved: int = Field(default=0, ge=0, description='Of them, the saved ones.')
    n_dismissed: int = Field(default=0, ge=0, description='Of them, the dismissed ones.')
    n_train: int = Field(
        default=0, ge=0, description='Choices the weights were fitted on (the oldest).'
    )
    n_heldout: int = Field(
        default=0, ge=0, description='Choices the fit was checked on (the newest).'
    )
    auc_default: float | None = Field(
        default=None, ge=0, le=1, description='AUC of the default weights on the held-out choices.'
    )
    auc_fitted: float | None = Field(
        default=None, ge=0, le=1, description='AUC of the fitted weights on the held-out choices.'
    )
    default_weights: dict[str, float] | None = Field(
        default=None, description='The weights of the profile the fit was made around.'
    )
    fitted_weights: dict[str, float] | None = Field(
        default=None,
        description='The fitted weights, each between half and twice its default; null after a reset.',
    )
    kinds: dict[str, KindTally] = Field(
        default_factory=dict, description='Saved and dismissed memories per kind at the last fit.'
    )

    @model_validator(mode='after')
    def _fit_is_whole_and_bounded(self) -> Self:
        if (self.fitted_weights is None) != (self.default_weights is None):
            raise ValueError('the fitted and the default weights are stored together')
        if self.state in {'on', 'offered'} and (
            self.fitted_weights is None or self.verdict != 'offered'
        ):
            raise ValueError(f'state {self.state} needs a fit with the verdict offered')
        if self.fitted_weights is None or self.default_weights is None:
            return self
        for weights in (self.fitted_weights, self.default_weights):
            missing = {*FITTED, 'recently_shown'} - weights.keys()
            if missing:
                raise ValueError(f'weights lack {sorted(missing)}')
        if not within_bounds(self.fitted_weights, self.default_weights):
            raise ValueError('a fitted weight lies outside its bounds around the default')
        if self.fitted_weights['recently_shown'] != self.default_weights['recently_shown']:
            raise ValueError('recently_shown is never fitted')
        return self
