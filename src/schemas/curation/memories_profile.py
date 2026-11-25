"""The body of the config kind ``memories_profile`` (document ``default``): how a library's memories are
offered and chosen (``30_p2c_create.md`` sections 4.1, 4.3 and 4.4).

Every number the engine uses is a field here, so a person's saved numbers are the ones used and nothing
is refitted. ``extra='forbid'``: a misspelt key is a 422, never ignored.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


class CandidateMinimums(_Strict):
    """The fewest eligible photos a candidate needs before it is offered."""

    on_this_day: int = Field(
        default=8, ge=1, description='Photos of today, three days either side.'
    )
    trip: int = Field(default=15, ge=1, description='Photos of a trip.')
    event: int = Field(default=15, ge=1, description='Photos of an event.')
    event_photos: int = Field(
        default=30, ge=1, description='An event is a candidate only with at least this many photos.'
    )
    event_median_factor: float = Field(
        default=1.5,
        ge=0,
        description="An event is a candidate only at this many times the library's median event.",
    )
    person: int = Field(default=20, ge=1, description='Photos of a person memory.')
    person_events: int = Field(default=3, ge=1, description='Events a person memory spans.')
    person_photos: int = Field(
        default=200, ge=1, description='A named person is important from this many photos.'
    )


class ScoreWeights(_Strict):
    """The weights ``w1`` to ``w7`` of the score that picks which memories to offer."""

    size: float = Field(default=1.0, ge=0, description='w1: the log of the eligible photos.')
    people: float = Field(default=1.0, ge=0, description='w2: the importance of the people.')
    novelty: float = Field(default=0.6, ge=0, description='w3: away from home, new places.')
    occasion: float = Field(
        default=1.0, ge=0, description='w4: a calendar match, holiday, birthday.'
    )
    quality: float = Field(default=0.8, ge=0, description='w5: the best photos of the memory.')
    anniversary: float = Field(default=0.8, ge=0, description='w6: 1, 5 and 10 years ago.')
    recently_shown: float = Field(default=1.2, ge=0, description='w7: the penalty for a repeat.')


class SelectionNumbers(_Strict):
    """How photos are chosen inside one memory."""

    diversity: float = Field(
        default=0.5, ge=0, le=1, description='The weight of "unlike what is already chosen".'
    )
    photos: int = Field(
        default=24, ge=3, le=200, description='Photos in a memory (standard length).'
    )
    max_chapters: int = Field(default=6, ge=1, le=12, description='The most chapters in a memory.')
    quality_sharpness: float = Field(
        default=0.45, ge=0, description='Weight of whole-photo sharpness in a photo`s quality.'
    )
    quality_prominence: float = Field(
        default=0.30, ge=0, description='Weight of how much the faces show in a photo`s quality.'
    )
    quality_favourite: float = Field(
        default=0.15, ge=0, description='Weight of a favourite (the heart) in a photo`s quality.'
    )
    quality_pick: float = Field(
        default=0.10, ge=0, description='Weight of a flagged pick in a photo`s quality.'
    )


class Surfacing(_Strict):
    """How many memories are offered at once."""

    max_new_per_day: int = Field(
        default=3, ge=0, le=20, description='The most new memories offered in one day.'
    )
    max_overlap: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description='The most photos a new memory may share with a saved one.',
    )
    shown_days: int = Field(
        default=30, ge=1, description='A memory seen this recently counts as recently shown.'
    )


class MemoriesProfileBody(_Strict):
    period_min_photos_month: int = Field(
        default=80, ge=1, description='Eligible photos a full calendar month needs to be offered.'
    )
    period_min_photos_year: int = Field(
        default=300, ge=1, description='Eligible photos a full calendar year needs to be offered.'
    )
    period_max_suggested: int = Field(
        default=12, ge=0, le=100, description='The most period memories suggested at once.'
    )
    minimums: CandidateMinimums = Field(default_factory=CandidateMinimums)
    weights: ScoreWeights = Field(default_factory=ScoreWeights)
    selection: SelectionNumbers = Field(default_factory=SelectionNumbers)
    surfacing: Surfacing = Field(default_factory=Surfacing)
