"""The body of the config kind ``memories_profile`` (document ``default``): how a library's memories are
offered and chosen (``30_p2c_create.md`` sections 4.1, 4.3 and 4.4).

Every number the engine uses is a field here, so a person's saved numbers are the ones used and nothing
is refitted. ``extra='forbid'``: a misspelt key is a 422, never ignored.
"""

from __future__ import annotations

import calendar
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator


def _month_day(value: str) -> str:
    month, day = int(value[:2]), int(value[3:])
    if not 1 <= month <= 12 or not 1 <= day <= calendar.monthrange(2024, month)[1]:
        raise ValueError(f'{value} is not a day of the year')
    return value


MonthDay = Annotated[str, Field(pattern=r'^\d{2}-\d{2}$'), AfterValidator(_month_day)]
AnniversaryYear = Annotated[int, Field(ge=1, le=50)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


class CandidateMinimums(_Strict):
    """The fewest eligible photos a candidate needs before it is offered."""

    on_this_day: int = Field(
        default=8, ge=1, description='Photos of today, three days either side.'
    )
    trip: int = Field(default=15, ge=1, description='Photos of a trip.')
    event: int = Field(default=15, ge=1, description='Photos of an event.')
    event_moments: int = Field(
        default=8,
        ge=1,
        description='A memory of any kind needs at least this many distinct moments (photos left after '
        'look-alikes and bursts are thinned), else it is not made; the Events list shows no event or trip '
        'of fewer photos.',
    )
    day_moments: int = Field(
        default=24,
        ge=1,
        description='An event of one day with nothing about it but its many photos (not away from home, no '
        'first visit, reunion, group or occasion) needs at least this many distinct moments: the '
        'standard length of a memory. A start value, not measured.',
    )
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
    group: int = Field(
        default=12,
        ge=1,
        description='Photos of a group memory: the photos of its gatherings that show at least two of its '
        'members.',
    )
    group_days: int = Field(
        default=5, ge=1, description='Days a group has gathered before it makes a memory.'
    )
    group_span_days: int = Field(
        default=180,
        ge=0,
        description='Days between the first and the last gathering of a group that makes a memory.',
    )
    last_seen: int = Field(
        default=8,
        ge=1,
        description='Photos of a last-time-with memory: the photos with the person at the last event they '
        'were at (under `event_moments` distinct moments it is not made).',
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
        default=0.3, ge=0, le=1, description='The weight of "unlike what is already chosen".'
    )
    lookalike_cosine: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description='Two photos of one memory never have a frame cosine this high (0: no thinning). Unset: the '
        "measured value of the library's frame space (0.72 for PE, 0.765 for MobileCLIP2-S2). Not the stack "
        'cut (0.98): photos 3 s apart have a median cosine of 0.94.',
    )
    burst_seconds: float = Field(
        default=10.0,
        ge=0,
        description='Two photos of one memory are never taken this many seconds or less apart (a burst is '
        'one moment, whatever its frames look like; 0: no such rule). Photos 3 s apart have a median frame '
        'cosine of 0.94.',
    )
    period_rest_share: float = Field(
        default=0.25,
        ge=0,
        le=1,
        description="A month memory holds the photos of the month's standout events and this share of the "
        'best of its other photos (before the look floor and the thinning). A start value, not measured.',
    )
    photos: int = Field(
        default=24,
        ge=3,
        le=200,
        description='Photos in a memory (standard length), at most the distinct moments it has.',
    )
    photos_per_extra_day: int = Field(
        default=1, ge=0, description='A memory of several days holds this many more photos a day.'
    )
    photos_max: int = Field(
        default=30, ge=3, le=200, description='The most photos of a memory of several days.'
    )
    max_chapters: int = Field(default=6, ge=1, le=12, description='The most chapters in a memory.')
    quality_sharpness: float = Field(
        default=0.15,
        ge=0,
        description='Weight of whole-photo sharpness in a photo`s quality (the stored measure is far '
        'above the blur limit for most photos, so it ranks little).',
    )
    quality_look: float = Field(
        default=0.40,
        ge=0,
        description='Weight of the zero-shot look score of the frame vector in a photo`s quality.',
    )
    quality_smile: float = Field(
        default=0.0,
        ge=0,
        description='Weight of the share of smiling main faces in a photo`s quality. 0 (off) until smiles are '
        'checked on real photos; counts only while faces are on and not covered in the app.',
    )
    eyes_open_cover: bool = Field(
        default=True,
        description='A cover or best shot is not a photo with a main face whose eyes are closed while an '
        'open-eyed photo of similar quality exists. Counts only while faces are on and not covered in the app.',
    )
    look_floor: float = Field(
        default=0.30,
        ge=0,
        lt=1,
        description='The lowest share of a memory pool by look score that is dropped before the choice.',
    )
    look_floor_face: float = Field(
        default=0.15,
        ge=0,
        lt=1,
        description='The same share for a photo with a face (people are kept more readily).',
    )
    quality_prominence: float = Field(
        default=0.30, ge=0, description='Weight of how much the faces show in a photo`s quality.'
    )
    quality_favourite: float = Field(
        default=0.15, ge=0, description='Weight of a favorite (the heart) in a photo`s quality.'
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
    max_events_per_month: int = Field(
        default=5,
        ge=0,
        description='The most event memories one month keeps, the most notable first (0: no cap). Apple '
        "Photos' Months view shows up to five significant events a month.",
    )
    shown_days: int = Field(
        default=30, ge=1, description='A memory seen this recently counts as recently shown.'
    )
    year_in_review_from: MonthDay = Field(
        default='12-20', description='The year in review is offered from this day (`MM-DD`) ...'
    )
    year_in_review_to: MonthDay = Field(
        default='01-06', description='... to this day of the next year (`MM-DD`).'
    )


class Lifecycle(_Strict):
    """When a memory is still collecting, when it is stale, and which years it comes back."""

    quiet_days: int = Field(
        default=7, ge=1, description='An event or trip is a draft until its last photo is this old.'
    )
    stale_days: int = Field(
        default=14,
        ge=1,
        description='A suggested memory no night makes any more is deleted after this many days.',
    )
    anniversary_years: list[AnniversaryYear] = Field(
        default=[1, 2, 5, 10],
        min_length=1,
        max_length=8,
        description='A memory comes back this many years after its period.',
    )

    @field_validator('anniversary_years')
    @classmethod
    def _distinct(cls, years: list[int]) -> list[int]:
        if len(set(years)) != len(years):
            raise ValueError('the years must be distinct')
        return years


class Rediscover(_Strict):
    """The memory of photos nobody has looked at for a long time."""

    min_age_years: int = Field(default=2, ge=1, description='Only photos at least this old.')
    unseen_days: int = Field(
        default=365, ge=1, description='Not shown or opened for this many days.'
    )
    min_photos: int = Field(default=12, ge=1, description='The fewest photos a memory needs.')
    per_year: int = Field(default=60, ge=1, description='The most photos taken from one year.')


class StandoutBar(_Strict):
    """When an event stands out: an ordinary day is no memory and no entry of the notable Events list
    (``src/domain/event_standout.py``). Each signal is a term from 0 to 1; the weighted sum must reach
    ``threshold``."""

    threshold: float = Field(
        default=0.8,
        ge=0,
        description='The score an event needs to stand out (the sum of weight x term).',
    )
    weight_away: float = Field(
        default=1.0,
        ge=0,
        description='An outing away from home: a trip, or an event far from home.',
    )
    weight_span: float = Field(
        default=0.6, ge=0, description='An event that spans several calendar days.'
    )
    weight_volume: float = Field(
        default=0.8, ge=0, description="Many more photos than the library's usual day."
    )
    weight_place: float = Field(
        default=0.5, ge=0, description='A place seen rarely, or for the first time.'
    )
    weight_people: float = Field(
        default=0.3,
        ge=0,
        description='People in the photos: every person cluster seen in `people_min_photos` photos of '
        'the event, a named one counting twice. Lower than the other terms: part of what it rewarded is '
        'now the group and reunion terms.',
    )
    weight_first: float = Field(
        default=0.5,
        ge=0,
        description='The first visit to a country other than home, or to a town far from home.',
    )
    weight_reunion: float = Field(
        default=0.5,
        ge=0,
        description='An important person, or a group, is together again after a long gap.',
    )
    weight_group: float = Field(
        default=0.3, ge=0, description='A group of people who often are together is there.'
    )
    weight_occasion: float = Field(
        default=0.3, ge=0, description='A holiday, or the birthday of a person who is there.'
    )
    span_days_full: int = Field(
        default=3, ge=2, description='The span term is full at this many calendar days.'
    )
    volume_factor: float = Field(
        default=6.0,
        gt=1,
        description="The volume term is full at this many times the library's usual day.",
    )
    rare_place_events: int = Field(
        default=2, ge=1, description='A place label with at most this many events is rare.'
    )
    run_member_share: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description='Outings on consecutive days are one memory when each reaches this share of the '
        'threshold and one reaches the threshold (0: a day is never joined; a library with no GPS has no '
        'trips, so a stay of several days is found this way).',
    )
    run_max_days: int = Field(
        default=3,
        ge=0,
        description='A run of standout days longer than this many calendar days is cut into even pieces of at '
        'most this many days, each a memory of its own when it holds a notable day (0: never cut). On the owner '
        'library a week of busy days at home was one memory of 30 photos from 172 distinct moments.',
    )
    people_full: int = Field(
        default=10,
        ge=1,
        description='The people term is full at this many people (a named one counts twice).',
    )
    people_min_photos: int = Field(
        default=2,
        ge=1,
        description='A person counts for an event seen in at least this many photos.',
    )
    utility_day_share: float = Field(
        default=0.3,
        gt=0,
        le=1,
        description='A single day at home whose photos are at least this share screenshots, documents or '
        'receipts (a utility meaning, its keep-out band or the file metadata) does not stand out (1: only a '
        'day of nothing else). A start value, not measured.',
    )
    reunion_gap_days: int = Field(
        default=365,
        ge=30,
        description='A person or group is together again after at least this many days (or three times '
        'their usual gap between days together, when that is longer).',
    )


class ThemeEvidence(_Strict):
    """When a meaning of an event may name it in a title (``src/domain/meaning_evidence.py``): enough of its
    photos support it, its score is above a floor and it leads the other meanings of its kind. Otherwise the
    title is the neutral row of the table (the date or the place)."""

    min_share: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description='The share of the event photos that must match the meaning alone.',
    )
    min_score: float = Field(
        default=0.18,
        ge=0,
        description="The lowest match score that names an event: the encoder's phrase floor (0.1795 for "
        'the PE encoder; set 0.2447 for MobileCLIP).',
    )
    margin: float = Field(
        default=0.02, ge=0, description='The lead over the second best meaning of the same kind.'
    )


class GraphProfile(_Strict):
    """The numbers the memories knowledge graph is built with (``docs/design/photo_library/knowledge_graph_plan.md``
    sections 7.2 to 7.6). The graph is derived: a changed number rewrites the rows of the stages that read it at the
    next build, and nothing a person decided is touched."""

    half_life_days: int = Field(
        default=730,
        gt=0,
        le=36500,
        description='Days after which a shared event counts half as much toward how often two people are '
        'together.',
    )
    together_bonus: float = Field(
        default=0.5,
        ge=0,
        le=5,
        description='The extra weight of two people in the same photo over two people at the same event.',
    )
    frequent_min_days: int = Field(
        default=3, ge=1, description='Distinct days a place needs before it is a frequent place.'
    )
    frequent_min_span_days: int = Field(
        default=14,
        ge=0,
        description='Days between the first and the last visit of a frequent place.',
    )
    home_min_days: int = Field(
        default=4, ge=1, description='Distinct days a place needs before it can be a residence.'
    )
    home_min_span_days: int = Field(
        default=30,
        ge=0,
        description='Days between the first and the last visit of a residence.',
    )
    group_min_person_days: int = Field(
        default=3,
        ge=1,
        description='Days a person must be present before they are part of a group.',
    )
    group_min_days: int = Field(
        default=3, ge=1, description='Days a group must have gathered before it is kept.'
    )
    group_min_span_days: int = Field(
        default=60,
        ge=0,
        description='Days between the first and the last gathering of a kept group.',
    )
    group_max_size: int = Field(default=8, ge=2, le=50, description='The most people in one group.')
    person_min_days: int = Field(
        default=3,
        ge=1,
        description='Days a person is present before they count as an important person for the triggers '
        '(a named person always does).',
    )
    interpolate_hours: int = Field(
        default=36,
        gt=0,
        le=720,
        description='A position is estimated from located photos at most this many hours away on both sides.',
    )
    interpolate_km: float = Field(
        default=100,
        gt=0,
        le=5000,
        description='...and at most this many kilometres apart from each other.',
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
    lifecycle: Lifecycle = Field(default_factory=Lifecycle)
    rediscover: Rediscover = Field(default_factory=Rediscover)
    standout: StandoutBar = Field(default_factory=StandoutBar)
    theme_evidence: ThemeEvidence = Field(default_factory=ThemeEvidence)
    graph: GraphProfile = Field(default_factory=GraphProfile)
