"""The body of the config kind ``meaning_set`` (document ``default``): the library's meanings.

A meaning is a name, a kind, a label per language, a few plain phrases and the numbers and guards that
decide which photos match (INTERFACE section 12). ``extra='forbid'``: a misspelt option is a 422, never
ignored. The scoring rule lives in :mod:`src.domain.meanings`.
"""

from __future__ import annotations

from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from src.domain.meanings import DataGuard
from src.schemas.curation.library_create import MeaningKind


MAX_MEANINGS: Final = 300
MAX_PHRASE_CHARS: Final = 80
LANGUAGE_PATTERN: Final = r'^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$'
_THRESHOLD_KEY = r'^[a-z0-9][a-z0-9_.-]*@[0-9]+$'
_PHRASE = Annotated[str, StringConstraints(min_length=1, max_length=MAX_PHRASE_CHARS)]
_Label = Annotated[str, StringConstraints(min_length=1, max_length=80)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


def _needs_english(labels: dict[str, str], what: str) -> None:
    if 'en' not in labels:
        msg = f'{what} needs an English (`en`) entry'
        raise ValueError(msg)


class MeaningThreshold(_Strict):
    photo: float = Field(
        ge=-1, le=1, description='The lowest cosine at which a photo matches the meaning.'
    )
    group: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        description='Group mode only: the lowest cosine of an event`s mean vector.',
    )
    keep_out: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        description='Kind utility only: the lowest cosine at which a photo is kept out of created '
        'outputs (memories, featured photos, slideshows) without being listed under the meaning; at '
        'most `photo`. It is fitted for recall, `photo` for precision.',
    )
    keep_out_text_min: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description='Needs `keep_out`: the band holds a photo only when the text lines cover at least '
        'this share of it; a photo with less text is let out, but a photo whose text was never read '
        'stays in the band.',
    )


class MeaningEntry(_Strict):
    name: str = Field(
        pattern=r'^[a-z][a-z0-9_]{1,39}$',
        description='The identity of the meaning; it never changes (a new name is a new meaning).',
    )
    kind: MeaningKind = Field(description='theme, event_kind, utility or setting.')
    labels: dict[Annotated[str, Field(pattern=LANGUAGE_PATTERN)], _Label] = Field(
        description='The words shown, per language code; `en` is required.'
    )
    phrases: list[_PHRASE] = Field(
        min_length=2,
        max_length=5,
        description='Plain phrases a photo of this meaning looks like; the best one counts.',
    )
    contrast_phrases: list[_PHRASE] = Field(
        default_factory=list,
        max_length=3,
        description='Phrases that look alike but are not this meaning; a photo closer to one is out.',
    )
    thresholds: dict[Annotated[str, Field(pattern=_THRESHOLD_KEY)], MeaningThreshold] = Field(
        default_factory=dict,
        description='Per image model (`model_key@version`) the measured cosines; a model with no '
        'entry has no measured threshold.',
    )
    require_classes: list[str] = Field(
        default_factory=list,
        max_length=20,
        description='Detector class names (by name): a photo needs at least one of them.',
    )
    require_class_min_share: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description='With `require_classes`: the class must be detected in a box covering at least this '
        'share of the photo (0 to 1).',
    )
    forbid_classes: list[str] = Field(
        default_factory=list,
        max_length=20,
        description='Detector class names (by name): a photo with one of them is out.',
    )
    data_guards: list[DataGuard] = Field(
        default_factory=list,
        description='no_camera_make (no camera make recorded), text_area_min (text covers enough of '
        'the photo), no_faces (no face found).',
    )
    text_area_min: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description='The share of the photo the text lines must cover; used by the guard of that name.',
    )
    mode: Literal['photo', 'group'] = Field(
        default='photo',
        description='photo: each photo is judged; group: an event is judged on the mean vector of '
        'its photos.',
    )
    min_share: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description='Group mode: the share of an event`s photos that must match alone.',
    )
    trend_scopes: list[Literal['generic', 'person', 'place']] = Field(
        default_factory=list, description='Where a theme memory of this meaning is made.'
    )
    mood: Literal['calm', 'warm', 'upbeat'] | None = Field(
        default=None, description='The mood of memories made from this meaning; none when unset.'
    )
    title_family: str | None = Field(
        default=None,
        pattern=r'^[a-z][a-z0-9_]{1,39}$',
        description='The key of the title templates of memories made from this meaning.',
    )

    @model_validator(mode='after')
    def _consistent(self) -> MeaningEntry:
        _needs_english(self.labels, f'the labels of {self.name!r}')
        _keep_out_fits(self)
        if self.require_class_min_share is not None and not self.require_classes:
            msg = 'require_class_min_share needs require_classes'
            raise ValueError(msg)
        if ('text_area_min' in self.data_guards) != (self.text_area_min is not None):
            msg = 'the guard text_area_min and the number text_area_min go together'
            raise ValueError(msg)
        if self.mode == 'group':
            if self.min_share is None:
                msg = f'{self.name!r} is a group meaning: it needs min_share'
                raise ValueError(msg)
            if any(t.group is None for t in self.thresholds.values()):
                msg = f'{self.name!r} is a group meaning: each threshold needs a group number'
                raise ValueError(msg)
        else:
            if self.min_share is not None:
                msg = f'{self.name!r} judges photos: min_share belongs to group mode'
                raise ValueError(msg)
            if any(t.group is not None for t in self.thresholds.values()):
                msg = f'{self.name!r} judges photos: the group number belongs to group mode'
                raise ValueError(msg)
        return self


def _keep_out_fits(entry: MeaningEntry) -> None:
    for model, t in entry.thresholds.items():
        if t.keep_out is None:
            if t.keep_out_text_min is not None:
                msg = f'{entry.name!r} ({model}): keep_out_text_min needs a keep_out limit'
                raise ValueError(msg)
            continue
        if entry.kind != 'utility':
            msg = f'{entry.name!r} is not a utility meaning: keep_out keeps utility photos out'
            raise ValueError(msg)
        if t.keep_out > t.photo:
            msg = f'{entry.name!r} ({model}): keep_out must be at most the photo threshold'
            raise ValueError(msg)


class MeaningSetBody(_Strict):
    meanings: list[MeaningEntry] = Field(
        max_length=MAX_MEANINGS,
        description=f'The meanings, at most {MAX_MEANINGS}; each name once.',
    )
    group_labels: dict[MeaningKind, dict[str, _Label]] = Field(
        default_factory=dict,
        description='The heading of each kind on the browse screen, per language code; `en` required.',
    )

    @model_validator(mode='after')
    def _names_once(self) -> MeaningSetBody:
        seen: set[str] = set()
        for entry in self.meanings:
            if entry.name in seen:
                msg = f'the name {entry.name!r} is listed twice'
                raise ValueError(msg)
            seen.add(entry.name)
        for kind, labels in self.group_labels.items():
            _needs_english(labels, f'the heading of {kind!r}')
        return self
