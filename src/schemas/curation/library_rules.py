"""Wire models of the library's saved rules: ``library_rule/1``, its served schema, smart albums and
the preview of an unsaved rule.

Spec: ``10_p2a1_organise.md`` section 3 (the rule grammar), with chapter 4's ``INTERFACE.md`` winning
where they differ. The shared bases, examples and ``PhotoTile`` come from ``library_organise``; the
conventions are its own (requests forbid unknown fields, answers mark every field required, one
example per model). ``WIRE_MODELS`` is every model of the file; the exporter writes them into
``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_calendar import (
    CALENDAR_EVENT_ID,
    CalendarAlbumMode,
    CalendarAlbumState,
    CalendarEventRow,
)
from src.schemas.curation.library_organise import (
    WIRE_BASES,
    CountedPage,
    LibraryFilter,
    LibraryResponse,
    LibraryWire,
    PhotoTile,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.privacy_display import PictureRedaction
from src.schemas.curation.wire_base import StoredText, examples


SmartAlbumKind = Literal['smart_album', 'saved_search']
SmartAlbumServedKind = Literal['smart_album', 'saved_search', 'calendar_album']
RuleMatch = Literal['all', 'any', 'none']

RuleValue = (
    bool | int | float | StoredText | list[bool | int | float | StoredText] | list[list[float]]
)


class RuleCondition(LibraryWire):
    """One test of a rule: a field, an operator the schema lists for it, a value."""

    model_config = example(field='favourite', op='is', value=True)

    field: str
    op: str
    value: RuleValue


class RuleGroup(LibraryWire):
    model_config = example(
        group={
            'match': 'none',
            'rules': [{'field': 'class_name', 'op': 'contains_any', 'value': ['car']}],
        }
    )

    group: LibraryRule


class LibraryRule(LibraryWire):
    """``library_rule/1``: nested all, any or none; the schema route gives the limits."""

    model_config = example(
        match='all',
        rules=[
            {'field': 'taken_at', 'op': 'between', 'value': ['2019-06-01', '2019-08-31']},
            sample(RuleCondition),
        ],
    )

    match: RuleMatch
    rules: list[RuleCondition | RuleGroup] = Field(min_length=1)


RuleGroup.model_rebuild()
LibraryRule.model_rebuild()


class RuleFieldSpec(LibraryResponse):
    model_config = example(
        field='class_name',
        label='Objects',
        value_kind='string_list',
        operators=['contains_any', 'contains_all', 'contains_none'],
        value_source_url='/curation/projects/holiday/library/facets?fields=class_name',
    )

    field: str
    label: str
    value_kind: str
    operators: list[str]
    value_source_url: str | None = Field(description='Where the choices of the value come from.')


class RuleSchema(LibraryResponse):
    model_config = example(
        version='library_rule/1', fields=[sample(RuleFieldSpec)], max_depth=3, max_conditions=50
    )

    version: Literal['library_rule/1']
    fields: list[RuleFieldSpec]
    max_depth: int
    max_conditions: int


class RuleInvalidDetail(LibraryResponse):
    """The ``detail`` of ``422 rule_invalid``."""

    model_config = example(error='rule_invalid', message='unknown operator', path='rules[1].op')

    error: Literal['rule_invalid']
    message: str
    path: str = Field(description='The JSON path of the first fault.')


class SmartAlbumWrite(LibraryWire):
    model_config = example(
        title='Summer favorites', kind='smart_album', rule=sample(LibraryRule), pinned=False
    )

    title: StoredText = Field(min_length=1, max_length=200)
    kind: SmartAlbumKind
    rule: LibraryRule
    pinned: bool = False


class SmartAlbum(PictureRedaction):
    model_config = examples(
        {
            'smart_album_id': '7c1c2b8e-0f6a-4b9f-a7f5-3b3a9d6b0f21',
            'title': 'Summer favorites',
            'kind': 'smart_album',
            'rule': sample(LibraryRule),
            'pinned': False,
            'count': 52,
            'count_capped': False,
            'count_unknown': False,
            'broken_reason': None,
            'cover_url': None,
            'redact': [],
            'redact_pending': False,
            'revision': 1,
            'state': 'saved',
            'mode': 'sync',
            'calendar_event': None,
            'n_added': 0,
            'n_removed': 0,
        },
        {
            'smart_album_id': '9d3e4c0a-2b8c-4d1e-8f60-5c5cb1f8d243',
            'title': 'Lisbon weekend',
            'kind': 'calendar_album',
            'rule': {
                'match': 'all',
                'rules': [
                    {'field': 'calendar_event', 'op': 'during', 'value': [CALENDAR_EVENT_ID]}
                ],
            },
            'pinned': False,
            'count': 64,
            'count_capped': False,
            'count_unknown': False,
            'broken_reason': None,
            'cover_url': None,
            'redact': [],
            'redact_pending': False,
            'revision': 1,
            'state': 'suggested',
            'mode': 'add_only',
            'calendar_event': sample(CalendarEventRow),
            'n_added': 3,
            'n_removed': 1,
        },
    )

    smart_album_id: str
    title: str
    kind: SmartAlbumServedKind
    rule: LibraryRule
    pinned: bool
    count: int
    count_capped: bool = False
    count_unknown: bool = Field(
        default=False,
        description='The count timed out or the album is broken; `count` means nothing.',
    )
    broken_reason: str | None = Field(
        default=None,
        description='Why the stored rule cannot be run now; null for an album that works.',
    )
    cover_url: str | None
    revision: int
    state: CalendarAlbumState = Field(
        default='saved', description='`suggested` and `dismissed` are calendar albums.'
    )
    mode: CalendarAlbumMode = Field(
        default='sync', description='Only a calendar album has a mode that matters.'
    )
    calendar_event: CalendarEventRow | None = Field(
        default=None, description='The entry a calendar album follows; null for any other album.'
    )
    n_added: int = Field(default=0, ge=0, description='Photos the person added by hand.')
    n_removed: int = Field(default=0, ge=0, description='Photos the person took out by hand.')


class SmartAlbums(CountedPage):
    model_config = page_example(smart_albums=[sample(SmartAlbum)])

    smart_albums: list[SmartAlbum]


class RulePreviewRequest(LibraryWire):
    model_config = example(rule=sample(LibraryRule))

    rule: LibraryRule


class RulePreview(LibraryResponse):
    """Count and first page of an unsaved rule."""

    model_config = example(
        count=52, count_capped=False, count_unknown=False, photos=[sample(PhotoTile)]
    )

    count: int
    count_capped: bool = False
    count_unknown: bool = Field(
        default=False, description='The count timed out; `count` means nothing.'
    )
    photos: list[PhotoTile]


class RulePreset(LibraryResponse):
    """A ready-made rule the person can save as a smart album; its list equals the same rule
    written by hand."""

    model_config = example(
        preset_id='no_place',
        title='Photos with no place',
        help='Photos that have no position yet, so you can place them.',
        rule={'match': 'all', 'rules': [{'field': 'has_location', 'op': 'is', 'value': False}]},
    )

    preset_id: str = Field(description='Stable; a preset the grammar cannot express is not served.')
    title: str
    help: str
    rule: LibraryRule


class RulePresets(LibraryResponse):
    """``GET {L}/rules/presets``: a short, closed list, so not paged."""

    model_config = example(presets=[sample(RulePreset)])

    presets: list[RulePreset]


class SearchSaveRequest(LibraryWire):
    """``POST {L}/search/save``: keep a search as a saved search; answers a ``SmartAlbum``. Words
    or an example photo are kept and run again on the library's encoder; a filter alone is saved as
    a plain smart album."""

    model_config = example(title='Beach days', q='beach', filter={'taken_from': '2019-06-01'})

    title: StoredText = Field(min_length=1, max_length=200)
    q: StoredText | None = Field(default=None, max_length=500)
    example_image_id: str | None = Field(default=None, description='Find photos like this one.')
    filter: LibraryFilter | None = None


WIRE_MODELS = collect_wire_models(__name__, globals(), WIRE_BASES)
