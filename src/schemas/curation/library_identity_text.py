"""Wire models of text on an object: the privacy policy, the one-text groups and the job routes.

Spec: ``09h_research_plate_text.md`` section 5.6, with chapter 5's ``INTERFACE.md`` (section 4)
winning where they differ: the modes are ``off`` and ``raw`` only (no keyed mode, so no
``key_version``), the vote over the frames of one object is ``vote`` (the spec's ``consensus``), and
the readings live in ``box_texts``. The routes are workspace routes under
``/curation/projects/{project}/...``, not ``{L}/...``: the readings belong to workspace projects.

No answer carries a reading while the effective mode is ``off``: the policy answer says so, and the
groups answer refuses to hold a group then. ``POST .../region_text/reread`` and ``.../vote`` answer
a ``JobRefWire`` (202), as the other job routes of the library do. Search adds no model: the crops
list takes ``region_text``, ``region_text_match`` and ``same_text_as``.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from src.domain.item_filter import ItemFilter
from src.schemas.curation.library_organise import (
    CountedPage,
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.wire_base import examples


IdentityTextMode = Literal['off', 'raw']
RunTrigger = Literal['region_pass', 'reread', 'vote']
OptionalItemFilter = ItemFilter | None

#: The modes this build offers, weakest first: the effective mode is the lower of mode and ceiling.
MODES_OFFERED: tuple[IdentityTextMode, ...] = ('off', 'raw')
MAX_RETENTION_DAYS = 36_500

CROP_ID = '7c0e5d1a-3b52-4c8e-9a41-6d2f8b0c3e17'
RUN_ID = 'a4b1c2d3-5e6f-4a7b-8c9d-0e1f2a3b4c5d'
JOB_ID = '0f7d3c9a-1b2e-4d5f-8a6b-7c8d9e0f1a2b'


class IdentityTextPolicy(LibraryResponse):
    """``GET`` and ``PUT {P}/identity_text/policy``: the project's privacy mode for text on an object."""

    model_config = examples(
        {
            'mode': 'raw',
            'ceiling': 'raw',
            'effective_mode': 'raw',
            'modes_offered': ['off', 'raw'],
            'raw_retention_days': 90,
            'revision': 3,
            'purge_job_id': None,
        },
        {
            'mode': 'raw',
            'ceiling': 'off',
            'effective_mode': 'off',
            'modes_offered': ['off', 'raw'],
            'raw_retention_days': None,
            'revision': 1,
            'purge_job_id': JOB_ID,
        },
    )

    mode: IdentityTextMode = Field(
        description='What the project asked for; `raw` while the project has no policy row (read by default).'
    )
    ceiling: IdentityTextMode = Field(
        description='The deployment ceiling (`OP_IDENTITY_TEXT_MAX_MODE`); no project goes above it.'
    )
    effective_mode: IdentityTextMode = Field(
        description='The lower of `mode` and `ceiling`: nothing is read, stored, shown, searched or exported while it is `off`.'
    )
    modes_offered: list[IdentityTextMode] = Field(
        description='The modes this build offers, for the mode picker.'
    )
    raw_retention_days: int | None = Field(
        description='Days a stored reading is kept in `raw` mode; null keeps it until a purge.'
    )
    revision: int = Field(
        description='Send it back as `expected_revision`; 0 while the project has no policy row.'
    )
    purge_job_id: str | None = Field(
        default=None,
        description='Set only by the `PUT` that turns a library to `off`: the `identity_text_purge` job '
        'it started, which removes the readings stored before (`GET .../jobs/{job_id}` reports its '
        'counts). Null otherwise, also when the job could not start at once (another text job was '
        'running): the periodic check starts it.',
    )

    @model_validator(mode='after')
    def _effective_is_the_lower(self) -> Self:
        lower = min(self.mode, self.ceiling, key=MODES_OFFERED.index)
        if self.effective_mode != lower:
            raise ValueError('effective_mode is the lower of mode and ceiling')
        return self


class IdentityTextPolicyUpdate(LibraryWire):
    """``PUT {P}/identity_text/policy``; the first call of a project creates its row."""

    model_config = example(mode='raw', raw_retention_days=90, expected_revision=3)

    mode: IdentityTextMode
    raw_retention_days: int | None = Field(
        default=None,
        ge=1,
        le=MAX_RETENTION_DAYS,
        description='Days a stored reading is kept; null keeps it until a purge.',
    )
    expected_revision: int = Field(
        ge=0, description='The `revision` last read; a stale one answers 409 `revision_conflict`.'
    )


class IdentityTextErrorDetail(LibraryResponse):
    """The ``detail`` of the policy route's refusals: 409 and 422."""

    model_config = example(
        error='identity_text_mode_above_ceiling',
        message='The deployment ceiling is off; the mode cannot be raw.',
    )

    error: Literal[
        'revision_conflict', 'identity_text_mode_above_ceiling', 'identity_text_unavailable'
    ]
    message: str


class RepresentativeBox(LibraryResponse):
    """One box that stands for a group: where to draw it and how to open the group."""

    model_config = example(
        crop_id=CROP_ID,
        box_id='b2',
        bbox_norm=[0.42, 0.55, 0.61, 0.63],
        thumbnail_url=f'/curation/crops/{CROP_ID}/region_thumbnail?box_id=b2',
        same_text_as=f'{CROP_ID}:b2',
    )

    crop_id: str = Field(description='The item the box belongs to.')
    box_id: str
    bbox_norm: list[float] = Field(
        min_length=4,
        max_length=4,
        description='[x1, y1, x2, y2], normalized 0..1 in the source image.',
    )
    thumbnail_url: str
    same_text_as: str = Field(
        description='`<crop_id>:<box_id>`: the `same_text_as` of the crops list that opens the group.'
    )


class IdentityTextGroup(LibraryResponse):
    """The items whose boxes carry one folded text (readings of tier partial or confident)."""

    model_config = example(
        text='AB0112XYZ987',
        n_items=14,
        first_indexed_at='2026-06-02T08:14:00Z',
        last_indexed_at='2026-06-02T08:16:30Z',
        representative=sample(RepresentativeBox),
    )

    text: str | None = Field(
        description='The folded text; null unless the effective mode is `raw`.'
    )
    n_items: int = Field(description='Items with a box of this text.')
    first_indexed_at: str
    last_indexed_at: str
    representative: RepresentativeBox


class IdentityTextGroups(CountedPage):
    """``GET {P}/identity_text/groups``: a page of groups in folded-text order; the page query is ``PageQuery``."""

    model_config = page_example(effective_mode='raw', groups=[sample(IdentityTextGroup)])

    total: int = Field(description='Groups in the list; at most 10,000 when `total_capped`.')
    effective_mode: IdentityTextMode = Field(
        description='The mode the page was read under. `off` answers no group for a library, or for a '
        'workspace whose regions are identity text; a workspace whose regions are ordinary text '
        'serves its groups under any mode.'
    )
    groups: list[IdentityTextGroup]


class RegionTextRereadRequest(LibraryWire):
    """``POST {P}/region_text/reread``: read the boxes of the items the filter keeps again.

    Answers a ``JobRefWire`` (202); the route accepts an ``Idempotency-Key`` header.
    """

    model_config = example(filter={'class_names': ['car']})

    filter: OptionalItemFilter = Field(
        default=None, description='The items to read again; null reads every item.'
    )


class RegionTextVoteRequest(LibraryWire):
    """``POST {P}/region_text/vote``: vote again over the frames of the items the filter keeps.

    Answers a ``JobRefWire`` (202); the route accepts an ``Idempotency-Key`` header.
    """

    model_config = example(filter=None)

    filter: OptionalItemFilter = Field(
        default=None, description='The items to vote over; null votes over every item.'
    )


class RegionTextRun(LibraryResponse):
    """One reader configuration and pass; codes and counts, never a reading."""

    model_config = example(
        run_id=RUN_ID,
        trigger='reread',
        reader='paddleocr_rec_trt_uint8',
        reader_version='1',
        profile_config_id=None,
        profile_revision=None,
        job_id=JOB_ID,
        started_at='2026-11-20T09:00:00Z',
        finished_at='2026-11-20T09:04:12Z',
        created_by='admin',
        counts={'boxes_read': 1840, 'boxes_changed': 212},
    )

    run_id: str
    trigger: RunTrigger
    reader: str
    reader_version: str
    profile_config_id: str | None
    profile_revision: int | None
    job_id: str | None
    started_at: str
    finished_at: str | None = Field(description='Null while the run is open.')
    created_by: str
    counts: dict[str, int] = Field(description='Counts by code; no text.')


class RegionTextRuns(CountedPage):
    """``GET {P}/region_text/runs``: the runs, newest first; the page query is ``PageQuery``."""

    model_config = page_example(runs=[sample(RegionTextRun)])

    total: int = Field(description='Runs in the list; at most 10,000 when `total_capped`.')
    runs: list[RegionTextRun]


class IdentityTextWord(LibraryResponse):
    """The words of one id: what a button or a chip says, and the one line under it."""

    model_config = example(label='Exact', help='The whole text is the same.')

    label: str = Field(description='Sentence case, no full stop.')
    help: str = Field(description='One line of help; empty when the id needs none.')


class IdentityTextWords(LibraryResponse):
    """``GET {P}/identity_text/words``: every word a text-on-an-object screen shows for an id of the
    wire, and the two sentences of an empty screen. A screen renders these and holds no word of its
    own; an id this answer lacks is shown as its humanised id."""

    model_config = example(
        modes={
            'off': sample(IdentityTextWord) | {'label': 'Off', 'help': 'No text is read.'},
            'raw': sample(IdentityTextWord)
            | {'label': 'Store the text', 'help': 'Text is stored.'},
        },
        matches={'exact': sample(IdentityTextWord)},
        tiers={
            'partial': sample(IdentityTextWord)
            | {'label': 'Partial', 'help': 'Not every character.'}
        },
        agreements={
            'agree': sample(IdentityTextWord)
            | {'label': 'Both readers agree', 'help': 'Two readers read the same text.'}
        },
        states={'pending': sample(IdentityTextWord) | {'label': 'Not read yet', 'help': ''}},
        unavailable={
            'model_not_built': sample(IdentityTextWord)
            | {'label': 'The plate detector is not installed', 'help': ''}
        },
        controls={'not_a_plate': sample(IdentityTextWord) | {'label': 'Not a plate', 'help': ''}},
        off_sentence='Text on objects is not stored',
        no_photos_sentence='No photo has this text.',
    )

    modes: dict[str, IdentityTextWord] = Field(
        description='By `IdentityTextMode` id (`off`, `raw`): the privacy mode picker.'
    )
    matches: dict[str, IdentityTextWord] = Field(
        description='By match id (`exact`, `fuzzy`, `fragment`): how a search matches.'
    )
    tiers: dict[str, IdentityTextWord] = Field(
        description='By tier id (`confident`, `partial`, `none`): how sure a reading is.'
    )
    agreements: dict[str, IdentityTextWord] = Field(
        description=(
            'By agreement id (`agree`, `disagree`, `single`, `single_line_reader`): how the two '
            'readers of one cut stand.'
        )
    )
    states: dict[str, IdentityTextWord] = Field(
        description='By state id of a photo whose plates are not shown (`pending`, `none_found`): '
        'the sentence the info panel says (`label`) and what to do next (`help`). `{kind}` in a sentence '
        "stands for the opened item's noun, `photo` or `video` (its `media_kind`)."
    )
    unavailable: dict[str, IdentityTextWord] = Field(
        description='By the reason id of `identity_text_unavailable_reason` (`model_not_built`, '
        '`footprint_off`, `gpu_too_small`, `tier_off`, `ceiling_off`): why plates cannot be read here.'
    )
    controls: dict[str, IdentityTextWord] = Field(
        description='By control id (`switch`, `corrected`, `use_reading`, `not_a_plate`, `add_plate`, '
        '`to_check`, `turn_off`, `remove_all`): what a button, a chip or a switch says (`label`) and '
        'the sentence of its confirm or help line (`help`).'
    )
    off_sentence: str = Field(
        description='The title of a screen that shows nothing because the mode is `off`.'
    )
    no_photos_sentence: str = Field(
        description='What a text search says when no photo has the text.'
    )


WIRE_MODELS = collect_wire_models(__name__, globals())
