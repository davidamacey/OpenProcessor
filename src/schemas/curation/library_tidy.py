"""Wire models of chapter 9's tidy and in-and-out screens: the clean-up page and its merge, the
quarantine, the zip export, the readable tree, the imports and the rules with actions.

Spec: chapter 9's ``INTERFACE.md`` sections 6 to 8. Ids are wire ids, never integer keys; every
label, category title, sentence and refusal is a served ``str``; sizes are bytes as integers; a
count that can be large carries the capped-total flags of the lists (``*_capped``, ``*_unknown``);
a paged list is a ``CountedPage``. The base classes, the filter, the selection and the example
helpers come from ``library_organise`` (one copy). Every model is new, so nothing that exists
changes; the routes that fill them come in later lanes.

Pydantic v2 models, one example each (``json_schema_extra``), exported to
``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from src.schemas.curation.library_metadata import OP_ID
from src.schemas.curation.library_organise import (
    ALBUM_ID,
    IMAGE_ID,
    MAX_SELECTION_IDS,
    CountedPage,
    LibraryFilter,
    LibraryOpResponse,
    LibraryResponse,
    LibrarySelection,
    LibraryWire,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.library_rules import LibraryRule
from src.schemas.curation.wire_base import StoredText


CleanupKind = Literal['duplicate_files', 'near_copies', 'utility', 'blurry', 'large_videos']
CleanupSkipReason = Literal[
    'locked', 'edited_copy', 'raw_pair', 'model_used', 'in_holdout', 'person_pick'
]
MAX_SKIPPED_LISTED = 100
ZipLocation = Literal['keep', 'coarse', 'drop', 'strip']
ImportSource = Literal['takeout', 'immich', 'apple_photos', 'phone']
ImportSubject = Literal['photo', 'album', 'person']
AutomationTriggerKind = Literal['ingested', 'text_read', 'meanings_done', 'person_confirmed']
AutomationActionKind = Literal['add_to_album', 'add_keyword', 'set_favourite', 'archive']

MAX_RESTORE_IDS = 500
MAX_IMPORT_ITEMS = 500
MAX_AUTOMATION_ACTIONS = 10
MAX_ZIP_PARTS = 50
EXPORT_ID = '5b7d9f13-2c4e-4a68-8b0d-1e3f5a7c9d24'
AUTOMATION_ID = '3d5f7a91-4b6c-4e80-9a2e-6c8d0f1b3a45'
ACTION_ID = '9e1b3d5f-7a8c-4d02-8f4a-0b2c4e6a8d56'
STACK_ID = '1c3e5a7b-9d0f-4a24-8b6c-2d4f6a8c0e67'
SHA256_HEX = 'b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9'


# --- clean up ---------------------------------------------------------------------------


class CleanupCategory(LibraryResponse):
    """One category of ``GET {L}/cleanup``: how many, how many bytes, and what emptying the trash
    frees apart from what quarantine only moves."""

    model_config = example(
        kind='blurry',
        title='Blurry photos',
        count=412,
        count_capped=False,
        count_unknown=False,
        bytes=1_830_000_000,
        bytes_freed=1_200_000_000,
        bytes_moved=630_000_000,
        sentence='Emptying the trash frees 1.2 GB; 630 MB sit on your folders and only move.',
        filter={'quality': 'low'},
    )

    kind: CleanupKind
    title: str
    count: int = Field(ge=0)
    count_capped: bool = Field(description='At least `count` (the count stops at the list cap).')
    count_unknown: bool = Field(description='The count timed out; `count` means nothing.')
    bytes: int = Field(ge=0, description='Bytes the category holds.')
    bytes_freed: int = Field(ge=0, description='Uploaded originals: emptying the trash frees them.')
    bytes_moved: int = Field(
        ge=0,
        description='Folder originals quarantine would move; they keep their disk space until '
        'the person deletes the quarantine folder. 0 with quarantine off.',
    )
    sentence: str = Field(description='Served: says what is freed and what is only moved.')
    filter: LibraryFilter | None = Field(
        description='The filter that opens the list; null when the list has its own route '
        '(`duplicate_files`) or is on the videos page (`large_videos`).'
    )


class Cleanup(LibraryResponse):
    """``GET {L}/cleanup``: the categories, in the order the page shows them."""

    model_config = example(categories=[sample(CleanupCategory)])

    categories: list[CleanupCategory]


class DuplicateFile(LibraryResponse):
    """A file on a watched folder that repeats a photo stored from another file."""

    model_config = example(
        image_id=IMAGE_ID,
        source_name='NAS photos',
        path='Trips/2019/IMG_0042 (copy).JPG',
        size_bytes=4_200_000,
    )

    image_id: str = Field(description='The stored photo the file repeats.')
    source_name: str
    path: str = Field(description='The file, relative to its source folder.')
    size_bytes: int = Field(ge=0, description="The stored photo's size: the same bytes.")


class DuplicateFiles(CountedPage):
    """``GET {L}/cleanup/duplicate_files``, paged by source, photo and file."""

    model_config = page_example(
        files=[sample(DuplicateFile)],
        sentence='These are files on your folders. The product never removes them.',
    )

    files: list[DuplicateFile]
    sentence: str


class CleanupMergeRequest(LibraryWire):
    """``POST {L}/cleanup/merge``: whole stacks of near copies, named or all of them; answers a
    ``LibraryOpResponse``. A dry run changes nothing."""

    model_config = example(stack_ids=[STACK_ID], dry_run=True)

    stack_ids: list[str] | None = Field(default=None, min_length=1, max_length=MAX_SELECTION_IDS)
    all_near_copies: bool = Field(
        default=False, description='Every stack of the near-copy category.'
    )
    dry_run: bool

    @model_validator(mode='after')
    def _one_form(self) -> Self:
        if (self.stack_ids is None) == (not self.all_near_copies):
            raise ValueError('give stack_ids or all_near_copies, not both and not neither')
        return self


class CleanupSkippedStack(LibraryResponse):
    """A stack the merge leaves whole, and why."""

    model_config = example(
        stack_id=STACK_ID,
        reason='person_pick',
        reason_label='You marked a photo of this stack as a pick, so it is not merged.',
    )

    stack_id: str
    reason: CleanupSkipReason
    reason_label: str = Field(description='Served: why the stack is left as it is.')


class CleanupMergeResult(LibraryOpResponse):
    """The answer of ``POST {L}/cleanup/merge``: the stacks merged (or that a dry run would merge), the
    photos that go to the trash, the stacks left whole with their reason, and the served sentence.
    ``n_photos`` counts every photo changed (keepers and trashed); ``changes`` counts them by field."""

    model_config = example(
        dry_run=True,
        n_photos=7,
        changes={'trashed': 5, 'collections': 2},
        op_id=None,
        job_id=None,
        n_stacks=2,
        n_trashed=5,
        n_skipped=1,
        capped=False,
        skipped=[sample(CleanupSkippedStack)],
        sentence='2 stacks keep their best photo; 5 photos go to the trash.',
    )

    n_stacks: int = Field(ge=0)
    n_trashed: int = Field(ge=0)
    n_skipped: int = Field(ge=0)
    capped: bool = Field(
        default=False,
        description='A dry run over every stack stopped at its cap: the counts are "at least".',
    )
    skipped: list[CleanupSkippedStack] = Field(
        max_length=MAX_SKIPPED_LISTED,
        description=f'The first {MAX_SKIPPED_LISTED} stacks left whole; `n_skipped` counts all.',
    )
    sentence: str


# --- quarantine -------------------------------------------------------------------------


class QuarantineItem(LibraryResponse):
    """One original moved aside instead of left in place when the trash was emptied."""

    model_config = example(
        item_id=SHA256_HEX,
        source_name='NAS photos',
        path='Trips/2019/IMG_0042.JPG',
        size_bytes=4_200_000,
        quarantined_at='2026-11-20T09:00:00Z',
        ready_to_delete=False,
        state_label='Held for 30 days',
    )

    item_id: str = Field(description='The hex SHA-256 of the content: the tombstone it belongs to.')
    source_name: str
    path: str = Field(description='Where the file was, relative to its source folder.')
    size_bytes: int = Field(ge=0)
    quarantined_at: str
    ready_to_delete: bool = Field(
        description='Past `quarantine_days`: the person may delete it; the product never does.'
    )
    state_label: str


class Quarantine(CountedPage):
    """``GET {L}/quarantine``, newest first."""

    model_config = page_example(
        enabled=True,
        days=30,
        items=[sample(QuarantineItem)],
        refusals=[],
        sentence='Files are moved into a hidden folder of their source and never deleted.',
    )

    enabled: bool = Field(description='The library setting `quarantine`.')
    days: int = Field(ge=0, description='The library setting `quarantine_days`.')
    items: list[QuarantineItem]
    refusals: list[str] = Field(description='Served: files a move refused, and why.')
    sentence: str


class QuarantineRestoreRequest(LibraryWire):
    """``POST {L}/quarantine/restore``: answers a ``LibraryOpResponse``."""

    model_config = example(item_ids=[SHA256_HEX])

    item_ids: list[str] = Field(min_length=1, max_length=MAX_RESTORE_IDS)


# --- zip export and the readable tree ---------------------------------------------------


class ZipChoice(LibraryResponse):
    """One location choice of a zip, with the words that go with it and whether the library's location
    policy allows it (a refused choice is served with the reason, never left out of the list)."""

    model_config = example(
        value='coarse',
        label='Blur the place',
        help='Positions in the copies are rounded to about 1 km, and place names below the city are removed.',
        allowed=True,
        reason=None,
    )

    value: ZipLocation
    label: str
    help: str
    allowed: bool
    reason: str | None = Field(description='Served when `allowed` is false.')


class ZipEstimateRequest(LibraryWire):
    """``POST {L}/exports/zip/estimate``: the parts of the selection the dialog would start as one zip."""

    model_config = example(parts=[{'image_ids': [IMAGE_ID]}])

    parts: list[LibrarySelection] = Field(min_length=1, max_length=MAX_ZIP_PARTS)


class ZipEstimate(LibraryResponse):
    """What the zip dialog needs before it starts: the location choices under the library's policy, and the
    size of the zips. Sizes are decimal bytes; ``refusal`` is a served sentence and the start is refused
    while it is set."""

    model_config = example(
        choices=[
            {
                'value': 'keep',
                'label': 'Keep the place',
                'help': 'Each copy says where its photo was taken.',
                'allowed': False,
                'reason': "The library's location policy does not allow this choice.",
            },
            sample(ZipChoice),
        ],
        n_photos=120,
        n_photos_capped=False,
        size_bytes=504_000_000,
        refusal=None,
        sentence='The zip will hold 120 photos, about 504 MB. It is kept for 72 hours.',
    )

    choices: list[ZipChoice]
    n_photos: int = Field(ge=0, description='Photos a zip can take, over all parts.')
    n_photos_capped: bool = Field(description='True when the count stopped at the cap.')
    size_bytes: int = Field(ge=0)
    refusal: str | None
    sentence: str


class ZipExportRequest(LibraryWire):
    """``POST {L}/exports/zip``: the parts of a selection as one zip of their originals (a part is one
    ``LibrarySelection``; a selection of many single photos is sent as several); answers a job reference
    whose id is the export id. ``location`` is never more than the library's location policy allows."""

    model_config = example(
        parts=[{'image_ids': [IMAGE_ID]}],
        location='coarse',
        sidecars=True,
        embed_tags=True,
        raw_sidecars=True,
    )

    parts: list[LibrarySelection] = Field(min_length=1, max_length=MAX_ZIP_PARTS)
    location: ZipLocation = Field(
        default='keep',
        description='`keep` the position, `coarse` it, `drop` it, or `strip` every detail, in the copy.',
    )
    sidecars: bool = Field(default=False, description='Put a sidecar beside each original.')
    embed_tags: bool = Field(
        default=True,
        description='Write keywords, title, caption, rating, capture time, the export template and, where the '
        'privacy settings allow, people into each copy (JPEG, HEIC, TIFF, PNG, WebP, DNG). `strip` writes none. A '
        "share's zip never does.",
    )
    raw_sidecars: bool = Field(
        default=True,
        description='A camera RAW (other than DNG) gets an XMP sidecar beside it holding the same tags; the RAW '
        'file itself is never written. `strip` writes none.',
    )


class ZipExport(LibraryResponse):
    """``GET {L}/exports/{export_id}``."""

    model_config = example(
        export_id=EXPORT_ID,
        state='completed',
        state_label='Ready',
        n_photos=120,
        progress_photos=120,
        location='coarse',
        sidecars=True,
        size_bytes=504_000_000,
        created_at='2026-11-27T10:00:00Z',
        expires_at='2026-11-30T10:00:00Z',
        file_url=f'/curation/projects/holiday/library/exports/{EXPORT_ID}/file',
        sentence='The file is kept for 72 hours.',
    )

    export_id: str
    state: str = Field(description='A job status (`src/domain/job_states.py`).')
    state_label: str
    n_photos: int = Field(ge=0)
    progress_photos: int = Field(ge=0, description='Photos written so far.')
    location: ZipLocation
    sidecars: bool
    size_bytes: int | None = Field(description='Null until the file is written.')
    created_at: str
    expires_at: str | None
    file_url: str | None = Field(description='Null until the file is ready and while it lasts.')
    sentence: str


class StorageTree(LibraryResponse):
    """``GET {L}/storage_tree``: the readable tree of hard links to uploaded originals."""

    model_config = example(
        enabled=True,
        template='{yyyy}/{yyyy}-{MM}-{dd}/{filename}',
        n_links=18_200,
        n_pending=40,
        last_built_at='2026-11-27T02:00:00Z',
        refusal=None,
        sentence='Share the tree read-only: its files are the originals.',
    )

    enabled: bool = Field(description='The library setting `storage_tree`.')
    template: str = Field(description='The library setting `storage_tree_template`.')
    n_links: int = Field(ge=0)
    n_pending: int = Field(ge=0, description='Photos with no link yet, or a stale one.')
    last_built_at: str | None
    refusal: str | None = Field(description='Served: why the tree cannot be kept (a bucket store).')
    sentence: str


# --- imports ----------------------------------------------------------------------------


class ImportItem(LibraryWire):
    """One item of an import batch. A field left null was not in the source and is never compared
    or written.

    A time comes one of two ways: ``taken_local`` (the wall clock of the photo, no zone, with the
    ``offset_minutes`` the source knows, Immich) or ``taken_utc`` (an instant in UTC and no zone, Google
    Takeout): the server turns the instant into the photo's own wall clock by the offset it holds."""

    model_config = example(
        subject_kind='photo',
        source_ref='Google Photos/Trip/IMG_0042.JPG',
        image_id=IMAGE_ID,
        taken_utc='2019-06-14T17:22:05Z',
        albums=['Google Photos/Trip to Lisbon'],
        favourite=True,
        description='The first pastel de nata',
        latitude=38.7223,
        longitude=-9.1393,
    )

    subject_kind: ImportSubject = 'photo'
    source_ref: StoredText = Field(
        min_length=1, max_length=1024, description="The source's own id."
    )
    image_id: str | None = Field(default=None, description='The id the product gave the file.')
    title: StoredText | None = Field(
        default=None, max_length=200, description='Album title or name.'
    )
    taken_local: str | None = Field(default=None, description='ISO date-time, no zone.')
    offset_minutes: int | None = Field(
        default=None, ge=-720, le=840, description='The UTC offset of `taken_local`, when known.'
    )
    taken_utc: str | None = Field(default=None, description='ISO instant in UTC, with `Z`.')
    albums: list[StoredText] | None = Field(
        default=None, max_length=200, description='Album `source_ref`s.'
    )
    favourite: bool | None = None
    archived: bool | None = None
    description: StoredText | None = Field(default=None, max_length=5000)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    altitude_m: float | None = None
    place_is_estimate: bool = Field(
        default=False,
        description="The source guessed the position (it is not the camera's): it never replaces one the library has.",
    )

    @model_validator(mode='after')
    def _what_the_subject_needs(self) -> Self:
        if self.subject_kind == 'photo' and self.image_id is None:
            raise ValueError('a photo item needs image_id')
        if self.subject_kind != 'photo' and self.title is None:
            raise ValueError('an album or person item needs title')
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError('give latitude and longitude together')
        if self.taken_local is not None and self.taken_utc is not None:
            raise ValueError('give taken_local or taken_utc, not both')
        if self.offset_minutes is not None and self.taken_local is None:
            raise ValueError('an offset belongs to taken_local')
        _check_instant(self.taken_local, aware=False, name='taken_local')
        _check_instant(self.taken_utc, aware=True, name='taken_utc')
        return self


def _check_instant(value: str | None, *, aware: bool, name: str) -> None:
    if value is None:
        return
    try:
        parsed = dt.datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f'{name} is not an ISO date-time') from exc
    if (parsed.tzinfo is not None) != aware:
        raise ValueError(f'{name} {"needs" if aware else "takes no"} a zone')
    if not dt.MINYEAR < parsed.year < dt.MAXYEAR:
        raise ValueError(f'{name} is at the end of the date range: no offset can be applied to it')


class ImportBatchRequest(LibraryWire):
    """``POST {L}/imports/{kind}/batch``: the source kind is in the path."""

    model_config = example(items=[sample(ImportItem)])

    items: list[ImportItem] = Field(min_length=1, max_length=MAX_IMPORT_ITEMS)


class ImportBatchResult(LibraryResponse):
    """What one batch did, one count per outcome of its items."""

    model_config = example(
        n_items=3,
        written=1,
        unchanged=1,
        kept_person_change=1,
        refused=0,
        no_zone=0,
        refusals=[],
        op_id=OP_ID,
        sentence='1 changed, 1 already up to date, 1 kept your change.',
    )

    n_items: int = Field(ge=0)
    written: int = Field(ge=0, description='Items with at least one claim written.')
    unchanged: int = Field(ge=0, description='Items whose source values were already imported.')
    kept_person_change: int = Field(
        ge=0, description='Items where a person changed the field since: their change stands.'
    )
    refused: int = Field(ge=0)
    no_zone: int = Field(ge=0, description='Photos whose time was written with no time zone.')
    refusals: list[str] = Field(description='Served: one sentence per refused item.')
    op_id: str | None = Field(description='The operation (undo it by id); null when none written.')
    sentence: str


class ImportedItem(LibraryResponse):
    """One item an earlier import brought in."""

    model_config = example(
        source_kind='takeout',
        source_label='Google Takeout',
        subject_kind='photo',
        subject_label='Photo',
        source_ref='Google Photos/Trip/IMG_0042.JPG',
        image_id=IMAGE_ID,
        album_id=None,
        imported_at='2026-11-20T09:00:00Z',
        op_id=OP_ID,
    )

    source_kind: ImportSource
    source_label: str = Field(description='Served: the source in words.')
    subject_kind: ImportSubject
    subject_label: str = Field(description='Served: what the item is, in words.')
    source_ref: str
    image_id: str | None
    album_id: str | None
    imported_at: str
    op_id: str | None


class Imports(CountedPage):
    """``GET {L}/imports``, newest first."""

    model_config = page_example(
        imports=[sample(ImportedItem)],
        sentence=(
            'Imports run from the command line, outside this page. Run an import again to bring in '
            'changes: what is already in stays as it is, and what you changed here is kept.'
        ),
    )

    imports: list[ImportedItem]
    sentence: str


# --- rules with actions -----------------------------------------------------------------


class AutomationTrigger(LibraryWire):
    """When a rule looks at a photo: a state the photo has reached."""

    model_config = example(kind='text_read')

    kind: AutomationTriggerKind


class AutomationAction(LibraryWire):
    """One thing a rule does. ``action_id`` is given at save and kept across revisions."""

    model_config = example(kind='add_to_album', action_id=ACTION_ID, album_id=ALBUM_ID)

    kind: AutomationActionKind
    action_id: str | None = Field(default=None, description='Null in a new action; set at save.')
    album_id: str | None = Field(default=None, description='For `add_to_album`.')
    keyword: StoredText | None = Field(
        default=None, min_length=1, max_length=500, description='A keyword path, for `add_keyword`.'
    )

    @model_validator(mode='after')
    def _what_the_kind_needs(self) -> Self:
        wants = {
            'album_id': self.kind == 'add_to_album',
            'keyword': self.kind == 'add_keyword',
        }
        for name, needed in wants.items():
            if (getattr(self, name) is not None) != needed:
                raise ValueError(
                    f'{name} goes with {"exactly" if needed else "no"} its action kind'
                )
        return self


class Automation(LibraryWire):
    """A rule: a trigger, a filter in the rule grammar and actions from the closed list. It is the
    body of the revisioned document of kind ``library_automation``; an answer also names the rule
    and its revision (a request leaves them out: the path names the rule)."""

    model_config = example(
        title='Receipts to the Receipts album',
        enabled=True,
        trigger=sample(AutomationTrigger),
        filter=sample(LibraryRule),
        actions=[sample(AutomationAction)],
        rule_id=AUTOMATION_ID,
        revision=2,
    )

    title: StoredText = Field(min_length=1, max_length=200)
    enabled: bool = True
    trigger: AutomationTrigger
    filter: LibraryRule
    actions: list[AutomationAction] = Field(min_length=1, max_length=MAX_AUTOMATION_ACTIONS)
    rule_id: str | None = Field(default=None, description='Set in an answer only.')
    revision: int | None = Field(default=None, ge=1, description='Set in an answer only.')


class AutomationOption(LibraryResponse):
    """One choice of the rule editor: a trigger or an action by its kind, with the words to show. ``needs``
    names what an action asks of the person besides its kind (an album or a keyword)."""

    model_config = example(kind='add_to_album', label='Add to an album', needs='album')

    kind: str
    label: str
    needs: Literal['album', 'keyword'] | None = None


class Automations(CountedPage):
    """``GET {L}/automations``: the rules, and with every page the closed lists a rule is built from."""

    model_config = page_example(
        automations=[sample(Automation)],
        triggers=[sample(AutomationOption)],
        actions=[sample(AutomationOption)],
        max_actions=MAX_AUTOMATION_ACTIONS,
    )

    automations: list[Automation]
    triggers: list[AutomationOption] = Field(description='The moments a rule can look at a photo.')
    actions: list[AutomationOption] = Field(
        description='The things a rule can do, and nothing else.'
    )
    max_actions: int = Field(description='The most actions one rule holds.')


class AutomationPreview(LibraryResponse):
    """``POST {L}/automations/{rule_id}/preview``: how many photos the rule would act on now."""

    model_config = example(
        n_photos=38,
        n_photos_capped=False,
        n_photos_unknown=False,
        sentence='The rule would act on 38 photos now.',
    )

    n_photos: int = Field(ge=0)
    n_photos_capped: bool
    n_photos_unknown: bool
    sentence: str


class AutomationRun(LibraryResponse):
    """One action of a rule on a batch of photos: one operation the person can undo."""

    model_config = example(
        op_id=OP_ID,
        action_id=ACTION_ID,
        action='add_to_album',
        n_photos=12,
        ran_at='2026-11-27T10:05:00Z',
        undone=False,
        sentence='Added 12 photos to Receipts.',
    )

    op_id: str
    action_id: str
    action: AutomationActionKind
    n_photos: int = Field(ge=0)
    ran_at: str
    undone: bool
    sentence: str


class AutomationRuns(CountedPage):
    """``GET {L}/automations/{rule_id}/runs``, newest first."""

    model_config = page_example(runs=[sample(AutomationRun)])

    runs: list[AutomationRun]


# --- the export template ---------------------------------------------------------------


class ExportTemplate(LibraryResponse):
    """``GET`` and ``PUT {L}/exports/template``: who an exported file says it is by and from."""

    model_config = example(
        creator='Bob Smith',
        rights='(c) 2026 Bob Smith',
        credit='Bob Smith Photography',
        usage_terms='Not for sale',
        revision=2,
        json_schema={'type': 'object'},
    )

    creator: str | None
    rights: str | None
    credit: str | None
    usage_terms: str | None
    revision: int = Field(
        description='0 until the template is saved; every save is a new revision.'
    )
    json_schema: dict[str, Any] = Field(
        description='The JSON Schema of the template document, from the model the server validates with.'
    )


class ExportTemplatePut(LibraryWire):
    model_config = example(
        creator='Bob Smith',
        rights='(c) 2026 Bob Smith',
        credit=None,
        usage_terms=None,
        expected_revision=2,
    )

    creator: str | None = Field(max_length=300)
    rights: str | None = Field(max_length=300)
    credit: str | None = Field(max_length=300)
    usage_terms: str | None = Field(max_length=300)
    expected_revision: int = Field(
        ge=0, description='The `revision` edited against (0 creates it); 409 on a mismatch.'
    )


WIRE_MODELS = collect_wire_models(__name__, globals())
