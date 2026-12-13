"""The print documents a person creates and reads (``INTERFACE.md`` sections 10 and 11): the profiles and
templates the create dialog offers, and the documents themselves.

Every sentence comes from :mod:`src.domain.print_words`; the catalogue and the templates are the data files
(``examples/print/profiles.json``, ``templates.json``). Routes call one function of this module each.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Final

from src.clients.storage.roots import build_rooted_store
from src.config.project_context import project_api_base
from src.config.storage import storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.repos import (
    library_memory_reads as reads,
    library_memory_views as memory_views,
    print_documents as repo,
    print_outputs as outputs,
)
from src.db.repos.photo_reads import pin_pictures
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import project_tx
from src.domain import print_words
from src.domain.print_defaults import paper_size_of
from src.domain.print_geometry import PrintCatalogue, PrintCatalogueError, Profile, load_catalogue
from src.domain.print_layout import Template, book_fixed_pages, load_templates, min_book_photos
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_prints import (
    PageSize,
    PrintCreate,
    PrintDocument,
    PrintKindInfo,
    PrintProfile,
    PrintProfiles,
    Prints,
    PrintSize,
    PrintStarted,
    PrintTemplate,
    PrintTemplates,
    TemplateSlot,
    TemplateText,
)
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.jobs.service import start_job
from src.services.library import albums, settings as library_settings
from src.services.library.memories.detail import get_memory, not_found
from src.services.library.memories.eligibility import Eligibility, eligibility
from src.services.library.prints import layout_job, output_state, picks, served
from src.services.privacy.cover_redaction import covers_by_key
from src.services.privacy.redact_boxes import PhotoRedaction
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import JobRow
    from src.schemas.curation.library_prints import PrintKind, PrintSource

LAYOUT_KIND: Final = 'library_print_layout'
LIST_SORT_ID: Final = 'prints'
DEFAULT_PROFILE_ID = 'office'
"""The profile of an office printer: the one that takes every kind and needs no shop."""


def _profile(p: Profile) -> PrintProfile:
    return PrintProfile(
        profile_id=p.profile_id,
        title=p.title,
        description=p.description,
        kinds=list(p.kinds),
        standard=p.standard,
        bleed_mm=p.bleed_mm,
        safe_mm=p.safe_mm,
        gutter_mm=p.gutter_mm,
        page_size_ids=list(p.page_size_ids),
        min_pages=p.min_pages,
        max_pages=p.max_pages,
        page_step=p.page_step,
        cover_pages=p.cover_pages,
        first_page_side=p.first_page_side,
        summary=print_words.profile_summary(p.standard, p.bleed_mm),
        source_url=p.source_url,
        checked_on=p.checked_on,
    )


def profiles_wire(catalogue: PrintCatalogue, holiday_country: str | None) -> PrintProfiles:
    """The profiles route's answer: the catalogue with the defaults of the library's country (paper size)."""
    paper = paper_size_of(holiday_country)
    return PrintProfiles(
        kinds=[
            PrintKindInfo(kind=kind, label=label, description=description)
            for kind, (label, description) in print_words.KIND_WORDS.items()
        ],
        profiles=[_profile(p) for p in catalogue.profiles],
        page_sizes=[
            PageSize(
                page_size_id=s.page_size_id,
                title=s.title,
                width_mm=s.width_mm,
                height_mm=s.height_mm,
            )
            for s in catalogue.page_sizes
        ],
        print_sizes=[
            PrintSize(
                print_size_id=s.print_size_id,
                title=s.title,
                width_mm=s.width_mm,
                height_mm=s.height_mm,
            )
            for s in catalogue.print_sizes
        ],
        default_profile_id=DEFAULT_PROFILE_ID,
        default_page_size_id=f'{paper}_portrait',
    )


async def profiles(session: AsyncSession, project: uuid.UUID) -> PrintProfiles:
    """``GET {L}/prints/profiles``: every profile, page size and print size, with this library's defaults."""
    async with project_tx(session, project):
        values = await library_settings.read_values(session, project)
    return profiles_wire(load_catalogue(), values.holiday_country)


def _template(t: Template) -> PrintTemplate:
    return PrintTemplate(
        template_id=t.template_id,
        kind=t.kind,
        role=t.role,
        title=t.title,
        n_photos=t.n_photos,
        slots=[TemplateSlot(box=list(s.box), to_trim=sorted(s.to_trim)) for s in t.slots],
        texts=[
            TemplateText(
                role=x.role,
                box=list(x.box),
                max_chars=x.max_chars,
                alt_box=None if x.alt_box is None else list(x.alt_box),
                for_slot=x.for_slot,
            )
            for x in t.texts
        ],
    )


def templates(kind: PrintKind | None) -> PrintTemplates:
    """``GET {L}/prints/templates``: the page templates, of one kind when ``kind`` is given."""
    return PrintTemplates(
        templates=[_template(t) for t in load_templates() if kind is None or t.kind == kind]
    )


def _chosen(body: PrintCreate) -> Profile:
    """The profile of a create request, after every choice is checked against the catalogue.

    Raises:
        RequestRejectedError: 422 for an unknown profile, page size or print size, or a kind the profile
            does not print.
    """
    catalogue = load_catalogue()
    try:
        profile = catalogue.profile(body.profile_id)
    except PrintCatalogueError:
        raise rejection(
            422, 'print_choice_unknown', print_words.unknown_choice('profile', body.profile_id)
        ) from None
    if body.kind not in profile.kinds:
        label = print_words.KIND_WORDS[body.kind][0]
        raise rejection(
            422, 'print_kind_not_in_profile', print_words.kind_not_in_profile(profile.title, label)
        )
    if body.page_size_id not in profile.page_size_ids:
        raise rejection(
            422,
            'print_choice_unknown',
            print_words.size_not_in_profile(profile.title, body.page_size_id),
        )
    if body.options.kind == 'prints':
        for size_id in body.options.size_ids:
            try:
                catalogue.print_size(size_id)
            except PrintCatalogueError:
                raise rejection(
                    422, 'print_choice_unknown', print_words.unknown_choice('print size', size_id)
                ) from None
    return profile


async def _eligible_count(
    session: AsyncSession, project: uuid.UUID, keys: list[int], kind: PrintKind, stop_at: int
) -> int:
    """How many of ``keys`` may be printed in a document of ``kind`` now (the rule of that kind); the
    count stops growing once it reaches ``stop_at``, so the probe reads no more chunks than it needs."""
    e = await eligibility(session, project)
    count = 0
    async with project_tx(session, project):
        for start in range(0, len(keys), picks.CHUNK):
            part = keys[start : start + picks.CHUNK]
            found = await reads.eligible_among(
                session, project, part, picks.rule_of(e, kind), e.params
            )
            count += len(found)
            if count >= stop_at:
                break
    return count


def _needs(kind: PrintKind, profile: Profile) -> int:
    """The fewest photos a document of ``kind`` under ``profile`` can be laid out from."""
    return min_book_photos(profile) if kind == 'book' else 1


def _too_few(found: int, profile: Profile) -> RequestRejectedError:
    """The refusal of a source that holds photos, but fewer than the book can be made of."""
    return rejection(
        422,
        'print_too_few_photos',
        print_words.too_few_photos(
            found, book_fixed_pages(profile, 0) + found, profile.min_pages, profile.page_step
        ),
    )


async def _source_entity(
    session: AsyncSession,
    project: uuid.UUID,
    source: PrintSource,
    kind: PrintKind,
    profile: Profile,
) -> int | None:
    """The memory or album a document is made from (``None`` for a range, a selection and Favourites),
    after the source is found to hold a photo this kind may print, and as many as the profile needs.

    Raises:
        RequestRejectedError: 404 for a memory or album the library does not hold, 422 when the source holds
            no photo that may be printed (``print_source_empty``), too few for the profile
            (``print_too_few_photos``) or more than the choice reads.
    """
    if source.memory_id is not None:
        wanted = parse_dashed(source.memory_id)
        if wanted is None:
            raise not_found(source.memory_id)
        e = await eligibility(session, project)
        async with project_tx(session, project):
            row = await memory_views.memory_row(session, project, wanted, e.excluded_persons)
            if row is None:
                raise not_found(source.memory_id)
            counted = await reads.eligible_counts(
                session, project, [row.entity_key], e.member_where, e.params
            )
        found = counted.get(row.entity_key, 0)
        if not found:
            raise rejection(422, 'print_source_empty', print_words.SOURCE_EMPTY)
        if found < _needs(kind, profile):
            raise _too_few(found, profile)
        return row.entity_key
    entity: int | None = None
    try:
        async with project_tx(session, project):
            if source.album_id is not None and not albums.is_favourites(project, source.album_id):
                entity = (await albums.album_row(session, project, source.album_id)).entity_key
            keys, _own_order = await picks.source_keys(session, project, source)
    except picks.PrintSourceTooLargeError as exc:
        raise rejection(422, 'print_source_too_large', exc.sentence) from exc
    needed = _needs(kind, profile)
    found = await _eligible_count(session, project, keys, kind, needed)
    if not found:
        raise rejection(422, 'print_source_empty', print_words.SOURCE_EMPTY)
    if found < needed:
        raise _too_few(found, profile)
    return entity


async def create(session: AsyncSession, project: uuid.UUID, body: PrintCreate) -> PrintStarted:
    """``POST {L}/prints``: store the document as ``laying_out`` and queue its layout job.

    Raises:
        RequestRejectedError: 404 for a memory or album the library does not hold; 422 ``print_choice_unknown``,
            ``print_kind_not_in_profile``, ``print_source_empty``, ``print_too_few_photos`` or
            ``print_source_too_large``.
    """
    profile = _chosen(body)
    entity = await _source_entity(session, project, body.source, body.kind, profile)
    print_id = uuid.uuid4()

    async def insert(rows: AsyncSession, job: JobRow) -> None:
        await repo.insert_document(
            rows,
            project,
            print_id,
            kind=body.kind,
            title=body.title or '',
            source_kind=_source_kind(body.source),
            source_entity_key=entity,
            source_body=body.source.model_dump_json(exclude_none=True),
            profile_id=body.profile_id,
            page_size_id=body.page_size_id,
            options=body.options.model_dump_json(),
            job_id=job.id,
        )

    started = await start_job(
        session,
        LAYOUT_KIND,
        project,
        params={'print_id': str(print_id), 'keep_edited': False},
        requested_by='api',
        with_rows=insert,
    )
    return PrintStarted(print_id=str(print_id), job_id=str(started.job.id))


def _source_kind(source: PrintSource) -> str:
    if source.memory_id is not None:
        return 'memory'
    if source.album_id is not None:
        return 'album'
    return 'range' if source.range is not None else 'selection'


def print_uuid(print_id: str) -> uuid.UUID:
    """The wire id as a UUID; text that is none is a document the library does not hold.

    Raises:
        RequestRejectedError: 404 ``not_found``.
    """
    parsed = parse_dashed(print_id)
    if parsed is None:
        raise not_found_print(print_id)
    return parsed


def not_found_print(print_id: str) -> Exception:
    """The 404 of a document that is unknown or another library's."""
    return rejection(404, 'not_found', f'no print document {print_id!r} in this library')


async def eligible_now(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], e: Eligibility
) -> set[int]:
    """The ``keys`` a person may have printed now: the rule of a photo a person chose
    (``Eligibility.where_added``, fact 12), by set. The session is inside ``project_tx``."""
    found: set[int] = set()
    for start in range(0, len(keys), picks.CHUNK):
        part = keys[start : start + picks.CHUNK]
        found |= await reads.eligible_among(session, project, part, e.where_added, e.params)
    return found


def _slot_keys(layout: Mapping[str, Any]) -> list[int]:
    return sorted({int(s['photo_key']) for p in layout.get('pages', []) for s in p['slots']})


async def standing_of(
    session: AsyncSession, project: uuid.UUID, row: repo.DocumentRow, e: Eligibility
) -> served.Standing:
    """What is known of the photos of ``row`` now: its member rows, the ones the rule still lets be
    printed and their wire ids and cache keys. The session is inside ``project_tx``."""
    held = (await repo.members_of(session, project, [row.print_key])).get(row.print_key, set())
    live = [k for k in _slot_keys(row.layout) if k in held]
    eligible = await eligible_now(session, project, live, e)
    pictures = await pin_pictures(session, sorted(eligible))
    redactions = await covers_by_key(session, project, pictures)
    return served.Standing(held, eligible, pictures, redactions, project_api_base())


async def get(session: AsyncSession, project: uuid.UUID, print_id: str) -> PrintDocument:
    """``GET {L}/prints/{print_id}``: the document, a slot whose photo may no longer be printed served stale.

    Raises:
        RequestRejectedError: 404 for a document the library does not hold.
    """
    wanted = print_uuid(print_id)
    e = await eligibility(session, project)
    async with project_tx(session, project):
        row = await repo.load_document(session, project, wanted)
        if row is None:
            raise not_found_print(print_id)
        standing = await standing_of(session, project, row, e)
        output = await outputs.newest_output(session, project, row.print_key)
        if output is None:
            return served.served_document(row, standing, None)
        gone = await output_state.output_is_stale(
            session, project, e, row.print_key, row.n_photos, output
        )
        progress = await output_state.output_progress(session, project, output)
    return served.served_document(
        row, standing, output, output_stale=gone, output_progress=progress
    )


def _after(cursor: str | None) -> int | None:
    if cursor is None:
        return None
    (key,) = decode_cursor(cursor, sort_id=LIST_SORT_ID) or [None]
    if not isinstance(key, int) or isinstance(key, bool):
        msg = 'cursor is not one this route served'
        raise CursorError(msg)
    return key


async def list_prints(
    session: AsyncSession, project: uuid.UUID, cursor: str | None, limit: int
) -> Prints:
    """``GET {L}/prints``: the documents newest first, ``limit`` a page, a cover only while its photo may be
    printed.

    Raises:
        CursorError: a cursor this list did not serve.
    """
    after = _after(cursor)
    e = await eligibility(session, project)
    async with project_tx(session, project):
        rows = await repo.list_page(session, project, after, limit + 1)
        page = rows[:limit]
        covers = sorted({r.cover_photo_key for r in page if r.cover_photo_key is not None})
        eligible = await eligible_now(session, project, covers, e)
        pictures = await pin_pictures(session, sorted(eligible))
        redactions = await covers_by_key(session, project, pictures)
        gone = await output_state.stale_cards(session, project, e, page)
    base = project_api_base()
    last = page[-1] if len(rows) > limit and page else None
    return Prints(
        prints=[
            served.served_card(
                r,
                pictures.get(r.cover_photo_key or 0),
                redactions.get(r.cover_photo_key or 0, PhotoRedaction()),
                base,
                output_stale=r.print_key in gone,
            )
            for r in page
        ],
        next_cursor=None if last is None else encode_cursor(LIST_SORT_ID, [last.print_key]),
    )


async def delete(session: AsyncSession, project: uuid.UUID, print_id: str) -> None:
    """``DELETE {L}/prints/{print_id}``: the files of its outputs go first, then the document, which takes
    its members and outputs with it; a file already gone is not an error, so a delete that stopped half way
    can be repeated.

    Raises:
        RequestRejectedError: 404 for a document the library does not hold.
    """
    wanted = print_uuid(print_id)
    async with project_tx(session, project):
        found = await repo.head(session, project, wanted)
        if found is None:
            raise not_found_print(print_id)
        files = await outputs.output_files_of(session, found.print_key)
    if files:
        store = build_rooted_store(storage_root_paths())
        for key in files:
            await asyncio.to_thread(store.delete_prefix, key)
    async with project_tx(session, project):
        await repo.delete_document(session, project, wanted)


async def source_pool(
    session: AsyncSession, project: uuid.UUID, row: repo.DocumentRow
) -> list[int]:
    """The photos of the document's source in the order a print reads them, before any rule: what a new page
    and the candidates of a slot draw from. A memory that is gone has none. The session is not inside a
    transaction (``get_memory`` opens its own)."""
    source = layout_job.source_of(row.source_body)
    if source.memory_id is not None:
        try:
            memory = await get_memory(session, project, source.memory_id)
        except RequestRejectedError:
            return []
        ids = [p.image_id for c in memory.chapters for p in c.photos]
        async with project_tx(session, project):
            keys = await photo_keys_by_image_id(session, project, ids)
        return [keys[i] for i in ids if i in keys]
    async with project_tx(session, project):
        found, _own_order = await picks.source_keys(session, project, source)
    return found
