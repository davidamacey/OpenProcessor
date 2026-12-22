"""A person's edits of a print document (``INTERFACE.md`` section 11, ``PUT {L}/prints/{print_id}``).

``apply_edit`` is pure: it takes the stored layout and an edit and answers the new stored layout, or refuses
with a code and a served sentence. It never opens a picture and reads nothing: the facts it needs (the subject
of each photo it touches, which photos may be printed, the words of a swapped-in photo, the photos left to
fill a new page) are read first by :func:`edit`, which also checks the revision, writes the result in one
statement against that revision and rewrites the member rows by set. Every framing goes through the layout's
own rule (``place_photo``, which calls ``frame_to_aspect``): this module frames nothing itself.

What an edit may do: swap the photo of a slot (any photo of the library that the shorter rule lets be printed,
a blurry photo included), set its crop (the shape of its place, to 0.5 percent, and no grown face cut by the
edge of the place, the margin, the trimmed part of the page or a text), lock or unlock it, hand it back to the
layout; change the words of a text within its ``max_chars``; and, in a book, change a page's template (the same
number of photos), add a page, remove one, move pages and rename the document (the page count stays inside the
profile's range).
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import (
    library_memory_reads as reads,
    library_place_reads,
    print_documents as repo,
    settings as settings_repo,
)
from src.db.repos.photos import photo_keys_by_image_id, photo_names
from src.db.session import project_tx
from src.domain import print_words
from src.domain.date_words import day_words
from src.domain.location_policy import serves_towns
from src.domain.print_geometry import (
    PageFrame,
    PageSize,
    Profile,
    book_page_side,
    load_catalogue,
    page_frame,
)
from src.domain.print_layout import (
    BookPhoto,
    PageBuilder,
    Placed,
    Template,
    TemplateSlot,
    faces_in_mm,
    load_templates,
    place_photo,
    resolution_of,
    shorten_text,
)
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_prints import PrintCandidate, PrintCandidates
from src.services.curation.image_facts import stored_file_name
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.jobs.service import start_job
from src.services.library import query
from src.services.library.memories.eligibility import Eligibility, eligibility
from src.services.library.memory_subjects import photo_subjects
from src.services.library.prints import documents, layout_job
from src.services.library.tiles import keyed_tiles_for
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import JobRow
    from src.domain.framing import PhotoSubject
    from src.domain.print_geometry import Box
    from src.schemas.curation.config_common import ErrorCode
    from src.schemas.curation.library_prints import (
        PageEdit,
        PrintDocument,
        PrintEdit,
        SlotEdit,
        TextEdit,
    )

CANDIDATES_SORT_ID: Final = 'print_candidates'
ASPECT_TOLERANCE: Final = 0.005
"""A crop's pixel aspect may differ from its place's by this share (INTERFACE section 5)."""
FACE_TOLERANCE_MM: Final = 0.02
"""A face this much outside its place is still inside it: boxes are rounded to 0.01 mm."""
_PAGE_ID: Final = re.compile(r'^page-(\d+)$')
_TEXT_INDEX: Final = re.compile(r'-t(\d+)$')


class EditRefusedError(Exception):
    """An edit the document cannot take: the HTTP ``status``, the ``code`` and the served ``sentence``."""

    def __init__(self, status: int, code: ErrorCode, sentence: str) -> None:
        super().__init__(sentence)
        self.status = status
        self.code = code
        self.sentence = sentence


@dataclass(frozen=True)
class Said:
    """The words of a photo a person swapped in: its file name and its day and town in words."""

    name: str | None
    day: str | None
    place: str | None

    @property
    def caption(self) -> str:
        return ', '.join(w for w in (self.place, self.day) if w)


@dataclass
class Facts:
    """What an edit reads of the library, gathered by :func:`edit` before the pure part runs."""

    kind: str
    profile: Profile
    page_size: PageSize
    subjects: Mapping[int, PhotoSubject]
    allowed: frozenset[int]
    swaps: Mapping[str, int]
    said: Mapping[int, Said] = field(default_factory=dict)
    spare: list[int] = field(default_factory=list)

    def subject(self, key: int) -> PhotoSubject:
        found = self.subjects.get(key)
        if found is None:
            raise EditRefusedError(422, 'print_photo_not_allowed', print_words.PHOTO_NOT_ALLOWED)
        return found

    def require_allowed(self, key: int) -> None:
        if key not in self.allowed:
            raise EditRefusedError(422, 'print_photo_not_allowed', print_words.PHOTO_NOT_ALLOWED)


# --- geometry helpers -----------------------------------------------------------------------------


def _frame(page: Mapping[str, Any]) -> PageFrame:
    return PageFrame(
        trim_w_mm=page['trim_mm'][0],
        trim_h_mm=page['trim_mm'][1],
        bleed_mm=page['bleed_mm'],
        safe_mm=page['safe_mm'],
        gutter_mm=page['gutter_mm'],
        side=page['side'],
    )


def _box(values: Sequence[float]) -> Box:
    return (values[0], values[1], values[2], values[3])


def _fractions_of(frame: PageFrame, box: Box) -> TemplateSlot:
    """The template slot that ``place_photo`` turns back into ``box``: the box as fractions of the live area."""
    x0, y0, x1, y1 = frame.safe_box
    w, h = x1 - x0, y1 - y0
    return TemplateSlot(
        ((box[0] - x0) / w, (box[1] - y0) / h, (box[2] - x0) / w, (box[3] - y0) / h)
    )


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _inside(inner: Box, outer: Box, tolerance: float = FACE_TOLERANCE_MM) -> bool:
    return (
        inner[0] >= outer[0] - tolerance
        and inner[1] >= outer[1] - tolerance
        and inner[2] <= outer[2] + tolerance
        and inner[3] <= outer[3] + tolerance
    )


def _placed(key: int, subject: PhotoSubject, frame: PageFrame, box: Box) -> Placed:
    return place_photo(BookPhoto(key, subject), frame, _fractions_of(frame, box))


# --- slot and text edits --------------------------------------------------------------------------


def _check_faces(page: Mapping[str, Any], slot: Mapping[str, Any], subject: PhotoSubject) -> None:
    """Refuse a placement that cuts a grown face: by the edge of its place, by the margin or the trimmed part
    of the page, or by a text (``print_cut_face``)."""
    frame = _frame(page)
    box = _box(slot['box_mm'])
    placed = Placed(box, tuple(slot['crop']), slot['fit'], 0.0)
    safe = frame.safe_box
    visible = (
        max(box[0], safe[0]),
        max(box[1], safe[1]),
        min(box[2], safe[2]),
        min(box[3], safe[3]),
    )
    texts = [_box(t['box_mm']) for t in page['texts'] if t['text']]
    for face in faces_in_mm(BookPhoto(slot['photo_key'], subject), placed):
        if not _inside(face, box):
            raise EditRefusedError(
                422, 'print_cut_face', print_words.cut_face(print_words.CUT_BY_EDGE)
            )
        if not _inside(face, visible):
            raise EditRefusedError(
                422, 'print_cut_face', print_words.cut_face(print_words.CUT_BY_MARGIN)
            )
        if any(_overlap(face, t) for t in texts):
            raise EditRefusedError(
                422, 'print_cut_face', print_words.cut_face(print_words.CUT_BY_TEXT)
            )


def _find(
    items: Sequence[dict[str, Any]], field_name: str, wanted: str, what: str
) -> dict[str, Any]:
    for item in items:
        if item[field_name] == wanted:
            return item
    raise EditRefusedError(404, 'not_found', print_words.no_such(what, wanted))


def _set_crop(
    page: dict[str, Any], slot: dict[str, Any], crop: Sequence[float], facts: Facts
) -> None:
    key = int(slot['photo_key'])
    facts.require_allowed(key)
    subject = facts.subject(key)
    box = _box(slot['box_mm'])
    want = (box[2] - box[0]) / (box[3] - box[1])
    got = ((crop[2] - crop[0]) * subject.width) / ((crop[3] - crop[1]) * subject.height)
    if abs(got / want - 1.0) > ASPECT_TOLERANCE:
        raise EditRefusedError(422, 'print_crop_aspect', print_words.crop_aspect(want, got))
    placed = Placed(box, (crop[0], crop[1], crop[2], crop[3]), 'fill', 0.0)
    new = layout_job.stored_slot(slot['slot_id'], key, placed, subject, locked=True)
    _check_faces(page, new, subject)
    slot.update(new)


def _swap(
    page: dict[str, Any], slot: dict[str, Any], image_id: str, facts: Facts
) -> list[dict[str, Any]]:
    """Put another photo in the slot and give the texts that came from the old one the new photo's words.
    A caption that would now cover a face is left out (and said so): the warnings to add."""
    key = facts.swaps.get(image_id)
    if key is None:
        raise EditRefusedError(422, 'print_photo_not_allowed', print_words.PHOTO_NOT_ALLOWED)
    facts.require_allowed(key)
    subject = facts.subject(key)
    frame = _frame(page)
    placed = _placed(key, subject, frame, _box(slot['box_mm']))
    slot.update(layout_job.stored_slot(slot['slot_id'], key, placed, subject, locked=True))
    said = facts.said.get(key, Said(None, None, None))
    warnings: list[dict[str, Any]] = []
    faces = faces_in_mm(BookPhoto(key, subject), placed)
    for text in page['texts']:
        if text.get('slot_id') != slot['slot_id']:
            continue
        words = {
            'file_name': said.name,
            'date': said.day,
            'place': said.place,
            'caption': said.caption,
        }
        new, _cut = shorten_text(words.get(text['role']) or '', text['max_chars'])
        text.update(text=new, edited=False)
        if new and any(_overlap(f, _box(text['box_mm'])) for f in faces):
            text['text'] = ''
            warnings.append(_dropped(page['page_id'], slot['slot_id']))
    return warnings


def _dropped(page_id: str, slot_id: str) -> dict[str, Any]:
    return {
        'code': 'print_caption_dropped',
        'sentence': print_words.CAPTION_DROPPED,
        'page_id': page_id,
        'slot_id': slot_id,
    }


def _reset(page: dict[str, Any], slot: dict[str, Any], facts: Facts) -> None:
    key = int(slot['photo_key'])
    facts.require_allowed(key)
    subject = facts.subject(key)
    placed = _placed(key, subject, _frame(page), _box(slot['box_mm']))
    slot.update(layout_job.stored_slot(slot['slot_id'], key, placed, subject, locked=False))


def _edit_slot(page: dict[str, Any], edit: SlotEdit, facts: Facts) -> list[dict[str, Any]]:
    slot = _find(page['slots'], 'slot_id', edit.slot_id, 'photo place')
    warnings: list[dict[str, Any]] = []
    if edit.reset:
        _reset(page, slot, facts)
        return warnings
    if edit.image_id is not None:
        warnings = _swap(page, slot, edit.image_id, facts)
    if edit.crop is not None:
        _set_crop(page, slot, edit.crop, facts)
    if edit.locked is not None:
        slot['locked'] = edit.locked
    return warnings


def _edit_text(page: dict[str, Any], edit: TextEdit) -> None:
    text = _find(page['texts'], 'text_id', edit.text_id, 'text')
    if not text['editable']:
        raise EditRefusedError(422, 'validation_failed', print_words.NOT_EDITABLE)
    if len(edit.text) > text['max_chars']:
        raise EditRefusedError(
            422, 'print_text_too_long', print_words.text_too_long(text['max_chars'])
        )
    text.update(text=edit.text, edited=True)


# --- pages ----------------------------------------------------------------------------------------


def _templates() -> dict[str, Template]:
    return {t.template_id: t for t in load_templates()}


def _template_of(template_id: str, kind: str) -> Template:
    found = _templates().get(template_id)
    if found is None or found.kind != kind:
        raise EditRefusedError(404, 'not_found', print_words.no_such('page layout', template_id))
    return found


def _rebuild(
    page: dict[str, Any], template: Template, frame: PageFrame, facts: Facts
) -> dict[str, Any]:
    """The page again from ``template`` over the same photos: every slot framed by the layout's rule (a locked
    slot keeps its crop when the new place has the same shape), the texts of the old page carried by their
    role, a caption moved or left out where it would cover a face."""
    builder = PageBuilder(page['page_id'], template, frame)
    for i, slot in enumerate(page['slots']):
        key = int(slot['photo_key'])
        builder.add_photo(i, BookPhoto(key, facts.subject(key)), locked=slot['locked'])
    old = list(page['texts'])
    carried: dict[int, dict[str, Any]] = {}
    for i, spec in enumerate(template.texts):
        match = next((t for t in old if t['role'] == spec.role), None)
        if match is None:
            continue
        old.remove(match)
        carried[i] = match
        builder.add_text(i, match['text'])
    new = layout_job.stored_page(builder.page())
    new['side'] = frame.side
    for text in new['texts']:
        index = _TEXT_INDEX.search(text['text_id'])
        before = carried.get(int(index[1])) if index else None
        if before is not None:
            text['edited'] = before['edited']
    for fresh, was in zip(new['slots'], page['slots'], strict=False):
        _keep_crop(fresh, was, facts)
    return new


def _keep_crop(fresh: dict[str, Any], was: dict[str, Any], facts: Facts) -> None:
    """A locked slot keeps the crop the person set when its new place has the same shape."""
    if not was['locked'] or was['fit'] != 'fill' or fresh['fit'] != 'fill':
        return
    subject = facts.subject(int(fresh['photo_key']))
    crop = was['crop']
    box = _box(fresh['box_mm'])
    got = ((crop[2] - crop[0]) * subject.width) / ((crop[3] - crop[1]) * subject.height)
    want = (box[2] - box[0]) / (box[3] - box[1])
    if abs(got / want - 1.0) <= ASPECT_TOLERANCE:
        placed = Placed(box, (crop[0], crop[1], crop[2], crop[3]), 'fill', 0.0)
        fresh.update(
            layout_job.stored_slot(
                fresh['slot_id'], int(fresh['photo_key']), placed, subject, locked=True
            )
        )


def _change_template(page: dict[str, Any], template_id: str, facts: Facts) -> dict[str, Any]:
    template = _template_of(template_id, facts.kind)
    if template.n_photos != len(page['slots']):
        raise EditRefusedError(
            422,
            'validation_failed',
            print_words.template_photos(template.n_photos, len(page['slots'])),
        )
    return _rebuild(page, template, _frame(page), facts)


def _require_book(facts: Facts) -> None:
    if facts.kind != 'book':
        raise EditRefusedError(422, 'validation_failed', print_words.PAGES_KEPT)


def _next_page_id(pages: Sequence[Mapping[str, Any]]) -> str:
    numbers = [int(m[1]) for p in pages if (m := _PAGE_ID.match(p['page_id']))]
    return f'page-{max(numbers, default=0) + 1:04d}'


def _add_page(layout: dict[str, Any], edit: PageEdit, facts: Facts) -> None:
    _require_book(facts)
    assert edit.template_id is not None  # a new page names its template (PageEdit validates it)
    template = _template_of(edit.template_id, facts.kind)
    if len(facts.spare) < template.n_photos:
        raise EditRefusedError(422, 'print_source_empty', print_words.NO_PHOTOS_LEFT)
    pages: list[dict[str, Any]] = layout['pages']
    if edit.after_page_id is None:
        at = 0
    else:
        at = 1 + pages.index(_find(pages, 'page_id', edit.after_page_id, 'page'))
    builder = PageBuilder(
        _next_page_id(pages), template, page_frame(facts.profile, facts.page_size, 'single')
    )
    for i in range(template.n_photos):
        key = facts.spare.pop(0)
        builder.add_photo(i, BookPhoto(key, facts.subject(key)))
    pages.insert(at, layout_job.stored_page(builder.page()))


def _remove_page(layout: dict[str, Any], page_id: str, facts: Facts) -> None:
    _require_book(facts)
    pages: list[dict[str, Any]] = layout['pages']
    page = _find(pages, 'page_id', page_id, 'page')
    if page['role'] in ('cover', 'back'):
        raise EditRefusedError(422, 'print_page_range', print_words.COVER_KEPT)
    pages.remove(page)


def _reorder(layout: dict[str, Any], order: Sequence[str], facts: Facts) -> None:
    _require_book(facts)
    pages: dict[str, dict[str, Any]] = {p['page_id']: p for p in layout['pages']}
    if sorted(order) != sorted(pages):
        raise EditRefusedError(422, 'validation_failed', print_words.PAGE_ORDER)
    layout['pages'] = [pages[i] for i in order]


def _renumber_sides(layout: dict[str, Any], facts: Facts) -> None:
    """After pages were added, removed or moved, each page lies on the side its place in the book gives it;
    where that moves the binding margin to the other side (a profile with a gutter) the page is laid again."""
    pages: list[dict[str, Any]] = layout['pages']
    for i, page in enumerate(pages):
        side = book_page_side(facts.profile, i + 1, len(pages))
        if side == page['side']:
            continue
        if facts.profile.gutter_mm > 0:
            frame = page_frame(facts.profile, facts.page_size, side)
            pages[i] = _rebuild(page, _templates()[page['template_id']], frame, facts)
        else:
            page['side'] = side


def _check_range(layout: dict[str, Any], facts: Facts) -> None:
    n = len(layout['pages'])
    p = facts.profile
    if facts.kind == 'book' and not p.page_count_ok(n):
        raise EditRefusedError(
            422,
            'print_page_range',
            print_words.page_range(n, p.min_pages, p.max_pages, p.page_step),
        )


def _edit_page(layout: dict[str, Any], edit: PageEdit, facts: Facts) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = layout['pages']
    page = _find(pages, 'page_id', str(edit.page_id), 'page')
    if edit.template_id is not None and edit.template_id != page['template_id']:
        _require_book(facts)
        rebuilt = _change_template(page, edit.template_id, facts)
        pages[pages.index(page)] = rebuilt
        page = rebuilt
    warnings: list[dict[str, Any]] = []
    for slot_edit in edit.slots:
        warnings.extend(_edit_slot(page, slot_edit, facts))
    for text_edit in edit.texts:
        _edit_text(page, text_edit)
    return warnings


def apply_edit(layout: Mapping[str, Any], body: PrintEdit, facts: Facts) -> dict[str, Any]:
    """The stored layout after ``body``, or an :class:`EditRefusedError`. ``layout`` is not changed."""
    out = copy.deepcopy(dict(layout))
    added: list[dict[str, Any]] = []
    for edit in body.pages:
        if edit.page_id is None:
            _add_page(out, edit, facts)
        elif edit.remove:
            _remove_page(out, edit.page_id, facts)
        else:
            added.extend(_edit_page(out, edit, facts))
    if body.page_order is not None:
        _reorder(out, body.page_order, facts)
    if _moves_pages(body):
        _renumber_sides(out, facts)
    _check_range(out, facts)
    out['warnings'] = [*out['warnings'], *added]
    out['cover_photo_key'] = next((s['photo_key'] for p in out['pages'] for s in p['slots']), None)
    return out


def photo_keys_of(layout: Mapping[str, Any]) -> list[int]:
    """The photos a stored layout holds, in first-use order."""
    return list(dict.fromkeys(int(s['photo_key']) for p in layout['pages'] for s in p['slots']))


# --- reading the facts, then writing -------------------------------------------------------------


def _moves_pages(body: PrintEdit) -> bool:
    return body.page_order is not None or any(e.page_id is None or e.remove for e in body.pages)


def _touched_keys(
    layout: Mapping[str, Any], body: PrintEdit, swapped: Mapping[str, int], *, gutter: bool
) -> set[int]:
    """The photos an edit reads the subject of: every photo of a page it names (a template change, a swap or a
    crop reads them), every photo it swaps in, and, when pages move in a book with a binding margin, every
    photo (a page that lands on the other side is laid again)."""
    named = {e.page_id for e in body.pages if e.page_id is not None}
    everything = gutter and _moves_pages(body)
    keys = {
        int(s['photo_key'])
        for p in layout['pages']
        if everything or p['page_id'] in named
        for s in p['slots']
    }
    return keys | set(swapped.values())


def _wants_pages(body: PrintEdit) -> int:
    return sum(1 for e in body.pages if e.page_id is None)


async def _read_said(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, Said]:
    """File name, day and, where the location policy serves one, town of each photo, by set."""
    if not keys:
        return {}
    names = await photo_names(session, project, keys)
    facts = {f.photo_key: f.taken_local for f in await reads.photo_facts(session, project, keys)}
    policy = await settings_repo.location_policy_in(session, project)
    towns = (
        await library_place_reads.photo_towns(session, project, keys)
        if serves_towns(policy)
        else {}
    )
    return {
        k: Said(
            stored_file_name(*names[k]) if k in names else None,
            day_words(facts[k]) if k in facts else None,
            towns.get(k),
        )
        for k in keys
    }


async def _gather(
    session: AsyncSession,
    project: uuid.UUID,
    row: repo.DocumentRow,
    body: PrintEdit,
    e: Eligibility,
    spare_pool: Sequence[int],
) -> Facts:
    catalogue = load_catalogue()
    image_ids = [s.image_id for p in body.pages for s in p.slots if s.image_id is not None]
    async with project_tx(session, project):
        swapped = await photo_keys_by_image_id(session, project, image_ids)
        held = {int(s['photo_key']) for p in row.layout['pages'] for s in p['slots']}
        spare: list[int] = []
        if _wants_pages(body):
            wanted = sorted(set(spare_pool) - held)
            allowed_spare = await documents.eligible_now(session, project, wanted, e)
            spare = [k for k in spare_pool if k in allowed_spare and k not in held]
        gutter = catalogue.profile(row.profile_id).gutter_mm > 0
        keys = _touched_keys(row.layout, body, swapped, gutter=gutter) | set(spare)
        allowed = await documents.eligible_now(session, project, sorted(keys), e)
        subjects = await photo_subjects(session, project, sorted(keys))
        said = await _read_said(session, project, sorted(set(swapped.values()) & allowed))
    return Facts(
        kind=row.kind,
        profile=catalogue.profile(row.profile_id),
        page_size=catalogue.page_size(row.page_size_id),
        subjects=subjects,
        allowed=frozenset(allowed),
        swaps=swapped,
        said=said,
        spare=spare,
    )


def _refusal(exc: EditRefusedError) -> Exception:
    return rejection(exc.status, exc.code, exc.sentence)


async def _not_a_draft(
    session: AsyncSession, project: uuid.UUID, wanted: uuid.UUID, print_id: str
) -> Exception:
    """Why an edit against a revision wrote nothing: no such document, a layout still running or failed, or a
    revision that is behind."""
    async with project_tx(session, project):
        head = await repo.head(session, project, wanted)
    if head is None:
        return documents.not_found_print(print_id)
    if head.state == 'laying_out':
        return rejection(409, 'print_laying_out', print_words.LAYING_OUT)
    if head.state == 'failed':
        return rejection(409, 'invalid_transition', print_words.NOT_A_DRAFT)
    return rejection(
        409,
        'print_revision_conflict',
        print_words.REVISION_CONFLICT,
        current_revision=head.revision,
    )


async def edit(
    session: AsyncSession, project: uuid.UUID, print_id: str, body: PrintEdit
) -> PrintDocument:
    """``PUT {L}/prints/{print_id}``: apply the edit against ``expected_revision``; the document as it now stands.

    Raises:
        RequestRejectedError: 404 for a document the library does not hold; 409 ``print_revision_conflict``
            (the revision is behind: nothing was changed) or ``print_laying_out``; 422 ``print_cut_face``,
            ``print_crop_aspect``, ``print_text_too_long``, ``print_page_range``, ``print_photo_not_allowed``.
    """
    wanted = documents.print_uuid(print_id)
    e = await eligibility(session, project)
    async with project_tx(session, project):
        row = await repo.load_document(session, project, wanted)
    if row is None:
        raise documents.not_found_print(print_id)
    if row.state != 'draft' or row.revision != body.expected_revision:
        raise await _not_a_draft(session, project, wanted, print_id)
    pool = await documents.source_pool(session, project, row) if _wants_pages(body) else []
    facts = await _gather(session, project, row, body, e, pool)
    try:
        layout = apply_edit(row.layout, body, facts)
    except EditRefusedError as exc:
        raise _refusal(exc) from exc
    keys = photo_keys_of(layout)
    async with project_tx(session, project):
        written = await repo.edit_document(
            session,
            project,
            wanted,
            expected_revision=body.expected_revision,
            layout=json.dumps(layout, separators=(',', ':')),
            n_photos=len(keys),
            title=body.title,
        )
        if written is not None:
            await repo.replace_members(session, project, written[0], keys)
    if written is None:
        raise await _not_a_draft(session, project, wanted, print_id)
    return await documents.get(session, project, print_id)


# --- relayout and the candidates of a slot -------------------------------------------------------


async def relayout(
    session: AsyncSession, project: uuid.UUID, print_id: str, *, keep_edited: bool
) -> JobRefWire:
    """``POST {L}/prints/{print_id}/relayout``: the document is ``laying_out`` again and the layout job lays it
    out from its source; with ``keep_edited`` the locked slots and edited texts stay (see :mod:`kept`). A
    failed document is retried the same way.

    Raises:
        RequestRejectedError: 404 for a document the library does not hold; 409 ``print_laying_out`` while a
            layout runs.
    """
    wanted = documents.print_uuid(print_id)
    async with project_tx(session, project):
        head = await repo.head(session, project, wanted)
    if head is None:
        raise documents.not_found_print(print_id)
    if head.state == 'laying_out':
        raise rejection(409, 'print_laying_out', print_words.LAYING_OUT)

    async def mark(rows: AsyncSession, job: JobRow) -> None:
        if not await repo.start_relayout(rows, head.print_key, job.id):
            raise rejection(409, 'print_laying_out', print_words.LAYING_OUT)

    started = await start_job(
        session,
        documents.LAYOUT_KIND,
        project,
        params={'print_id': str(wanted), 'keep_edited': keep_edited},
        requested_by='api',
        with_rows=mark,
    )
    return JobRefWire(
        kind=documents.LAYOUT_KIND,
        kind_label=print_words.LAYOUT_JOB,
        id=str(started.job.id),
        label=print_words.LAYOUT_JOB,
    )


def _candidate_after(cursor: str | None) -> tuple[dt.datetime, int] | None:
    if cursor is None:
        return None
    taken, key = decode_cursor(cursor, sort_id=CANDIDATES_SORT_ID)
    try:
        return dt.datetime.fromisoformat(str(taken)), int(key)
    except (TypeError, ValueError) as exc:
        msg = 'cursor is not one this route served'
        raise CursorError(msg) from exc


def _slot_of(
    layout: Mapping[str, Any], page_id: str, slot_id: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        page = _find(layout['pages'], 'page_id', page_id, 'page')
        return page, _find(page['slots'], 'slot_id', slot_id, 'photo place')
    except EditRefusedError as exc:
        raise _refusal(exc) from exc


def _candidate(
    tile: Any, subject: PhotoSubject, key: int, page: Mapping[str, Any], slot: Mapping[str, Any]
) -> PrintCandidate:
    """A photo that could fill ``slot`` with the resolution it would print at there."""
    placed = _placed(key, subject, _frame(page), _box(slot['box_mm']))
    ppi, level, _asked = resolution_of(BookPhoto(key, subject), placed)
    return PrintCandidate(
        **tile.model_dump(), ppi=ppi, ppi_level=level, ppi_words=print_words.RESOLUTION_WORDS[level]
    )


async def candidates(
    session: AsyncSession,
    project: uuid.UUID,
    print_id: str,
    page_id: str,
    slot_id: str,
    cursor: str | None,
    limit: int,
) -> PrintCandidates:
    """``GET {L}/prints/{print_id}/candidates``: the photos of the document's source that the shorter rule lets
    be printed and that are not on this page, newest first, a page at a time by the keyset (``taken_local``,
    ``photo_key``) the memories' candidates use; each with its resolution in that slot. A ranking by quality is
    not a keyset order and is not offered.

    Raises:
        RequestRejectedError: 404 for a document, a page or a place that is not there.
        CursorError: a cursor this list did not serve.
    """
    after = _candidate_after(cursor)
    wanted = documents.print_uuid(print_id)
    e = await eligibility(session, project)
    async with project_tx(session, project):
        row = await repo.load_document(session, project, wanted)
    if row is None:
        raise documents.not_found_print(print_id)
    page, slot = _slot_of(row.layout, page_id, slot_id)
    pool = await documents.source_pool(session, project, row)
    on_page = [int(s['photo_key']) for s in page['slots']]
    async with project_tx(session, project):
        found = await repo.candidate_page(
            session, project, pool, on_page, e.where_added, e.params, after=after, limit=limit + 1
        )
        shown = found[:limit]
        keys = [c.photo_key for c in shown]
        scope = await query.library_scope(session, project)
        tiles = await keyed_tiles_for(session, scope, keys)
        subjects = await photo_subjects(session, project, keys)
    last = shown[-1] if len(found) > limit and shown else None
    return PrintCandidates(
        candidates=[
            _candidate(tile, subjects[key], key, page, slot)
            for key, tile in tiles
            if key in subjects
        ],
        next_cursor=(
            None
            if last is None
            else encode_cursor(
                CANDIDATES_SORT_ID,
                [last.taken_local.isoformat(timespec='microseconds'), last.photo_key],
            )
        ),
    )
