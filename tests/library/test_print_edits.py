"""A person's edits of a print document (lane L-PD): the pure rules of ``edits.apply_edit`` over a real stored
layout (the layout's own arithmetic, no fake geometry), then the flow of ``edits.edit`` (revision, rule, writes)
over small fakes. The statement of the revision check is read as text; its plan is in
``tests/db/test_prints_plans.py``."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import datetime as dt
import json
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import print_documents as repo_module
from src.domain.framing import PhotoSubject
from src.domain.print_geometry import load_catalogue
from src.domain.print_layout import BookOptions, BookPhoto, layout_book
from src.schemas.curation.library_prints import PrintEdit
from src.services.curation.list_cursor import CursorError, encode_cursor
from src.services.library.memories.eligibility import Eligibility
from src.services.library.prints import edits, kept, layout_job, picks as picks_module


if TYPE_CHECKING:
    from collections.abc import Sequence

PROJECT = uuid.UUID(int=12)
PRINT_ID = '01934f2e-7b1c-7a3d-8e52-4c0d9a6b1f10'
FACE = (0.4, 0.2, 0.5, 0.35)
WIDE = PhotoSubject(6000, 4000, faces=(FACE,))
TALL = PhotoSubject(4000, 6000, faces=(FACE,))
CATALOGUE = load_catalogue()


def subject(key: int) -> PhotoSubject:
    return WIDE if key % 2 else TALL


def book(profile: str = 'office', n: int = 6) -> dict[str, Any]:
    photos = [BookPhoto(k, subject(k), None, f'Caption {k}') for k in range(1, n + 1)]
    laid = layout_book(
        photos,
        CATALOGUE.profile(profile),
        CATALOGUE.page_size('a4_portrait'),
        BookOptions(title='Summer', captions=True),
    )
    return layout_job.stored_layout(laid.pages, [])[0]


def facts(layout: dict[str, Any], *, profile: str = 'office', **over: Any) -> edits.Facts:
    keys = {int(s['photo_key']) for p in layout['pages'] for s in p['slots']}
    keys |= set(range(1, 20))
    values: dict[str, Any] = {
        'kind': 'book',
        'profile': CATALOGUE.profile(profile),
        'page_size': CATALOGUE.page_size('a4_portrait'),
        'subjects': {k: subject(k) for k in keys},
        'allowed': frozenset(keys),
        'swaps': {f'img{k}': k for k in keys},
        'said': {k: edits.Said(f'IMG_{k:04d}.JPG', 'June 14, 2019', 'Alfama') for k in keys},
        'spare': [10, 11, 12, 13],
    }
    return edits.Facts(**{**values, **over})


def put(*pages: dict[str, Any], **top: Any) -> PrintEdit:
    return PrintEdit.model_validate({'expected_revision': 3, 'pages': list(pages), **top})


def on(page_id: str, **parts: Any) -> dict[str, Any]:
    return {'page_id': page_id, **parts}


def slot_of(layout: dict[str, Any], page_id: str, index: int = 0) -> dict[str, Any]:
    page = next(p for p in layout['pages'] if p['page_id'] == page_id)
    return page['slots'][index]


def refusal(layout: dict[str, Any], body: PrintEdit, **over: Any) -> edits.EditRefusedError:
    with pytest.raises(edits.EditRefusedError) as caught:
        edits.apply_edit(layout, body, facts(layout, **over))
    return caught.value


def crop_for(slot: dict[str, Any], key: int, *, share: float = 0.9) -> list[float]:
    """A crop of the shape of ``slot`` that is ``share`` of the largest one, centred on the face."""
    s = subject(key)
    box = slot['box_mm']
    want = (box[2] - box[0]) / (box[3] - box[1])
    photo = s.width / s.height
    w, h = (1.0, photo / want) if photo > want else (want / photo, 1.0)
    if w > 1.0 or h > 1.0:
        w, h = (want / photo, 1.0) if want < photo else (1.0, photo / want)
    w, h = w * share, h * share
    cx, cy = 0.45, 0.28
    x0 = min(max(cx - w / 2, 0.0), 1.0 - w)
    y0 = min(max(cy - h / 2, 0.0), 1.0 - h)
    return [x0, y0, x0 + w, y0 + h]


# --- the slots ------------------------------------------------------------------------------------


def test_a_crop_of_the_shape_of_its_place_that_holds_the_face_is_set_and_locks_the_slot() -> None:
    layout = book()
    before = copy.deepcopy(layout)
    slot = slot_of(layout, 'page-0003', 0)
    crop = crop_for(slot, slot['photo_key'])
    body = put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'crop': crop}]))
    out = edits.apply_edit(layout, body, facts(layout))
    got = slot_of(out, 'page-0003', 0)
    assert got['crop'] == pytest.approx(crop)
    assert got['locked'] is True
    assert got['fit'] == 'fill'
    assert got['ppi_level'] in ('ok', 'soft', 'low')
    assert slot_of(out, 'page-0003', 1) == slot_of(
        layout, 'page-0003', 1
    )  # the other slot is as it was
    assert layout == before  # the stored layout was not changed in place


def test_a_crop_of_another_shape_is_refused_with_its_sentence() -> None:
    layout = book()
    slot = slot_of(layout, 'page-0003', 0)
    error = refusal(
        layout,
        put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'crop': [0.0, 0.0, 0.5, 1.0]}])),
    )
    assert (error.status, error.code) == (422, 'print_crop_aspect')
    assert 'not the shape of its place' in error.sentence


def test_a_crop_within_half_a_percent_of_the_shape_is_taken_and_one_beyond_it_is_not() -> None:
    layout = book()
    slot = slot_of(layout, 'page-0003', 0)
    key = slot['photo_key']
    crop = crop_for(slot, key)
    stretched = [crop[0], crop[1], crop[2] - 0.0002, crop[3]]
    ok = put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'crop': stretched}]))
    edits.apply_edit(layout, ok, facts(layout))
    wide = [crop[0], crop[1], min(crop[2] + 0.04, 1.0), crop[3]]
    bad = put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'crop': wide}]))
    assert refusal(layout, bad).code == 'print_crop_aspect'


def test_a_crop_that_cuts_the_face_is_refused_with_its_sentence_and_changes_nothing() -> None:
    layout = book()
    slot = slot_of(layout, 'page-0003', 0)
    key = slot['photo_key']
    crop = crop_for(slot, key, share=0.3)
    h = crop[3] - crop[1]
    w = crop[2] - crop[0]
    far = [0.0, 0.7, w, 0.7 + h]  # the bottom left corner: the face (0.4 to 0.5) is outside it
    error = refusal(layout, put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'crop': far}])))
    assert (error.status, error.code) == (422, 'print_cut_face')
    assert error.sentence.startswith('That would cut a face at ')


def test_a_crop_whose_face_lies_under_a_text_is_refused_for_the_text() -> None:
    layout = book()
    page = next(p for p in layout['pages'] if p['page_id'] == 'page-0003')
    slot = page['slots'][0]
    page['texts'].append(
        {
            'text_id': 'page-0003-t9', 'role': 'caption', 'text': 'Over the face',
            'box_mm': list(slot['box_mm']), 'size_pt': 10.0, 'min_size_pt': 8.0, 'font': 'sans',
            'align': 'left', 'colour': '#222222', 'editable': True, 'max_chars': 80,
            'slot_id': None, 'edited': False,
        }
    )  # fmt: skip
    crop = crop_for(slot, slot['photo_key'])
    error = refusal(
        layout, put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'crop': crop}]))
    )
    assert error.code == 'print_cut_face'
    assert error.sentence == (
        'That would cut a face at a text. Choose a different crop or leave the photo as it is.'
    )


def test_a_crop_of_a_photo_that_may_no_longer_be_printed_is_refused() -> None:
    layout = book()
    slot = slot_of(layout, 'page-0003', 0)
    crop = crop_for(slot, slot['photo_key'])
    body = put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'crop': crop}]))
    error = refusal(layout, body, allowed=frozenset())
    assert (error.status, error.code) == (422, 'print_photo_not_allowed')


def test_a_swapped_in_photo_takes_the_slot_locked_and_is_framed_by_the_layouts_rule() -> None:
    layout = book()
    slot = slot_of(layout, 'page-0003', 1)
    body = put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'image_id': 'img12'}]))
    out = edits.apply_edit(layout, body, facts(layout))
    got = slot_of(out, 'page-0003', 1)
    assert (got['photo_key'], got['locked']) == (12, True)
    assert got['slot_id'] == slot['slot_id']
    assert got['box_mm'] == slot['box_mm']
    assert got['crop'] != slot['crop'] or subject(12) == subject(slot['photo_key'])
    assert 12 in edits.photo_keys_of(out)
    assert slot['photo_key'] not in edits.photo_keys_of(out)


def test_a_photo_the_machine_rule_would_drop_is_swapped_in_when_the_shorter_rule_allows_it() -> (
    None
):
    # `allowed` is what ``Eligibility.where_added`` lets through: the blurry photo 13 is in it
    layout = book()
    slot = slot_of(layout, 'page-0002', 0)
    body = put(on('page-0002', slots=[{'slot_id': slot['slot_id'], 'image_id': 'img13'}]))
    out = edits.apply_edit(layout, body, facts(layout, allowed=frozenset({13, *range(1, 7)})))
    assert slot_of(out, 'page-0002', 0)['photo_key'] == 13


@pytest.mark.parametrize('image_id', ['img99', 'nobody'])
def test_a_photo_the_person_may_not_print_or_that_is_not_in_the_library_is_refused(
    image_id: str,
) -> None:
    layout = book()
    slot = slot_of(layout, 'page-0003', 1)
    body = put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'image_id': image_id}]))
    error = refusal(layout, body, swaps={'img99': 99}, allowed=frozenset(range(1, 20)))
    assert (error.status, error.code) == (422, 'print_photo_not_allowed')
    assert 'hidden, in the trash or left out' in error.sentence


def test_a_swap_gives_the_texts_of_the_old_photo_the_words_of_the_new_one() -> None:
    sheet_layout = _sheet_layout()
    page = sheet_layout['pages'][0]
    slot = page['slots'][1]
    owned = {t['role']: t for t in page['texts'] if t['slot_id'] == slot['slot_id']}
    assert set(owned) == {'file_name', 'date'}
    body = put(on(page['page_id'], slots=[{'slot_id': slot['slot_id'], 'image_id': 'img15'}]))
    out = edits.apply_edit(sheet_layout, body, facts(sheet_layout, kind='contact_sheet'))
    texts = {t['text_id']: t for t in out['pages'][0]['texts']}
    assert texts[owned['file_name']['text_id']]['text'] == 'IMG_0015.JPG'
    assert texts[owned['date']['text_id']]['text'] == 'June 14, 2019'
    other = next(t for t in page['texts'] if t['slot_id'] not in (None, slot['slot_id']))
    assert texts[other['text_id']]['text'] == other['text']  # the other cells keep theirs


def _sheet_layout() -> dict[str, Any]:
    from src.domain.print_sheets import layout_contact_sheet

    photos = [BookPhoto(k, subject(k)) for k in range(1, 6)]
    names = [f'IMG_{k:04d}.JPG' for k in range(1, 6)]
    sheet = layout_contact_sheet(
        photos,
        CATALOGUE.profile('office'),
        CATALOGUE.page_size('a4_portrait'),
        4,
        names,
        [dt.date(2019, 6, 14)] * 5,
        title='Sheet',
    )
    return layout_job.stored_layout(sheet.pages, [])[0]


def test_a_slot_can_be_locked_unlocked_and_handed_back_to_the_layout() -> None:
    layout = book()
    slot = slot_of(layout, 'page-0003', 0)
    crop = crop_for(slot, slot['photo_key'])
    edited = edits.apply_edit(
        layout,
        put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'crop': crop, 'locked': False}])),
        facts(layout),
    )
    assert slot_of(edited, 'page-0003', 0)['locked'] is False  # an explicit flag wins
    handed = edits.apply_edit(
        edited,
        put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'reset': True}])),
        facts(layout),
    )
    again = slot_of(handed, 'page-0003', 0)
    assert again['crop'] == slot['crop']
    assert again['locked'] is False
    locked = edits.apply_edit(
        layout,
        put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'locked': True}])),
        facts(layout),
    )
    assert slot_of(locked, 'page-0003', 0)['locked'] is True


@pytest.mark.parametrize(
    ('page', 'part', 'what'),
    [
        ('page-0099', {}, 'page'),
        ('page-0003', {'slots': [{'slot_id': 'nope', 'locked': True}]}, 'photo place'),
        ('page-0001', {'texts': [{'text_id': 'nope', 'text': 'x'}]}, 'text'),
    ],
)
def test_an_edit_that_names_a_page_a_place_or_a_text_that_is_not_there_is_404(
    page: str, part: dict[str, Any], what: str
) -> None:
    layout = book()
    error = refusal(layout, put(on(page, **part, **({'remove': False} if not part else {}))))
    assert error.status == 404
    assert what in error.sentence


# --- the texts ------------------------------------------------------------------------------------


def test_a_text_within_its_length_is_set_and_marked_edited_and_one_beyond_it_is_refused() -> None:
    layout = book()
    title = next(t for t in layout['pages'][0]['texts'] if t['role'] == 'title')
    out = edits.apply_edit(
        layout,
        put(on('page-0001', texts=[{'text_id': title['text_id'], 'text': 'Lisbon'}])),
        facts(layout),
    )
    got = next(t for t in out['pages'][0]['texts'] if t['text_id'] == title['text_id'])
    assert (got['text'], got['edited']) == ('Lisbon', True)
    too_long = 'x' * (title['max_chars'] + 1)
    error = refusal(
        layout, put(on('page-0001', texts=[{'text_id': title['text_id'], 'text': too_long}]))
    )
    assert (error.status, error.code) == (422, 'print_text_too_long')
    assert str(title['max_chars']) in error.sentence


def test_a_text_the_layout_made_that_is_not_editable_is_refused() -> None:
    layout = book()
    title = next(t for t in layout['pages'][0]['texts'] if t['role'] == 'title')
    title['editable'] = False
    error = refusal(
        layout, put(on('page-0001', texts=[{'text_id': title['text_id'], 'text': 'x'}]))
    )
    assert (error.status, error.code) == (422, 'validation_failed')


# --- the pages ------------------------------------------------------------------------------------


def test_a_page_takes_another_template_with_the_same_number_of_photos_and_reframes_its_slots() -> (
    None
):
    layout = book()
    page = next(p for p in layout['pages'] if p['page_id'] == 'page-0003')
    assert page['template_id'] == 'book_2_stacked'
    out = edits.apply_edit(layout, put(on('page-0003', template_id='book_2_side')), facts(layout))
    new = next(p for p in out['pages'] if p['page_id'] == 'page-0003')
    assert new['template_id'] == 'book_2_side'
    assert [s['photo_key'] for s in new['slots']] == [s['photo_key'] for s in page['slots']]
    assert [s['box_mm'] for s in new['slots']] != [s['box_mm'] for s in page['slots']]
    assert all(s['crop'] and s['ppi_level'] for s in new['slots'])


def test_a_locked_slot_keeps_its_crop_when_the_new_place_has_the_same_shape() -> None:
    layout = book()
    slot = slot_of(layout, 'page-0003', 0)
    crop = crop_for(slot, slot['photo_key'], share=0.8)
    locked = edits.apply_edit(
        layout,
        put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'crop': crop}])),
        facts(layout),
    )
    again = edits.apply_edit(
        locked, put(on('page-0003', template_id='book_2_stacked')), facts(layout)
    )  # the same template: nothing to do
    assert slot_of(again, 'page-0003', 0)['crop'] == pytest.approx(crop)
    moved = edits.apply_edit(locked, put(on('page-0003', template_id='book_2_side')), facts(layout))
    got = slot_of(moved, 'page-0003', 0)
    assert got['locked'] is True  # the photo stays the person's choice
    assert got['slot_id'] == slot['slot_id']


def test_a_template_for_another_number_of_photos_or_another_kind_is_refused() -> None:
    layout = book()
    error = refusal(layout, put(on('page-0003', template_id='book_1_full')))
    assert (error.status, error.code) == (422, 'validation_failed')
    assert 'holds 1 photos and this page holds 2' in error.sentence
    assert refusal(layout, put(on('page-0003', template_id='collage_page'))).status == 404


def test_a_page_added_after_another_takes_the_next_photos_of_the_source_and_a_new_id() -> None:
    layout = book()
    out = edits.apply_edit(
        layout, put({'page_id': None, 'template_id': 'book_2_side', 'after_page_id': 'page-0002'}),
        facts(layout),
    )  # fmt: skip
    ids = [p['page_id'] for p in out['pages']]
    assert ids == ['page-0001', 'page-0002', 'page-0004', 'page-0003']
    added = out['pages'][2]
    assert [s['photo_key'] for s in added['slots']] == [10, 11]
    assert set(edits.photo_keys_of(out)) == set(edits.photo_keys_of(layout)) | {10, 11}


def test_a_page_added_with_no_after_page_goes_first_and_two_new_pages_take_different_photos() -> (
    None
):
    layout = book()
    body = put(
        {'page_id': None, 'template_id': 'book_1_full'},
        {'page_id': None, 'template_id': 'book_1_full'},
    )
    out = edits.apply_edit(layout, body, facts(layout))
    firsts = [p['slots'][0]['photo_key'] for p in out['pages'][:2]]
    assert firsts == [11, 10]  # the second goes first: each took the next spare photo
    assert len({p['page_id'] for p in out['pages']}) == len(out['pages'])


def test_a_page_cannot_be_added_when_the_source_has_no_photo_left() -> None:
    layout = book()
    error = refusal(layout, put({'page_id': None, 'template_id': 'book_2_side'}), spare=[10])
    assert (error.status, error.code) == (422, 'print_source_empty')
    assert 'no more photos' in error.sentence


def test_a_page_is_removed_with_its_photos_and_the_covers_stay() -> None:
    layout = book()
    out = edits.apply_edit(layout, put(on('page-0003', remove=True)), facts(layout))
    assert [p['page_id'] for p in out['pages']] == ['page-0001', 'page-0002']
    dropped = {
        s['photo_key']
        for s in next(p for p in layout['pages'] if p['page_id'] == 'page-0003')['slots']
    }
    assert not dropped & set(edits.photo_keys_of(out))
    covered = copy.deepcopy(layout)
    covered['pages'][0]['role'] = 'cover'
    error = refusal(covered, put(on('page-0001', remove=True)))
    assert (error.status, error.code) == (422, 'print_page_range')
    assert 'cover' in error.sentence


def test_a_book_that_would_leave_the_profiles_page_range_is_refused_with_the_numbers() -> None:
    layout = book('shop_bleed', 6)
    assert len(layout['pages']) == 4
    error = refusal(layout, put(on('page-0003', remove=True)), profile='shop_bleed')
    assert (error.status, error.code) == (422, 'print_page_range')
    assert 'would have 3 pages' in error.sentence
    assert '4 to 1000 in steps of 2' in error.sentence


def test_moving_pages_gives_each_the_side_of_its_new_place_and_lays_a_moved_page_again() -> None:
    layout = book('shop_bleed', 6)
    sides = [p['side'] for p in layout['pages']]
    assert sides == ['right', 'left', 'right', 'left']
    order = ['page-0001', 'page-0003', 'page-0002', 'page-0004']
    out = edits.apply_edit(layout, put(page_order=order), facts(layout, profile='shop_bleed'))
    assert [p['page_id'] for p in out['pages']] == order
    assert [
        p['side'] for p in out['pages']
    ] == sides  # a place's side follows the place, not the page
    moved = next(p for p in out['pages'] if p['page_id'] == 'page-0003')
    was = next(p for p in layout['pages'] if p['page_id'] == 'page-0003')
    assert moved['side'] == 'left'
    assert (
        moved['slots'][0]['box_mm'] != was['slots'][0]['box_mm']
    )  # the gutter moved to the other side
    assert [s['photo_key'] for s in moved['slots']] == [s['photo_key'] for s in was['slots']]


def test_a_page_order_must_name_every_page_once() -> None:
    layout = book()
    error = refusal(layout, put(page_order=['page-0001', 'page-0002']))
    assert (error.status, error.code) == (422, 'validation_failed')
    assert 'every page' in error.sentence


@pytest.mark.parametrize('kind', ['calendar', 'prints', 'collage', 'contact_sheet'])
def test_only_a_book_adds_removes_or_moves_pages(kind: str) -> None:
    layout = _sheet_layout()
    for body in (
        put({'page_id': None, 'template_id': 'book_1_full'}),
        put(on('page-0001', remove=True)),
        put(page_order=['page-0001']),
    ):
        error = refusal(layout, body, kind=kind)
        assert (error.status, error.code) == (422, 'validation_failed')
        assert 'as they were made' in error.sentence


# --- the flow: revision, rule, writes -------------------------------------------------------------


@dataclass
class Shelf:
    row: Any = None
    head: Any = None
    allowed_rules: list[tuple[str, ...]] = field(default_factory=list)
    written: list[dict[str, Any]] = field(default_factory=list)
    members: list[tuple[int, list[int]]] = field(default_factory=list)
    write_answer: tuple[int, int] | None = (9, 4)
    pool: list[int] = field(default_factory=lambda: [10, 11])
    served: list[str] = field(default_factory=list)


@pytest.fixture
def shelf(monkeypatch: pytest.MonkeyPatch) -> Shelf:
    s = Shelf()
    layout = book()
    s.row = SimpleNamespace(
        print_key=9, state='draft', revision=3, kind='book', profile_id='office',
        page_size_id='a4_portrait', layout=layout, source_body={'memory_id': 'm'},
    )  # fmt: skip
    s.head = SimpleNamespace(print_key=9, kind='book', state='draft', revision=3, n_photos=6)

    async def rules(*_a: Any) -> Eligibility:
        return Eligibility(('MACHINE',), {}, '1.0', ('ADDED',))

    async def load(_s: Any, _p: Any, wanted: uuid.UUID) -> Any:
        return s.row if str(wanted) == PRINT_ID else None

    async def head(_s: Any, _p: Any, wanted: uuid.UUID) -> Any:
        return s.head if str(wanted) == PRINT_ID else None

    async def keys_by_image(_s: Any, _p: Any, ids: Sequence[str]) -> dict[str, int]:
        return {i: int(i.removeprefix('img')) for i in ids if i.startswith('img')}

    async def eligible_now(_s: Any, _p: Any, keys: Sequence[int], e: Eligibility) -> set[int]:
        s.allowed_rules.append(tuple(e.where_added))
        return set(keys)

    async def subjects(_s: Any, _p: Any, keys: Sequence[int]) -> dict[int, PhotoSubject]:
        return {k: subject(k) for k in keys}

    async def said(*_a: Any) -> dict[int, edits.Said]:
        return {}

    async def edit_document(_s: Any, _p: Any, _wanted: uuid.UUID, **kw: Any) -> Any:
        s.written.append(kw)
        return s.write_answer

    async def replace(_s: Any, _p: Any, key: int, keys: Sequence[int]) -> int:
        s.members.append((key, list(keys)))
        return len(keys)

    async def served(_s: Any, _p: Any, print_id: str) -> str:
        s.served.append(print_id)
        return 'the document'

    async def pool(*_a: Any) -> list[int]:
        return s.pool

    monkeypatch.setattr(edits, 'eligibility', rules)
    monkeypatch.setattr(edits, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(edits.repo, 'load_document', load)
    monkeypatch.setattr(edits.repo, 'head', head)
    monkeypatch.setattr(edits.repo, 'edit_document', edit_document)
    monkeypatch.setattr(edits.repo, 'replace_members', replace)
    monkeypatch.setattr(edits, 'photo_keys_by_image_id', keys_by_image)
    monkeypatch.setattr(edits.documents, 'eligible_now', eligible_now)
    monkeypatch.setattr(edits.documents, 'source_pool', pool)
    monkeypatch.setattr(edits.documents, 'get', served)
    monkeypatch.setattr(edits, 'photo_subjects', subjects)
    monkeypatch.setattr(edits, '_read_said', said)
    return s


def _edit(body: PrintEdit) -> Any:
    return asyncio.run(edits.edit(None, PROJECT, PRINT_ID, body))  # type: ignore[arg-type]


def _refused(body: PrintEdit) -> RequestRejectedError:
    with pytest.raises(RequestRejectedError) as caught:
        _edit(body)
    return caught.value


def test_an_edit_writes_the_layout_against_its_revision_and_rewrites_the_members_by_set(
    shelf: Shelf,
) -> None:
    slot = slot_of(shelf.row.layout, 'page-0003', 1)
    body = put(
        on('page-0003', slots=[{'slot_id': slot['slot_id'], 'image_id': 'img12'}]), title='Lisbon'
    )
    assert _edit(body) == 'the document'
    (written,) = shelf.written
    assert written['expected_revision'] == 3
    assert written['title'] == 'Lisbon'
    assert 12 in {
        int(s['photo_key']) for p in json.loads(written['layout'])['pages'] for s in p['slots']
    }
    ((key, members),) = shelf.members
    assert key == 9
    assert 12 in members
    assert slot['photo_key'] not in members
    assert written['n_photos'] == len(members)
    assert shelf.served == [PRINT_ID]
    assert all(
        rule == ('ADDED',) for rule in shelf.allowed_rules
    )  # a person's choice: the shorter rule


def test_an_edit_with_an_old_revision_is_409_and_changes_nothing(shelf: Shelf) -> None:
    shelf.row.revision = 4
    shelf.head.revision = 4
    error = _refused(put(on('page-0003', slots=[{'slot_id': 'x', 'locked': True}])))
    assert error.status_code == 409
    assert error.detail['error'] == 'print_revision_conflict'
    assert error.detail['current_revision'] == 4
    assert 'changed since you opened it' in error.detail['message']
    assert shelf.written == []
    assert shelf.members == []


def test_an_edit_that_loses_the_race_for_the_revision_is_409_and_its_members_are_not_written(
    shelf: Shelf,
) -> None:
    shelf.write_answer = None  # the statement found no draft at that revision
    shelf.head.revision = 4
    slot = slot_of(shelf.row.layout, 'page-0003', 0)
    error = _refused(put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'locked': True}])))
    assert (error.status_code, error.detail['error']) == (409, 'print_revision_conflict')
    assert shelf.members == []


def test_the_revision_is_checked_in_the_statement_that_writes_and_only_a_draft_is_written() -> None:
    sql = repo_module._EDIT_SQL.text
    assert 'revision = :expected' in sql
    assert "state = 'draft'" in sql
    assert 'revision = revision + 1' in sql
    assert 'RETURNING' in sql


@pytest.mark.parametrize(
    ('state', 'status', 'code'),
    [('laying_out', 409, 'print_laying_out'), ('failed', 409, 'invalid_transition')],
)
def test_a_document_that_has_no_pages_to_edit_is_409(
    shelf: Shelf, state: str, status: int, code: str
) -> None:
    shelf.row.state = state
    shelf.head.state = state
    error = _refused(put(on('page-0003', slots=[{'slot_id': 'x', 'locked': True}])))
    assert (error.status_code, error.detail['error']) == (status, code)
    assert shelf.written == []


def test_an_unknown_document_is_404_and_a_refused_edit_writes_nothing(shelf: Shelf) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        asyncio.run(edits.edit(None, PROJECT, str(uuid.UUID(int=5)), put()))  # type: ignore[arg-type]
    assert caught.value.status_code == 404
    slot = slot_of(shelf.row.layout, 'page-0003', 0)
    body = put(on('page-0003', slots=[{'slot_id': slot['slot_id'], 'crop': [0.0, 0.0, 0.5, 1.0]}]))
    error = _refused(body)
    assert (error.status_code, error.detail['error']) == (422, 'print_crop_aspect')
    assert shelf.written == []


def test_a_page_range_refusal_reaches_the_person_with_its_sentence(shelf: Shelf) -> None:
    shelf.row.layout = book('shop_bleed', 6)
    shelf.row.profile_id = 'shop_bleed'
    error = _refused(put(on('page-0003', remove=True)))
    assert (error.status_code, error.detail['error']) == (422, 'print_page_range')
    assert 'would have 3 pages' in error.detail['message']
    assert shelf.written == []


def test_the_photos_a_new_page_draws_from_are_the_sources_unused_eligible_photos(
    shelf: Shelf,
) -> None:
    shelf.pool = [1, 2, 10, 11, 12]  # 1 and 2 are in the book already
    _edit(put({'page_id': None, 'template_id': 'book_2_side', 'after_page_id': 'page-0001'}))
    layout = json.loads(shelf.written[0]['layout'])
    added = next(p for p in layout['pages'] if p['page_id'] == 'page-0004')
    assert [s['photo_key'] for s in added['slots']] == [10, 11]


# --- what a relayout keeps ------------------------------------------------------------------------


def _locked_and_edited(layout: dict[str, Any]) -> dict[str, Any]:
    """The layout as a person leaves it: a crop set on the first photo of page 3, the book's title typed."""
    slot = slot_of(layout, 'page-0003', 0)
    title = next(t for t in layout['pages'][0]['texts'] if t['role'] == 'title')
    body = put(
        on('page-0003', slots=[{'slot_id': slot['slot_id'], 'crop': crop_for(slot, slot['photo_key'], share=0.8)}]),
        on('page-0001', texts=[{'text_id': title['text_id'], 'text': 'My own title'}]),
    )  # fmt: skip
    return edits.apply_edit(layout, body, facts(layout))


def _merged(new: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
    subjects = {k: subject(k) for k in range(1, 20)}
    return kept.merge_kept(new, old, subjects, layout_job.stored_slot)


def test_a_relayout_puts_back_a_locked_crop_in_the_same_box_and_an_edited_text() -> None:
    old = _locked_and_edited(book())
    got = _merged(book(), old)
    was = slot_of(old, 'page-0003', 0)
    now = slot_of(got, 'page-0003', 0)
    assert now['crop'] == pytest.approx(was['crop'])
    assert now['locked'] is True
    title = next(t for t in got['pages'][0]['texts'] if t['role'] == 'title')
    assert (title['text'], title['edited']) == ('My own title', True)
    untouched = slot_of(got, 'page-0002', 0)
    assert untouched == slot_of(
        book(), 'page-0002', 0
    )  # what the person did not touch is the new layout's


def test_a_locked_photo_keeps_its_lock_but_is_framed_again_when_its_place_is_not_the_same_box() -> (
    None
):
    old = _locked_and_edited(book())
    was = slot_of(old, 'page-0003', 0)
    moved = book()
    page = next(p for p in moved['pages'] if p['page_id'] == 'page-0003')
    first, second = page['slots']
    first['photo_key'], second['photo_key'] = second['photo_key'], first['photo_key']
    got = _merged(moved, old)
    now = next(s for p in got['pages'] for s in p['slots'] if s['photo_key'] == was['photo_key'])
    assert now['locked'] is True
    assert now['crop'] != was['crop']  # another box: the layout's own framing stands


def test_an_edited_text_of_a_photo_follows_that_photos_slot() -> None:
    sheet = _sheet_layout()
    page = sheet['pages'][0]
    slot = page['slots'][2]
    owned = next(
        t for t in page['texts'] if t['slot_id'] == slot['slot_id'] and t['role'] == 'file_name'
    )
    body = put(on(page['page_id'], texts=[{'text_id': owned['text_id'], 'text': 'Grandma.jpg'}]))
    old = edits.apply_edit(sheet, body, facts(sheet, kind='contact_sheet'))
    fresh = _sheet_layout()
    for t in fresh['pages'][0]['texts']:
        assert t['text'] != 'Grandma.jpg'
    # the new layout puts the same photo in the first cell
    fresh['pages'][0]['slots'].insert(0, fresh['pages'][0]['slots'].pop(2))
    for text in fresh['pages'][0]['texts']:
        if text['slot_id'] == slot['slot_id']:
            text['slot_id'] = fresh['pages'][0]['slots'][0]['slot_id']
    got = _merged(fresh, old)
    follows = [t for t in got['pages'][0]['texts'] if t['text'] == 'Grandma.jpg']
    assert len(follows) == 1
    assert follows[0]['slot_id'] == got['pages'][0]['slots'][0]['slot_id']


def test_a_relayout_without_edits_changes_nothing_of_the_new_layout() -> None:
    new = book()
    assert _merged(new, book()) == new


@dataclass
class KeptWorld:
    asked: list[Sequence[int]] = field(default_factory=list)
    allowed: set[int] = field(default_factory=lambda: {20, 21})


@pytest.fixture
def kept_world(monkeypatch: pytest.MonkeyPatch) -> KeptWorld:
    w = KeptWorld()

    async def rules(*_a: Any) -> Eligibility:
        return Eligibility(('MACHINE',), {}, '1.0', ('ADDED',))

    async def eligible_among(
        _s: Any, _p: Any, keys: Sequence[int], where: Sequence[str], _params: Any
    ) -> set[int]:
        assert tuple(where) == ('ADDED',)  # the shorter rule: a person chose these photos
        w.asked.append(list(keys))
        return {k for k in keys if k in w.allowed}

    async def facts_of(_s: Any, _p: Any, keys: Sequence[int]) -> list[Any]:
        return [
            SimpleNamespace(
                photo_key=k, taken_local=dt.datetime(2019, 6, k % 28 + 1, tzinfo=dt.UTC)
            )
            for k in keys
        ]

    async def picks_of_shots(_s: Any, _p: Any, shots: Sequence[Any]) -> list[Any]:
        return [_pick(s.photo_key, taken=s.taken) for s in shots]

    monkeypatch.setattr(kept, 'eligibility', rules)
    monkeypatch.setattr(kept, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(kept.reads, 'eligible_among', eligible_among)
    monkeypatch.setattr(kept.reads, 'photo_facts', facts_of)
    monkeypatch.setattr(kept.picks_service, 'picks_of_shots', picks_of_shots)
    return w


def _pick(key: int, *, taken: dt.datetime, chapter: int = 0, title: str = '') -> Any:
    return picks_module.PrintPick(
        key, f'img{key}', subject(key), taken, chapter, title, None, False
    )


def _old_with_locked(*keys: int) -> dict[str, Any]:
    return {
        'pages': [
            {
                'slots': [{'photo_key': k, 'locked': True} for k in keys]
                + [{'photo_key': 99, 'locked': False}]
            }
        ]
    }


def test_a_locked_photo_the_choice_left_out_is_put_back_in_time_order_and_in_its_chapter(
    kept_world: KeptWorld,
) -> None:
    kept_world.allowed = {4}
    chosen = [
        _pick(1, taken=dt.datetime(2019, 6, 2, tzinfo=dt.UTC), chapter=0, title='Day 1'),
        _pick(2, taken=dt.datetime(2019, 6, 10, tzinfo=dt.UTC), chapter=1, title='Day 2'),
    ]
    got = asyncio.run(kept.with_locked(None, PROJECT, chosen, _old_with_locked(4)))  # type: ignore[arg-type]
    assert [p.photo_key for p in got] == [1, 4, 2]  # taken on June 5: between the two
    assert (got[1].chapter, got[1].chapter_title) == (0, 'Day 1')  # the chapter of the pick before
    assert kept_world.asked == [[4]]


def test_a_locked_photo_that_may_no_longer_be_printed_is_dropped_and_an_unlocked_one_is_ignored(
    kept_world: KeptWorld,
) -> None:
    kept_world.allowed = set()
    chosen = [_pick(1, taken=dt.datetime(2019, 6, 2, tzinfo=dt.UTC))]
    got = asyncio.run(kept.with_locked(None, PROJECT, chosen, _old_with_locked(20)))  # type: ignore[arg-type]
    assert [p.photo_key for p in got] == [1]
    assert kept_world.asked == [[20]]  # 99 is not locked: it was not asked about


def test_a_locked_photo_the_choice_kept_is_not_read_again(kept_world: KeptWorld) -> None:
    chosen = [_pick(20, taken=dt.datetime(2019, 6, 2, tzinfo=dt.UTC))]
    got = asyncio.run(kept.with_locked(None, PROJECT, chosen, _old_with_locked(20)))  # type: ignore[arg-type]
    assert got == chosen
    assert kept_world.asked == []


# --- the relayout route's flow --------------------------------------------------------------------


def _relayout(keep: bool = True, print_id: str = PRINT_ID) -> Any:
    return asyncio.run(
        edits.relayout(None, PROJECT, print_id, keep_edited=keep)  # type: ignore[arg-type]
    )


@pytest.fixture
def started(shelf: Shelf, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    marked: list[tuple[int, uuid.UUID]] = []

    async def start_relayout(_s: Any, key: int, job: uuid.UUID) -> bool:
        marked.append((key, job))
        return shelf.head.state != 'laying_out'

    async def start_job(
        session: Any, kind: str, project: Any, *, params: Any, requested_by: str, with_rows: Any
    ) -> Any:
        job = SimpleNamespace(id=uuid.UUID(int=77))
        await with_rows(session, job)
        calls.append({'kind': kind, 'params': params, 'by': requested_by, 'marked': list(marked)})
        return SimpleNamespace(job=job, created=True)

    monkeypatch.setattr(edits.repo, 'start_relayout', start_relayout)
    monkeypatch.setattr(edits, 'start_job', start_job)
    return calls


@pytest.mark.parametrize('keep', [True, False])
def test_a_relayout_marks_the_document_laying_out_and_queues_the_job_with_the_choice(
    shelf: Shelf, started: list[dict[str, Any]], keep: bool
) -> None:
    ref = _relayout(keep)
    (call,) = started
    assert call['kind'] == 'library_print_layout'
    assert call['params'] == {'print_id': PRINT_ID, 'keep_edited': keep}
    assert call['marked'] == [(9, uuid.UUID(int=77))]
    assert (ref.id, ref.kind) == (str(uuid.UUID(int=77)), 'library_print_layout')
    assert ref.label == 'Laying out the pages'


def test_a_failed_document_is_retried_by_a_relayout(
    shelf: Shelf, started: list[dict[str, Any]]
) -> None:
    shelf.head.state = 'failed'
    _relayout()
    assert len(started) == 1


def test_a_document_that_is_being_laid_out_or_not_there_is_refused(
    shelf: Shelf, started: list[dict[str, Any]]
) -> None:
    shelf.head.state = 'laying_out'
    with pytest.raises(RequestRejectedError) as busy:
        _relayout()
    assert (busy.value.status_code, busy.value.detail['error']) == (409, 'print_laying_out')
    with pytest.raises(RequestRejectedError) as missing:
        _relayout(print_id=str(uuid.UUID(int=5)))
    assert missing.value.status_code == 404
    assert started == []


def test_the_relayout_statement_takes_a_draft_or_a_failed_document_only() -> None:
    sql = repo_module._RELAYOUT_SQL.text
    assert "state IN ('draft', 'failed')" in sql
    assert "SET state = 'laying_out'" in sql


# --- the candidates of a slot ---------------------------------------------------------------------


@dataclass
class Candidates:
    found: list[Any] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def pool(shelf: Shelf, monkeypatch: pytest.MonkeyPatch) -> Candidates:
    c = Candidates()

    async def candidate_page(
        _s: Any,
        _p: Any,
        keys: Sequence[int],
        skip: Sequence[int],
        where: Sequence[str],
        params: Any,
        *,
        after: Any,
        limit: int,
    ) -> list[Any]:
        c.calls.append(
            {
                'keys': list(keys),
                'skip': list(skip),
                'where': tuple(where),
                'after': after,
                'limit': limit,
            }
        )
        rows = [r for r in c.found if after is None or (r.taken_local, r.photo_key) < after]
        return rows[:limit]

    async def library_scope(*_a: Any, **_k: Any) -> object:
        return object()

    async def tiles(_s: Any, _scope: Any, keys: Sequence[int]) -> list[tuple[int, Any]]:
        return [(k, _tile(k)) for k in keys]

    async def subjects(_s: Any, _p: Any, keys: Sequence[int]) -> dict[int, PhotoSubject]:
        return {k: subject(k) for k in keys}

    monkeypatch.setattr(edits.repo, 'candidate_page', candidate_page)
    monkeypatch.setattr(edits.query, 'library_scope', library_scope)
    monkeypatch.setattr(edits, 'keyed_tiles_for', tiles)
    monkeypatch.setattr(edits, 'photo_subjects', subjects)
    return c


def _tile(key: int) -> Any:
    from src.schemas.curation.library_organise import PhotoTile

    return PhotoTile(
        image_id=f'img{key}', aspect=1.5, thumbhash=None, thumbnail_url=f'/t/{key}',
        taken_local='2019-06-14T18:22:05', favourite=False, pick='none', badges=[], alt='Photo',
    )  # fmt: skip


def _row(key: int, day: int) -> Any:
    return SimpleNamespace(photo_key=key, taken_local=dt.datetime(2019, 6, day, 12, tzinfo=dt.UTC))


def _candidates(page: str, slot: str, cursor: str | None = None, limit: int = 2) -> Any:
    return asyncio.run(
        edits.candidates(None, PROJECT, PRINT_ID, page, slot, cursor, limit)  # type: ignore[arg-type]
    )


def test_the_candidates_are_the_sources_photos_not_on_the_page_read_by_the_shorter_rule(
    shelf: Shelf, pool: Candidates
) -> None:
    page = next(p for p in shelf.row.layout['pages'] if p['page_id'] == 'page-0003')
    slot = page['slots'][0]
    pool.found = [_row(20, 20), _row(21, 10)]
    got = _candidates('page-0003', slot['slot_id'])
    (call,) = pool.calls
    assert call['where'] == ('ADDED',)
    assert call['skip'] == [s['photo_key'] for s in page['slots']]
    assert call['keys'] == [10, 11]  # the pool of the source, as documents.source_pool gave it
    assert [c.image_id for c in got.candidates] == ['img20', 'img21']
    for c in got.candidates:
        assert c.ppi > 0
        assert c.ppi_level in ('ok', 'soft', 'low')
        assert c.ppi_words


def test_the_candidates_page_by_the_keyset_newest_first_without_overlap(
    shelf: Shelf, pool: Candidates
) -> None:
    slot = slot_of(shelf.row.layout, 'page-0003', 0)
    pool.found = [_row(k, d) for k, d in ((30, 28), (31, 27), (32, 26), (33, 25), (34, 24))]
    first = _candidates('page-0003', slot['slot_id'])
    assert [c.image_id for c in first.candidates] == ['img30', 'img31']
    assert first.next_cursor is not None
    second = _candidates('page-0003', slot['slot_id'], first.next_cursor)
    assert [c.image_id for c in second.candidates] == ['img32', 'img33']
    third = _candidates('page-0003', slot['slot_id'], second.next_cursor)
    assert [c.image_id for c in third.candidates] == ['img34']
    assert third.next_cursor is None
    assert [c['limit'] for c in pool.calls] == [3, 3, 3]
    assert pool.calls[1]['after'] == (dt.datetime(2019, 6, 27, 12, tzinfo=dt.UTC), 31)


def test_a_cursor_this_list_did_not_serve_is_refused_and_a_missing_page_or_place_is_404(
    shelf: Shelf, pool: Candidates
) -> None:
    slot = slot_of(shelf.row.layout, 'page-0003', 0)
    for bad in (
        'garbage',
        encode_cursor('prints', [5]),
        encode_cursor('print_candidates', ['x', 1]),
    ):
        with pytest.raises(CursorError):
            _candidates('page-0003', slot['slot_id'], bad)
    for page, place in (('page-0099', 'x'), ('page-0003', 'nope')):
        with pytest.raises(RequestRejectedError) as caught:
            _candidates(page, place)
        assert caught.value.status_code == 404
    with pytest.raises(RequestRejectedError) as unknown:
        asyncio.run(
            edits.candidates(None, PROJECT, str(uuid.UUID(int=5)), 'p', 's', None, 2)  # type: ignore[arg-type]
        )
    assert unknown.value.status_code == 404


def test_the_candidate_statement_is_a_keyset_over_the_sources_photos_and_never_an_offset() -> None:
    sql = repo_module.candidates_sql(['s.taken_local IS NOT NULL', 'NOT (s.hidden)'])
    assert 'ORDER BY s.taken_local DESC, s.photo_key DESC' in sql
    assert '(s.taken_local, s.photo_key) < ' in sql
    assert 'OFFSET' not in sql.upper()
    assert 'AND s.taken_local IS NOT NULL AND NOT (s.hidden)' in sql
    assert 's.photo_key = ANY(CAST(:keys AS bigint[]))' in sql
    assert 's.project_id = :project' in sql
