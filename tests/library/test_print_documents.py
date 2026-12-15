"""The print documents a person creates and reads (lane L-PD): the catalogue the create dialog offers, then
the documents themselves. Offline: the statements are answered by small fakes, each test reads one rule."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.core.exceptions import RequestRejectedError
from src.db.repos import print_documents as repo_module
from src.db.repos.photo_reads import PictureRef
from src.domain.framing import PhotoSubject
from src.domain.job_failure import JobFailedError
from src.domain.print_geometry import load_catalogue, page_frame
from src.domain.print_layout import BookPhoto, PageBuilder, load_templates
from src.domain.print_words import RESOLUTION_WORDS, profile_summary
from src.schemas.curation.library_prints import PrintCreate, PrintKind
from src.services.curation.list_cursor import CursorError, encode_cursor
from src.services.library.memories.eligibility import Eligibility
from src.services.library.prints import documents, layout_job, picks, served
from src.services.library.prints.calendar_marks import CalendarMarks, DayMark
from src.services.library.prints.captions import PhotoWords, PrintWords
from src.services.library.prints.picks import PrintPick
from src.services.privacy.redact_boxes import PhotoRedaction
from tests._fake_args import fake_job_context, fake_session


# --- the list card -------------------------------------------------------------------------------------


def test_a_list_card_names_its_profile_and_page_size_from_the_catalogue() -> None:
    catalogue = load_catalogue()
    profile = catalogue.profiles[0]
    size = catalogue.page_size(profile.page_size_ids[0])
    row = repo_module.CardRow(
        1, 'p1', 'book', 'Summer', 'draft', 24, None, None,
        dt.datetime(2026, 12, 4, tzinfo=dt.UTC), dt.datetime(2026, 12, 4, tzinfo=dt.UTC), 60, None,
        profile.profile_id, size.page_size_id,
    )  # fmt: skip
    card = served.served_card(row, None, PhotoRedaction(), '/api')
    assert (card.profile_title, card.page_size_title) == (profile.title, size.title)


# --- the profiles and templates -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ('country', 'page_size'),
    [
        (None, 'a4_portrait'),
        ('DE', 'a4_portrait'),
        ('US', 'letter_portrait'),
        ('CA', 'letter_portrait'),
    ],
)
def test_the_default_page_size_follows_the_holiday_country(
    country: str | None, page_size: str
) -> None:
    served = documents.profiles_wire(load_catalogue(), country)
    assert served.default_page_size_id == page_size
    default = next(p for p in served.profiles if p.profile_id == served.default_profile_id)
    assert page_size in default.page_size_ids
    assert page_size in {s.page_size_id for s in served.page_sizes}


def test_every_profile_is_served_with_a_sentence_naming_its_standard_and_bleed() -> None:
    served = documents.profiles_wire(load_catalogue(), None)
    by_id = {p.profile_id: p.summary for p in served.profiles}
    assert by_id['shop_bleed'] == 'PDF/X-4 for print shops, 3 mm bleed'
    assert by_id['prodigi_book'] == 'PDF/X-4 for print shops, no bleed'
    assert by_id['office'] == 'Plain PDF, no bleed'
    assert by_id['lulu_interior'] == 'Plain PDF, 3.175 mm bleed'
    assert profile_summary('pdf_x4', 5.0) == 'PDF/X-4 for print shops, 5 mm bleed'


def test_the_kinds_are_served_with_their_words_and_the_calendar_is_a_printed_one() -> None:
    served = documents.profiles_wire(load_catalogue(), None)
    kinds = {k.kind: k for k in served.kinds}
    assert list(kinds) == ['book', 'calendar', 'prints', 'collage', 'contact_sheet']
    assert kinds['calendar'].label == 'Printed calendar'
    assert all(k.label and k.description for k in served.kinds)


def test_the_print_sizes_and_page_sizes_are_the_catalogues() -> None:
    catalogue = load_catalogue()
    served = documents.profiles_wire(catalogue, None)
    assert [s.print_size_id for s in served.print_sizes] == [
        s.print_size_id for s in catalogue.print_sizes
    ]
    assert [s.page_size_id for s in served.page_sizes] == [
        s.page_size_id for s in catalogue.page_sizes
    ]


def test_the_templates_of_a_kind_carry_the_trim_sides_and_the_caption_places() -> None:
    book = documents.templates('book').templates
    assert book
    assert {t.kind for t in book} == {'book'}
    full = next(t for t in book if t.template_id == 'book_1_full')
    assert full.slots[0].to_trim, 'a full-bleed place says which sides run to the trim'
    assert set(full.slots[0].to_trim) <= {'left', 'top', 'right', 'bottom'}
    captioned = next(t for t in book if t.template_id == 'book_1_caption')
    caption = next(x for x in captioned.texts if x.for_slot is not None)
    assert caption.for_slot == 0
    assert any(x.alt_box is not None for t in book for x in t.texts)
    assert all(x.alt_box is None or len(x.alt_box) == 4 for t in book for x in t.texts)


def test_no_kind_asks_for_every_template_and_a_kind_filters() -> None:
    everything = documents.templates(None).templates
    kinds = {t.kind for t in everything}
    assert kinds == {'book', 'calendar', 'prints', 'collage', 'contact_sheet'}
    assert [t.template_id for t in documents.templates('calendar').templates] == [
        t.template_id for t in everything if t.kind == 'calendar'
    ]


# --- creating a document -------------------------------------------------------------------------------


PROJECT = uuid.UUID(int=12)
MEMORY = '2c7e9a40-8f1b-4d63-a0b5-3e6d1c9f8a72'
ALBUM = '5b0e2d1a-7c4f-4e6b-9a3d-1f8c6e2b4a70'
RULES = Eligibility(('MACHINE',), {}, '1.0', ('ADDED',))


@dataclass
class Made:
    started: list[dict[str, Any]] = field(default_factory=list)
    inserted: list[dict[str, Any]] = field(default_factory=list)
    eligible: set[int] = field(default_factory=lambda: {1, 2, 3})
    memory_photos: int = 5
    album_keys: list[int] = field(default_factory=lambda: [1, 2, 3])
    asked_rules: list[tuple[str, ...]] = field(default_factory=list)


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> Made:
    m = Made()

    async def eligible(*_a: Any) -> Eligibility:
        return RULES

    async def memory_row(_s: Any, _p: Any, memory_id: uuid.UUID, _excluded: Any) -> Any:
        return SimpleNamespace(entity_key=70) if str(memory_id) == MEMORY else None

    async def eligible_counts(_s: Any, _p: Any, keys: Sequence[int], *_a: Any) -> dict[int, int]:
        return dict.fromkeys(keys, m.memory_photos)

    async def eligible_among(
        _s: Any, _p: Any, keys: Sequence[int], where: Sequence[str], _params: Any
    ) -> set[int]:
        m.asked_rules.append(tuple(where))
        return {k for k in keys if k in m.eligible}

    async def source_keys(_s: Any, _p: Any, source: Any) -> tuple[list[int], bool]:
        return list(m.album_keys), source.album_id is not None

    async def album_row(_s: Any, _p: Any, album_id: str) -> Any:
        if album_id != ALBUM:
            raise RequestRejectedError(404, {'detail': 'no album'})
        return SimpleNamespace(entity_key=80)

    async def insert_document(_s: Any, _p: Any, print_id: uuid.UUID, **fields: Any) -> int:
        m.inserted.append({'print_id': print_id, **fields})
        return 9

    async def start_job(
        session: Any, kind: str, project: Any, *, params: Any, requested_by: str, with_rows: Any
    ) -> Any:
        job = SimpleNamespace(id=uuid.UUID(int=77))
        m.started.append({'kind': kind, 'params': params, 'requested_by': requested_by})
        await with_rows(session, job)
        return SimpleNamespace(job=job, created=True)

    monkeypatch.setattr(documents, 'eligibility', eligible)
    monkeypatch.setattr(documents, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(documents.memory_views, 'memory_row', memory_row)
    monkeypatch.setattr(documents.reads, 'eligible_counts', eligible_counts)
    monkeypatch.setattr(documents.reads, 'eligible_among', eligible_among)
    monkeypatch.setattr(documents.picks, 'source_keys', source_keys)
    monkeypatch.setattr(documents.albums, 'album_row', album_row)
    monkeypatch.setattr(documents.repo, 'insert_document', insert_document)
    monkeypatch.setattr(documents, 'start_job', start_job)
    return m


def _body(**over: Any) -> PrintCreate:
    base: dict[str, Any] = {
        'kind': 'book',
        'source': {'memory_id': MEMORY},
        'profile_id': 'office',
        'page_size_id': 'a4_portrait',
        'title': None,
        'options': {'kind': 'book', 'captions': True},
    }
    return PrintCreate.model_validate({**base, **over})


def _create(body: PrintCreate) -> Any:
    return asyncio.run(documents.create(fake_session(), PROJECT, body))


def _refused(body: PrintCreate) -> RequestRejectedError:
    with pytest.raises(RequestRejectedError) as caught:
        _create(body)
    return caught.value


def _code(error: RequestRejectedError) -> str:
    return str(error.detail['error'])


KIND_OPTIONS: dict[str, dict[str, Any]] = {
    'book': {'kind': 'book', 'captions': True},
    'calendar': {'kind': 'calendar', 'year': 2027, 'holidays': True, 'birthdays': True},
    'prints': {'kind': 'prints', 'size_ids': ['4x6_in'], 'border_mm': 0.0},
    'collage': {'kind': 'collage'},
    'contact_sheet': {'kind': 'contact_sheet', 'columns': 4},
}


@pytest.mark.parametrize('kind', list(KIND_OPTIONS))
def test_a_create_stores_a_document_waiting_for_its_layout_and_queues_the_interactive_job(
    made: Made, kind: str
) -> None:
    started = _create(_body(kind=kind, options=KIND_OPTIONS[kind]))
    assert started.job_id == str(uuid.UUID(int=77))
    (job,) = made.started
    assert job['kind'] == 'library_print_layout'
    assert job['requested_by'] == 'api'
    assert job['params'] == {'print_id': started.print_id, 'keep_edited': False}
    (row,) = made.inserted
    assert str(row['print_id']) == started.print_id
    assert row['kind'] == kind
    assert row['title'] == ''  # the job takes the source's own title
    assert json.loads(row['options'])['kind'] == kind
    assert json.loads(row['source_body']) == {'memory_id': MEMORY}
    assert (row['source_kind'], row['source_entity_key']) == ('memory', 70)
    assert row['job_id'] == uuid.UUID(int=77)


def test_the_title_the_person_gave_is_stored_and_an_album_is_the_source_entity(made: Made) -> None:
    _create(_body(title='Summer', source={'album_id': ALBUM}))
    (row,) = made.inserted
    assert row['title'] == 'Summer'
    assert (row['source_kind'], row['source_entity_key']) == ('album', 80)


def test_a_range_and_a_selection_have_no_source_entity(made: Made) -> None:
    _create(_body(source={'range': {'start': '2019-06-10', 'end': '2019-06-24'}}))
    _create(_body(source={'selection': {'image_ids': ['a' * 32]}}))
    assert [(r['source_kind'], r['source_entity_key']) for r in made.inserted] == [
        ('range', None),
        ('selection', None),
    ]


def test_a_kind_the_profile_does_not_print_is_refused_with_its_sentence(made: Made) -> None:
    error = _refused(
        _body(kind='calendar', profile_id='prodigi_book', page_size_id='a4_portrait',
              options=KIND_OPTIONS['calendar'])
    )  # fmt: skip
    assert error.status_code == 422
    assert _code(error) == 'print_kind_not_in_profile'
    assert 'Prodigi photo book does not print a printed calendar' in error.detail['message']
    assert not made.started
    assert not made.inserted


@pytest.mark.parametrize(
    ('over', 'word'),
    [
        ({'profile_id': 'nobody'}, 'profile'),
        ({'page_size_id': 'square_12in'}, 'page size'),
        ({'kind': 'prints', 'options': {'kind': 'prints', 'size_ids': ['1x1_in']}}, 'print size'),
    ],
)
def test_a_choice_the_catalogue_does_not_hold_is_refused(
    made: Made, over: dict[str, Any], word: str
) -> None:
    error = _refused(_body(**over))
    assert (error.status_code, _code(error)) == (422, 'print_choice_unknown')
    assert word in error.detail['message']
    assert not made.started


def test_a_memory_the_library_does_not_hold_is_404_and_one_with_no_printable_photo_is_empty(
    made: Made,
) -> None:
    assert _refused(_body(source={'memory_id': str(uuid.UUID(int=5))})).status_code == 404
    made.memory_photos = 0
    error = _refused(_body())
    assert (error.status_code, _code(error)) == (422, 'print_source_empty')
    assert not made.started


def test_an_album_with_no_photo_that_may_be_printed_is_empty_and_the_rule_is_the_kinds(
    made: Made,
) -> None:
    made.eligible = set()
    assert _code(_refused(_body(source={'album_id': ALBUM}))) == 'print_source_empty'
    assert made.asked_rules == [('MACHINE',)]  # a book reads the machine rule
    made.asked_rules.clear()
    made.eligible = {2}
    _create(
        _body(
            kind='contact_sheet', source={'album_id': ALBUM}, options=KIND_OPTIONS['contact_sheet']
        )
    )
    assert made.asked_rules == [('ADDED',)]  # a contact sheet prints what the person chose


def test_a_source_larger_than_the_choice_reads_is_refused_with_the_served_sentence(
    made: Made, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def too_many(*_a: Any) -> Any:
        raise picks.PrintSourceTooLargeError

    monkeypatch.setattr(documents.picks, 'source_keys', too_many)
    error = _refused(_body(source={'album_id': ALBUM}))
    assert (error.status_code, _code(error)) == (422, 'print_source_too_large')
    assert 'more than' in error.detail['message']


# --- the layout job -----------------------------------------------------------------------------------


TAKEN = dt.datetime(2019, 6, 14, 18, 22, tzinfo=dt.UTC)


def _pick(key: int, *, chapter: int = 0, title: str = '', caption: str | None = None) -> PrintPick:
    wide = key % 2 == 1
    subject = (
        PhotoSubject(6000, 4000, faces=((0.4, 0.2, 0.5, 0.35),))
        if wide
        else PhotoSubject(4000, 6000, faces=((0.4, 0.2, 0.5, 0.35),))
    )
    taken = TAKEN + dt.timedelta(days=key)
    return PrintPick(key, f'img{key}', subject, taken, chapter, title, caption, key == 1)


@dataclass
class Laying:
    picks: list[PrintPick] = field(default_factory=list)
    asked: dict[str, Any] = field(default_factory=dict)
    marks: CalendarMarks | None = None
    country: str | None = 'US'


@pytest.fixture
def laying(monkeypatch: pytest.MonkeyPatch) -> Laying:
    w = Laying()

    async def picks_for(_s: Any, _p: Any, source: Any, kind: str, capacity: int) -> list[PrintPick]:
        w.asked.update(kind=kind, capacity=capacity, source=source)
        return w.picks

    async def words_for(
        _s: Any, _p: Any, _source: Any, found: Sequence[PrintPick], *, title: str | None = None
    ) -> PrintWords:
        return PrintWords(
            title=title or 'Summer in Lisbon',
            subtitle='A week by the river',
            period='June 10 to June 24, 2019',
            places=('Lisbon',),
            chapter_captions={0: 'A day by the river.'},
            photos={p.photo_key: PhotoWords('Alfama', 'June 14, 2019') for p in found},
        )

    async def marks_for(_s: Any, _p: Any, _source: Any, **kw: Any) -> CalendarMarks:
        w.asked['calendar'] = kw
        assert w.marks is not None
        return w.marks

    async def names(_s: Any, _p: Any, keys: Sequence[int]) -> dict[int, tuple[str | None, str]]:
        return {k: (f'IMG_{k:04d}.JPG', f'originals/{k}') for k in keys}

    async def values(*_a: Any) -> Any:
        return SimpleNamespace(holiday_country=w.country)

    monkeypatch.setattr(layout_job.picks_service, 'picks_for', picks_for)
    monkeypatch.setattr(layout_job.captions, 'words_for', words_for)
    monkeypatch.setattr(layout_job.calendar_marks, 'calendar_marks', marks_for)
    monkeypatch.setattr(layout_job, 'photo_names', names)
    monkeypatch.setattr(layout_job, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(layout_job.library_settings, 'read_values', values)
    return w


def _lay_out(kind: PrintKind, options: dict[str, Any], **over: Any) -> layout_job.Laid:
    body = _body(kind=kind, options=options, **over)
    return asyncio.run(
        layout_job.lay_out(
            fake_session(),
            PROJECT,
            kind=kind,
            source=body.source,
            options=body.options,
            profile_id=body.profile_id,
            page_size_id=body.page_size_id,
            title=body.title,
        )
    )


def _wire_text(laid: layout_job.Laid) -> str:
    return json.dumps(laid.layout)


def test_a_book_is_laid_out_and_stored_with_its_photos_title_and_cover(laying: Laying) -> None:
    laying.picks = [_pick(k, chapter=k // 3, title=f'Day {k // 3}') for k in range(1, 8)]
    laid = _lay_out('book', KIND_OPTIONS['book'])
    assert laid.layout['version'] == 'print_layout/1'
    assert laid.title == 'Summer in Lisbon'
    assert set(laid.photo_keys) == set(range(1, 8))
    assert laid.layout['cover_photo_key'] == laid.photo_keys[0]
    json.loads(_wire_text(laid))  # plain JSON: it is a jsonb column
    for page in laid.layout['pages']:
        assert page['trim_mm'] == [210.0, 297.0]
        assert {s['photo_key'] for s in page['slots']} <= set(range(1, 8))
        for text in page['texts']:
            assert text['edited'] is False
            owner = text['slot_id']
            if owner is not None:
                assert owner in {s['slot_id'] for s in page['slots']}, (
                    'a caption names a slot of its page'
                )


def test_a_book_reads_its_photos_at_the_profiles_capacity(laying: Laying) -> None:
    laying.picks = [_pick(k) for k in range(1, 4)]
    _lay_out('book', KIND_OPTIONS['book'])
    office = load_catalogue().profile('office')
    assert laying.asked['capacity'] == layout_job.capacity_of('book', office, 1)
    assert laying.asked['capacity'] == layout_job.BOOK_AUTO_PAGES * layout_job.BOOK_PHOTOS_PER_PAGE
    assert laying.asked['kind'] == 'book'


def test_the_caption_of_a_photo_is_its_place_and_day_and_a_memorys_own_caption_wins(
    laying: Laying,
) -> None:
    said = PrintWords(
        'T',
        None,
        '',
        (),
        {},
        {1: PhotoWords('Alfama', 'June 14, 2019'), 2: PhotoWords(None, 'June 15, 2019')},
    )
    assert layout_job.book_photo(_pick(1), said, False).caption == 'Alfama, June 14, 2019'
    assert layout_job.book_photo(_pick(2), said, False).caption == 'June 15, 2019'
    assert layout_job.book_photo(_pick(1, caption='The beach'), said, False).caption == 'The beach'
    assert layout_job.book_photo(_pick(3), said, False).caption is None


def test_a_book_page_text_of_a_photo_is_marked_with_its_slot() -> None:
    template = next(t for t in load_templates() if t.template_id == 'book_1_caption')
    frame = page_frame(
        load_catalogue().profile('office'), load_catalogue().page_size('a4_portrait'), 'single'
    )
    builder = PageBuilder('page-0003', template, frame)
    builder.add_photo(0, BookPhoto(1, _pick(1).subject, None, 'Alfama'))
    builder.add_text(0, 'Alfama')
    stored = layout_job.stored_page(builder.page())
    (text,) = stored['texts']
    assert text['slot_id'] == 'page-0003-s0'
    assert text['slot_id'] == stored['slots'][0]['slot_id']
    assert text['edited'] is False


def test_a_contact_sheet_marks_each_file_name_and_date_with_its_cell_and_reads_the_names_once(
    laying: Laying,
) -> None:
    laying.picks = [_pick(k) for k in range(1, 6)]
    laid = _lay_out('contact_sheet', KIND_OPTIONS['contact_sheet'])
    texts = [t for p in laid.layout['pages'] for t in p['texts'] if t['role'] == 'file_name']
    assert sorted(t['text'] for t in texts) == [f'IMG_000{k}.JPG' for k in range(1, 6)]
    for page in laid.layout['pages']:
        slots = {s['slot_id'] for s in page['slots']}
        for t in page['texts']:
            if t['role'] in ('file_name', 'date'):
                assert t['slot_id'] in slots
            else:
                assert t['slot_id'] is None  # the header and the page number belong to no photo
    assert laying.asked['kind'] == 'contact_sheet'


def test_a_contact_sheet_without_file_names_or_dates_has_neither(laying: Laying) -> None:
    laying.picks = [_pick(k) for k in range(1, 4)]
    laid = _lay_out(
        'contact_sheet',
        {'kind': 'contact_sheet', 'columns': 4, 'file_names': False, 'dates': False},
    )
    roles = {t['role'] for p in laid.layout['pages'] for t in p['texts']}
    assert not roles & {'file_name', 'date'}


def test_prints_one_page_per_photo_and_size_and_a_collage_one_page(laying: Laying) -> None:
    laying.picks = [_pick(k) for k in range(1, 4)]
    prints = _lay_out(
        'prints', {'kind': 'prints', 'size_ids': ['4x6_in', '5x7_in'], 'border_mm': 0.0}
    )
    assert len(prints.layout['pages']) == 6
    assert laying.asked['capacity'] == layout_job.MAX_PAGES // 2
    collage = _lay_out('collage', KIND_OPTIONS['collage'])
    assert len(collage.layout['pages']) == 1
    assert laying.asked['capacity'] == layout_job.COLLAGE_CAPACITY


def test_a_source_with_no_photo_is_refused_with_its_sentence(laying: Laying) -> None:
    laying.picks = []
    with pytest.raises(layout_job.LayoutRefusedError) as caught:
        _lay_out('book', KIND_OPTIONS['book'])
    assert caught.value.code == 'print_source_empty'
    assert 'no photos to print' in caught.value.sentence


def test_too_few_photos_for_the_shops_page_range_is_refused_with_its_numbers(
    laying: Laying,
) -> None:
    laying.picks = [_pick(k) for k in range(1, 4)]
    with pytest.raises(layout_job.LayoutRefusedError) as caught:
        _lay_out('book', KIND_OPTIONS['book'], profile_id='prodigi_book')
    assert caught.value.code == 'print_too_few_photos'
    assert 'at least 24 pages' in caught.value.sentence
    assert '3 photos' in caught.value.sentence


def test_a_source_larger_than_the_choice_reads_is_refused_by_the_job_too(
    laying: Laying, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def too_many(*_a: Any) -> Any:
        raise picks.PrintSourceTooLargeError

    monkeypatch.setattr(layout_job.picks_service, 'picks_for', too_many)
    with pytest.raises(layout_job.LayoutRefusedError) as caught:
        _lay_out('book', KIND_OPTIONS['book'])
    assert caught.value.code == 'print_source_too_large'


def _marks(photos: dict[tuple[int, int], PrintPick], note: str | None = None) -> CalendarMarks:
    months = tuple((2027, m) for m in range(1, 13))
    return CalendarMarks(
        months,
        photos,
        (DayMark(dt.date(2027, 12, 25), 'Christmas Day'),),
        (DayMark(dt.date(2027, 6, 14), "Anna's birthday"),),
        note,
    )


def test_a_calendar_takes_the_month_photos_and_marks_of_the_source_and_names_a_missing_country(
    laying: Laying,
) -> None:
    laying.marks = _marks(
        {(2027, 6): _pick(1), (2027, 12): _pick(2)}, note='No holidays are shown.'
    )
    laid = _lay_out('calendar', KIND_OPTIONS['calendar'])
    assert len(laid.layout['pages']) == 13  # a cover and twelve months
    assert laying.asked['calendar']['year'] == 2027
    assert laying.asked['calendar']['with_holidays']
    assert laying.asked['calendar']['with_birthdays']
    assert set(laid.photo_keys) == {1, 2}
    served = {w['code']: w for w in laid.layout['warnings']}
    assert served['print_no_holiday_country']['sentence'] == 'No holidays are shown.'
    assert served['print_month_without_photo']['sentence']  # ten months have none
    month_texts = [t['text'] for p in laid.layout['pages'] for t in p['texts']]
    assert 'Christmas Day' in ' '.join(month_texts)
    assert "Anna's birthday" in ' '.join(month_texts)


def test_a_calendar_that_does_not_ask_for_holidays_says_nothing_of_a_missing_country(
    laying: Laying,
) -> None:
    laying.marks = _marks({(2027, 6): _pick(1)}, note='No holidays are shown.')
    options = {**KIND_OPTIONS['calendar'], 'holidays': False}
    laid = _lay_out('calendar', options)
    assert 'print_no_holiday_country' not in {w['code'] for w in laid.layout['warnings']}


@pytest.mark.parametrize(
    ('week_starts', 'country', 'first'),
    [('sunday', 'DE', 'Sun'), ('monday', 'US', 'Mon'), (None, 'US', 'Sun'), (None, 'DE', 'Mon')],
)
def test_the_week_starts_where_the_person_or_the_countrys_default_says(
    laying: Laying, week_starts: str | None, country: str, first: str
) -> None:
    laying.country = country
    laying.marks = _marks({(2027, 6): _pick(1)})
    options = {**KIND_OPTIONS['calendar'], 'week_starts': week_starts}
    laid = _lay_out('calendar', options)
    june = laid.layout['pages'][6]
    weekdays = [t['text'] for t in june['texts'] if t['role'] == 'weekday']
    assert weekdays[0].startswith(first)


# --- the job body -------------------------------------------------------------------------------------


class _Ctx:
    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.job_id = uuid.UUID(int=77)
        self.project_id = PROJECT
        self.project_slug = 'holiday'

    @contextlib.asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        yield None


@dataclass
class Stored:
    row: Any = None
    finished: list[dict[str, Any]] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)
    members: list[tuple[int, list[int]]] = field(default_factory=list)
    finish_answer: int | None = 4


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch, laying: Laying) -> Stored:
    s = Stored()
    s.row = SimpleNamespace(
        print_key=9,
        state='laying_out',
        kind='book',
        title='',
        source_body={'memory_id': MEMORY},
        options={'kind': 'book', 'captions': True},
        profile_id='office',
        page_size_id='a4_portrait',
    )

    @contextlib.asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield PROJECT

    async def load(_s: Any, _p: Any, _print_id: uuid.UUID) -> Any:
        return s.row

    async def finish(_s: Any, key: int, *, layout: str, n_photos: int, title: str) -> int | None:
        s.finished.append({'key': key, 'layout': json.loads(layout), 'n': n_photos, 'title': title})
        return s.finish_answer

    async def fail(_s: Any, key: int, *, refusal_layout: str) -> None:
        s.failed.append({'key': key, 'layout': json.loads(refusal_layout)})

    async def replace(_s: Any, _p: Any, key: int, keys: Sequence[int]) -> int:
        s.members.append((key, list(keys)))
        return len(keys)

    @contextlib.asynccontextmanager
    async def factory_session() -> AsyncIterator[Any]:
        yield None

    monkeypatch.setattr(layout_job, 'bound_job_project', bound)
    monkeypatch.setattr(layout_job.repo, 'load_document', load)
    monkeypatch.setattr(layout_job.repo, 'finish_layout', finish)
    monkeypatch.setattr(layout_job.repo, 'fail_layout', fail)
    monkeypatch.setattr(layout_job.repo, 'replace_members', replace)
    monkeypatch.setattr(layout_job, 'async_session_factory', lambda: factory_session)
    return s


def _run() -> Any:
    ctx = _Ctx({'print_id': str(uuid.UUID(int=5)), 'keep_edited': False})
    return asyncio.run(layout_job.run(fake_job_context(ctx)))


def test_the_job_stores_the_layout_the_members_and_the_title_in_one_pass(
    stored: Stored, laying: Laying
) -> None:
    laying.picks = [_pick(k) for k in range(1, 5)]
    result = _run()
    assert result['photos'] == 4
    assert result['revision'] == 4
    (done,) = stored.finished
    assert done['n'] == 4
    assert done['title'] == 'Summer in Lisbon'  # the document had no title of its own
    assert stored.members == [(9, [1, 2, 3, 4])] or sorted(stored.members[0][1]) == [1, 2, 3, 4]
    assert not stored.failed


def test_a_layout_that_is_refused_fails_the_document_and_the_job_with_the_same_sentence(
    stored: Stored, laying: Laying
) -> None:
    laying.picks = [_pick(k) for k in range(1, 3)]
    stored.row.profile_id = 'prodigi_book'
    with pytest.raises(JobFailedError) as caught:
        _run()
    assert caught.value.code == 'print_too_few_photos'
    (failed,) = stored.failed
    (warning,) = failed['layout']['warnings']
    assert warning['code'] == 'print_too_few_photos'
    assert str(caught.value) == warning['sentence']
    assert failed['layout']['pages'] == []
    assert not stored.finished


def test_an_unexpected_error_does_not_leave_the_document_waiting(
    stored: Stored, laying: Laying, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError('database went away')

    monkeypatch.setattr(layout_job.picks_service, 'picks_for', boom)
    with pytest.raises(RuntimeError):
        _run()
    (failed,) = stored.failed
    assert failed['layout']['warnings'][0]['code'] == 'print_layout_failed'
    assert 'could not be laid out' in failed['layout']['warnings'][0]['sentence']


def test_a_document_that_is_gone_or_not_waiting_is_skipped(stored: Stored) -> None:
    stored.row = None
    assert 'skipped' in _run()
    stored.row = SimpleNamespace(state='draft')
    assert 'skipped' in _run()
    assert not stored.finished
    assert not stored.failed


def test_a_document_deleted_while_it_was_laid_out_takes_no_members(
    stored: Stored, laying: Laying
) -> None:
    laying.picks = [_pick(k) for k in range(1, 4)]
    stored.finish_answer = None
    assert 'skipped' in _run()
    assert stored.members == []


def test_the_layout_job_is_on_the_interactive_queue_with_the_limits_of_the_interface() -> None:
    kind = KINDS['library_print_layout']
    assert kind.queue == TaskQueues.INTERACTIVE
    assert (kind.soft_limit_s, kind.hard_limit_s, kind.max_queue_wait_s) == (120, 150, 60)
    assert (kind.exclusive_group, kind.exclusive_scope) == ('library_print_layout', 'print_id')
    assert kind.project_scope == 'project'
    assert ROUTES[kind.task_name] == TaskQueues.INTERACTIVE


# --- reading, listing and deleting --------------------------------------------------------------------


PRINT_ID = '01934f2e-7b1c-7a3d-8e52-4c0d9a6b1f10'
RULE_ADDED = ('ADDED',)


@dataclass
class Shelf:
    row: Any = None
    held: set[int] = field(default_factory=set)
    eligible: set[int] = field(default_factory=set)
    asked_rules: list[tuple[str, ...]] = field(default_factory=list)
    pages_asked: list[tuple[int | None, int]] = field(default_factory=list)
    cards: list[Any] = field(default_factory=list)
    output: Any = None
    calls: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    deleted_prefixes: list[str] = field(default_factory=list)


def _document_row(laid: layout_job.Laid, **over: Any) -> Any:
    values = {
        'print_key': 9,
        'print_id': PRINT_ID,
        'kind': 'contact_sheet',
        'title': 'Summer in Lisbon',
        'source_kind': 'memory',
        'source_entity_key': 70,
        'source_body': {'memory_id': MEMORY},
        'profile_id': 'office',
        'page_size_id': 'a4_portrait',
        'options': KIND_OPTIONS['contact_sheet'],
        'layout': laid.layout,
        'revision': 3,
        'state': 'draft',
        'n_photos': len(laid.photo_keys),
        'created_at': TAKEN,
        'updated_at': TAKEN,
    }
    return SimpleNamespace(**{**values, **over})


@pytest.fixture
def shelf(monkeypatch: pytest.MonkeyPatch, laying: Laying) -> Shelf:
    s = Shelf()

    async def eligible_rules(*_a: Any) -> Eligibility:
        return RULES

    async def load(_s: Any, _p: Any, wanted: uuid.UUID) -> Any:
        return s.row if s.row is not None and str(wanted) == PRINT_ID else None

    async def members(_s: Any, _p: Any, keys: Sequence[int]) -> dict[int, set[int]]:
        return {k: set(s.held) for k in keys}

    async def eligible_among(
        _s: Any, _p: Any, keys: Sequence[int], where: Sequence[str], _params: Any
    ) -> set[int]:
        s.asked_rules.append(tuple(where))
        return {k for k in keys if k in s.eligible}

    async def pin(_s: Any, keys: Sequence[int]) -> dict[int, PictureRef]:
        return {k: PictureRef(f'{k:032x}', f'{k:012x}') for k in keys}

    async def newest(*_a: Any) -> Any:
        return s.output

    async def list_page(_s: Any, _p: Any, after: int | None, limit: int) -> list[Any]:
        s.pages_asked.append((after, limit))
        return [c for c in s.cards if after is None or c.print_key < after][:limit]

    async def head(_s: Any, _p: Any, wanted: uuid.UUID) -> Any:
        return SimpleNamespace(print_key=9) if str(wanted) == PRINT_ID else None

    async def files_of(_s: Any, _key: int) -> list[str]:
        s.calls.append('files')
        return list(s.files)

    async def delete_document(_s: Any, _p: Any, _wanted: uuid.UUID) -> int:
        s.calls.append('delete')
        return 9

    class Store:
        def delete_prefix(self, key: str) -> None:
            s.calls.append('file')
            s.deleted_prefixes.append(key)

    monkeypatch.setattr(documents, 'eligibility', eligible_rules)
    monkeypatch.setattr(documents, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(documents, 'project_api_base', lambda: '/api/projects/holiday')
    monkeypatch.setattr(documents, 'pin_pictures', pin)
    monkeypatch.setattr(documents.reads, 'eligible_among', eligible_among)
    monkeypatch.setattr(documents.repo, 'load_document', load)
    monkeypatch.setattr(documents.repo, 'members_of', members)
    monkeypatch.setattr(documents.outputs, 'newest_output', newest)
    monkeypatch.setattr(documents.repo, 'list_page', list_page)
    monkeypatch.setattr(documents.repo, 'head', head)
    monkeypatch.setattr(documents.outputs, 'output_files_of', files_of)
    monkeypatch.setattr(documents.repo, 'delete_document', delete_document)
    monkeypatch.setattr(documents, 'build_rooted_store', lambda _roots: Store())
    monkeypatch.setattr(documents, 'storage_root_paths', lambda: None)
    laying.picks = [_pick(k) for k in range(1, 6)]
    laid = _lay_out('contact_sheet', KIND_OPTIONS['contact_sheet'])
    s.row = _document_row(laid)
    s.held = set(laid.photo_keys)
    s.eligible = set(laid.photo_keys)
    return s


def _get() -> Any:
    return asyncio.run(documents.get(fake_session(), PROJECT, PRINT_ID))


def _slots(doc: Any) -> list[Any]:
    return [s for p in doc.pages for s in p.slots]


def _texts_of(doc: Any, role: str) -> dict[str, str]:
    return {t.text_id: t.text for p in doc.pages for t in p.texts if t.role == role}


def test_a_document_is_served_with_every_photo_its_thumbnail_and_its_resolution_words(
    shelf: Shelf,
) -> None:
    doc = _get()
    assert (doc.print_id, doc.kind, doc.state, doc.revision) == (
        PRINT_ID,
        'contact_sheet',
        'draft',
        3,
    )
    assert doc.title == 'Summer in Lisbon'
    assert doc.output is None
    slots = _slots(doc)
    assert len(slots) == 5
    for slot in slots:
        assert not slot.stale
        assert slot.image_id is not None
        assert slot.thumb_url == (
            f'/api/projects/holiday/images/{slot.image_id}/thumbnail?c={slot.image_id[-12:]}'
        )
        assert slot.ppi_level in ('ok', 'soft', 'low')
        assert slot.ppi_words == RESOLUTION_WORDS[slot.ppi_level]
    assert sorted(_texts_of(doc, 'file_name').values()) == [f'IMG_000{k}.JPG' for k in range(1, 6)]
    assert shelf.asked_rules == [RULE_ADDED]  # what a person chose is read by the shorter rule


def test_a_photo_that_may_no_longer_be_printed_is_stale_with_no_thumbnail_and_no_words_of_its_own(
    shelf: Shelf,
) -> None:
    gone = shelf.row.layout['pages'][0]['slots'][1]
    shelf.eligible.discard(gone['photo_key'])
    doc = _get()
    stale = [s for s in _slots(doc) if s.stale]
    assert [s.slot_id for s in stale] == [gone['slot_id']]
    (one,) = stale
    assert one.image_id is None
    assert one.thumb_url is None
    assert (one.ppi, one.ppi_level, one.ppi_words) == (None, None, None)
    names = _texts_of(doc, 'file_name')
    dates = _texts_of(doc, 'date')
    index = gone['slot_id'].rsplit('-s', 1)[1]
    page = gone['slot_id'].rsplit('-s', 1)[0]
    assert names[f'{page}-file_name{index}'] == ''
    assert dates[f'{page}-date{index}'] == ''
    assert sum(1 for v in names.values() if v) == 4  # the other photos keep their words
    warning = next(w for w in doc.warnings if w.code == 'print_slot_stale')
    assert (warning.page_id, warning.slot_id) == (page, gone['slot_id'])
    assert warning.sentence == 'A photo of this page can no longer be printed.'
    assert 'IMG_' not in json.dumps(one.model_dump())


def test_an_erased_photo_whose_member_row_is_gone_is_stale_too(shelf: Shelf) -> None:
    erased = shelf.row.layout['pages'][0]['slots'][0]['photo_key']
    shelf.held.discard(erased)
    shelf.eligible.add(
        erased
    )  # even a row the rule would pass is not served once it left the document
    doc = _get()
    assert [s.stale for s in _slots(doc)] == [True, False, False, False, False]
    assert _slots(doc)[0].image_id is None


def test_a_photo_the_person_swapped_in_that_the_machine_rule_would_drop_is_not_stale(
    shelf: Shelf,
) -> None:
    # the rule given is the shorter one: a blurry photo or a screenshot passes it
    doc = _get()
    assert not any(s.stale for s in _slots(doc))
    assert all(rule == RULE_ADDED for rule in shelf.asked_rules)


def test_a_failed_document_is_served_with_its_reason_and_no_pages(shelf: Shelf) -> None:
    shelf.row = _document_row(
        layout_job.Laid(
            layout_job.refusal('print_too_few_photos', 'Only 3 photos: a book needs 20.'), (), ''
        ),
        state='failed',
        n_photos=0,
        title='',
    )
    doc = _get()
    assert doc.state == 'failed'
    assert doc.pages == []
    assert [(w.code, w.sentence) for w in doc.warnings] == [
        ('print_too_few_photos', 'Only 3 photos: a book needs 20.')
    ]
    assert doc.title == 'Contact sheet'  # no title yet: the kind's own words


def test_the_newest_output_is_served_with_a_link_only_while_its_file_is_there(shelf: Shelf) -> None:
    shelf.output = SimpleNamespace(
        output_id='01934f30-2a44-7c10-9b6e-5d1e8f3a7c21',
        media='pdf',
        status='done',
        layout_revision=3,
        job_id=None,
        size_bytes=48,
        page_count=3,
        report={'warnings': []},
        created_at=TAKEN,
        file_deleted_at=None,
    )
    doc = _get()
    assert doc.output is not None
    assert doc.output.file_url == f'/api/projects/holiday/library/prints/{PRINT_ID}/output/file'
    assert doc.output.layout_revision == 3
    assert doc.output.progress == 1.0
    shelf.output.file_deleted_at = TAKEN
    assert _get().output.file_url is None


def test_an_output_of_a_document_that_lost_a_photo_reads_stale_as_the_output_route_does(
    shelf: Shelf,
) -> None:
    shelf.output = SimpleNamespace(
        output_id='01934f30-2a44-7c10-9b6e-5d1e8f3a7c21',
        media='pdf',
        status='done',
        layout_revision=3,
        job_id=None,
        size_bytes=48,
        page_count=3,
        report={'warnings': []},
        created_at=TAKEN,
        file_deleted_at=None,
    )
    shelf.eligible = set(shelf.eligible) - {next(iter(shelf.held))}
    doc = _get()
    assert doc.output is not None
    assert doc.output.status == 'stale'
    assert doc.output.file_url is None
    assert doc.output.layout_revision == 3


@pytest.mark.parametrize('wanted', ['not-a-uuid', str(uuid.UUID(int=5))])
def test_a_document_the_library_does_not_hold_is_404(shelf: Shelf, wanted: str) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        asyncio.run(documents.get(fake_session(), PROJECT, wanted))
    assert caught.value.status_code == 404
    assert caught.value.detail['error'] == 'not_found'


def _card(key: int, cover: int | None) -> Any:
    return SimpleNamespace(
        print_key=key,
        print_id=str(uuid.UUID(int=key)),
        kind='book',
        title='' if key % 2 else f'Book {key}',
        state='draft',
        page_count=24,
        cover_photo_key=cover,
        output_status=None,
        output_file_deleted_at=None,
        n_photos=5,
        profile_id='office',
        page_size_id='a4_portrait',
        created_at=TAKEN,
        updated_at=TAKEN,
    )


def _list(cursor: str | None = None, limit: int = 2) -> Any:
    return asyncio.run(documents.list_prints(fake_session(), PROJECT, cursor, limit))


def test_the_list_pages_by_a_cursor_of_the_last_key_and_never_by_offset(shelf: Shelf) -> None:
    shelf.cards = [_card(k, k) for k in (30, 20, 10)]
    shelf.eligible = {30, 20, 10}
    first = _list()
    assert [c.print_id for c in first.prints] == [str(uuid.UUID(int=30)), str(uuid.UUID(int=20))]
    assert first.next_cursor is not None
    second = _list(first.next_cursor)
    assert [c.print_id for c in second.prints] == [str(uuid.UUID(int=10))]
    assert second.next_cursor is None
    assert shelf.pages_asked == [
        (None, 3),
        (20, 3),
    ]  # one more than a page tells whether there is a next
    assert 'OFFSET' not in repo_module.LIST_SQL.text.upper()
    assert 'print_key <' in repo_module.LIST_SQL.text


def test_a_card_shows_a_cover_only_while_its_photo_may_be_printed_and_names_an_untitled_kind(
    shelf: Shelf,
) -> None:
    shelf.cards = [_card(31, 31), _card(20, 20), _card(11, None)]
    shelf.eligible = {31}
    page = _list(limit=10)
    covers = [c.cover_url for c in page.prints]
    assert covers[0] == f'/api/projects/holiday/images/{31:032x}/thumbnail?c={31:012x}'
    assert covers[1:] == [None, None]
    assert [c.title for c in page.prints] == ['Photo book', 'Book 20', 'Photo book']
    assert [(c.page_count, c.photo_count) for c in page.prints] == [(24, 5)] * 3
    assert shelf.asked_rules == [RULE_ADDED]


def test_a_card_reads_its_output_stale_by_the_rule_of_the_document_it_belongs_to(
    shelf: Shelf,
) -> None:
    stored = _card(30, 30)
    stored.output_status = 'done'
    removed = _card(20, 20)
    removed.output_status = 'done'
    removed.output_file_deleted_at = TAKEN
    running = _card(10, 10)
    running.output_status = 'running'
    shelf.cards = [stored, removed, running]
    shelf.eligible = {30, 20, 10, 1, 2, 3, 4, 5}
    shelf.held = {1, 2, 3, 4, 5}
    assert [c.output_status for c in _list(limit=10).prints] == ['done', 'done', 'running']
    shelf.held = {1, 2, 3}  # photos erased since the file was made: fewer rows than n_photos
    assert [c.output_status for c in _list(limit=10).prints] == ['stale', 'done', 'running']


def test_a_cursor_this_list_did_not_serve_is_refused(shelf: Shelf) -> None:
    for bad in ('garbage', encode_cursor('memories', [5]), encode_cursor('prints', ['x'])):
        with pytest.raises(CursorError):
            _list(bad)


def test_a_delete_removes_the_files_of_its_outputs_before_the_document(shelf: Shelf) -> None:
    shelf.files = [
        'projects/1/derived/exports/prints/a.pdf',
        'projects/1/derived/exports/prints/b.zip',
    ]
    asyncio.run(documents.delete(fake_session(), PROJECT, PRINT_ID))
    assert shelf.calls == ['files', 'file', 'file', 'delete']
    assert shelf.deleted_prefixes == shelf.files


def test_a_delete_of_a_document_with_no_output_touches_no_store_and_an_unknown_one_is_404(
    shelf: Shelf,
) -> None:
    asyncio.run(documents.delete(fake_session(), PROJECT, PRINT_ID))
    assert shelf.calls == ['files', 'delete']
    with pytest.raises(RequestRejectedError) as caught:
        asyncio.run(documents.delete(fake_session(), PROJECT, str(uuid.UUID(int=5))))
    assert caught.value.status_code == 404


def test_a_relayout_that_keeps_edits_hands_the_old_layout_to_the_layout_and_a_new_one_does_not(
    stored: Stored, laying: Laying, monkeypatch: pytest.MonkeyPatch
) -> None:
    laying.picks = [_pick(k) for k in range(1, 5)]
    old = _lay_out('book', KIND_OPTIONS['book']).layout
    stored.row.layout = old
    seen: list[Any] = []
    real = layout_job.lay_out

    async def spy(*args: Any, **kw: Any) -> Any:
        seen.append(kw.get('old'))
        return await real(*args, **kw)

    monkeypatch.setattr(layout_job, 'lay_out', spy)
    asyncio.run(
        layout_job.run(
            fake_job_context(_Ctx({'print_id': str(uuid.UUID(int=5)), 'keep_edited': True}))
        )
    )
    asyncio.run(
        layout_job.run(
            fake_job_context(_Ctx({'print_id': str(uuid.UUID(int=5)), 'keep_edited': False}))
        )
    )
    assert seen == [old, None]
    stored.row.layout = {}
    asyncio.run(
        layout_job.run(
            fake_job_context(_Ctx({'print_id': str(uuid.UUID(int=5)), 'keep_edited': True}))
        )
    )
    assert seen[-1] is None  # a document that never had a layout has nothing to keep


def test_a_book_the_profile_cannot_fill_is_refused_at_create_before_any_document(
    made: Made,
) -> None:
    made.album_keys = [1, 2, 3]
    made.eligible = {1, 2, 3}
    error = _refused(_body(source={'album_id': ALBUM}, profile_id='prodigi_book'))
    assert (error.status_code, _code(error)) == (422, 'print_too_few_photos')
    assert not made.started
    assert not made.inserted
    made.memory_photos = 3
    assert _code(_refused(_body(profile_id='lulu_interior'))) == 'print_too_few_photos'


def test_a_source_with_just_enough_photos_for_the_profile_is_queued(made: Made) -> None:
    made.memory_photos = 23  # a title page and 23 photo pages reach the 24 of a plain book
    _create(_body(profile_id='lulu_interior'))
    assert len(made.started) == 1
    made.memory_photos = 1  # a collage has no page minimum
    _create(_body(kind='collage', options=KIND_OPTIONS['collage']))
    assert len(made.started) == 2


def test_a_book_photo_carries_its_town_for_the_chapter_page() -> None:
    said = PrintWords(
        'T', None, '', (), {}, {1: PhotoWords('Alfama', 'June 14, 2019'), 2: PhotoWords(None, 'x')}
    )
    assert layout_job.book_photo(_pick(1, caption='The beach'), said, False).place == 'Alfama'
    assert layout_job.book_photo(_pick(2), said, False).place is None
    assert layout_job.book_photo(_pick(3), said, False).place is None
