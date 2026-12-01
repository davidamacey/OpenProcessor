"""The print documents a person creates and reads (lane L-PD): the catalogue the create dialog offers, then
the documents themselves. Offline: the statements are answered by small fakes, each test reads one rule."""

from __future__ import annotations

import pytest

from src.domain.print_geometry import load_catalogue
from src.domain.print_words import profile_summary
from src.services.library.prints import documents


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
