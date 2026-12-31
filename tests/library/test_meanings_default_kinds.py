"""What the things page lists when no kind is asked: utility things (screenshots, receipts, documents,
whiteboards, slides) are collections a person can open, though they stay out of every created output."""

from __future__ import annotations

from src.schemas.curation.library_meanings import MeaningsQuery
from src.services.library.meanings import browse


def test_the_things_page_lists_themes_settings_and_utilities_by_default() -> None:
    assert browse.DEFAULT_KINDS == ('theme', 'setting', 'utility')


def test_the_query_says_what_is_left_out_means() -> None:
    text = MeaningsQuery.model_fields['kind'].description or ''
    assert all(word in text for word in ('theme', 'setting', 'utility'))
