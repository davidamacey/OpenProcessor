"""Text a person types that a library request stores: PostgreSQL ``text`` and ``jsonb`` hold no NUL character, so a
request model refuses one (a 422) before it reaches the database (a 500)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from src.schemas.curation.library_browse import AlbumCreate
from src.schemas.curation.library_curate import PlaceSubject
from src.schemas.curation.library_metadata import KeywordsRequest
from src.schemas.curation.library_people import PersonPatch
from src.schemas.curation.library_tidy import ImportItem
from src.schemas.curation.wire_base import sample


@pytest.mark.parametrize(
    ('model', 'fields'),
    [
        (KeywordsRequest, {'add': ['Travel/Por\x00tugal']}),
        (KeywordsRequest, {'remove': ['a\x00']}),
        (AlbumCreate, {'title': 'a\x00b'}),
        (AlbumCreate, {'description': 'a\x00b'}),
        (PersonPatch, {'name': 'Ann\x00'}),
        (PlaceSubject, {'locality': 'Por\x00to'}),
    ],
    ids=['keyword_add', 'keyword_remove', 'album_title', 'album_text', 'person', 'place'],
)
def test_a_library_request_with_a_nul_in_a_text_is_refused(
    model: type[BaseModel], fields: dict[str, Any]
) -> None:
    model.model_validate(sample(model))
    with pytest.raises(ValidationError, match='NUL character'):
        model.model_validate(sample(model) | fields)


@pytest.mark.parametrize(
    'fields',
    [
        {'taken_local': '0001-01-01T00:00:00', 'offset_minutes': 120},
        {'taken_local': '9999-12-31T23:00:00', 'offset_minutes': -120},
        {'taken_utc': '0001-01-01T00:00:00Z'},
    ],
    ids=['first_year', 'last_year', 'first_instant'],
)
def test_an_imported_time_at_the_end_of_the_date_range_is_refused(fields: dict[str, Any]) -> None:
    """No offset can be applied to it: folding the claim overflowed."""
    plain = sample(ImportItem) | {'taken_utc': None, 'taken_local': None, 'offset_minutes': None}
    ImportItem.model_validate(plain | {'taken_local': '1601-01-01T00:00:00'})
    with pytest.raises(ValidationError, match='end of the date range'):
        ImportItem.model_validate(plain | fields)
