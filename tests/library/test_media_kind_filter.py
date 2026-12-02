"""The media-kind term of the library filter (lane L-VI1c): the videos list and the photos-only list."""

from __future__ import annotations

import uuid

import pytest

from src.db.queries.item_filter.scope import FilterScope
from src.db.queries.library_filter import FAMILIES, PENDING, known_fields
from src.domain.library_filter import LibraryFilterSpec
from src.services.library.query import ListSpec, build


SCOPE = FilterScope(project_id=uuid.uuid4())


def test_the_media_kind_term_is_a_family_of_its_own_and_no_longer_pending() -> None:
    assert FAMILIES['media_kind'].fields == frozenset({'media_kind'})
    assert 'video_kind' not in PENDING
    assert dict(PENDING) == {}
    assert 'media_kind' in known_fields()


@pytest.mark.parametrize('kind', ['video', 'photo'])
def test_a_list_that_sets_the_kind_keeps_one_equality_on_the_state_row(kind: str) -> None:
    built = build(SCOPE, ListSpec(LibraryFilterSpec(media_kind=kind)))
    [term] = [w for w in built.where if 'media_kind' in w]
    assert term == f"s.media_kind = '{kind}'", (
        'a literal, so the partial index of videos can serve it'
    )


def test_a_list_that_leaves_the_kind_unset_has_no_kind_term() -> None:
    built = build(SCOPE, ListSpec(LibraryFilterSpec()))
    assert not [w for w in built.where if 'media_kind' in w]


def test_an_unknown_kind_is_refused_naming_the_field() -> None:
    with pytest.raises(ValueError, match='media_kind'):
        build(SCOPE, ListSpec(LibraryFilterSpec(media_kind='audio')))
