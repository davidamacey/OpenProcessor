"""The folder tree and the folder filter (lane L-FT): the offline tier and the database tier."""

from __future__ import annotations

import uuid

import pytest

from src.db.queries.item_filter.scope import FilterScope
from src.db.queries.library_filter import FAMILIES, PENDING, folders, known_fields
from src.domain.library_filter import FILTER_FIELDS, LibraryFilterSpec
from src.services.library.query import ListSpec, build


SCOPE = FilterScope(project_id=uuid.uuid4())


@pytest.mark.parametrize(
    ('prefix', 'end'),
    [
        ('a/', 'a0'),
        ('source/nas/Trips/', 'source/nas/Trips0'),
        ('Zoë', 'Zoì'),
        ('x\ud7ff', 'x\ue000'),
        ('x\U0010ffff', 'y'),
    ],
)
def test_prefix_end_is_the_next_string_in_code_point_order(prefix: str, end: str) -> None:
    assert folders.prefix_end(prefix) == end


@pytest.mark.parametrize('prefix', ['', '\U0010ffff'])
def test_a_prefix_with_no_upper_bound_is_refused(prefix: str) -> None:
    with pytest.raises(ValueError, match='folder'):
        folders.prefix_end(prefix)


def test_the_folder_is_a_family_of_its_own_and_no_longer_pending() -> None:
    assert FAMILIES['folders'].fields == frozenset({'folder'})
    assert 'folders' not in PENDING
    assert 'folder' in known_fields()
    assert 'folder_prefix' not in FILTER_FIELDS


def test_a_list_that_sets_folder_builds_one_range_in_byte_order_over_the_projects_photos() -> None:
    built = build(SCOPE, ListSpec(LibraryFilterSpec(folder='source/nas/Trips/')))
    [term] = [w for w in built.where if 'storage_key' in w]
    assert term.startswith('s.photo_key IN (SELECT p.photo_key FROM photos p WHERE p.project_id = ')
    assert 'p.storage_key COLLATE "C" >= ' in term
    assert 'p.storage_key COLLATE "C" < ' in term
    assert 's.project_id' not in term, 'a correlated subquery cannot be a semi-join'
    values = list(built.params.values())
    assert 'source/nas/Trips/' in values
    assert 'source/nas/Trips0' in values
    assert values.count(SCOPE.project_id) == 2


def test_the_old_folder_term_of_the_media_family_is_gone() -> None:
    from src.db.queries.library_filter import media

    assert frozenset({'serial_suffix'}) == media.FIELDS
    assert not hasattr(media, 'prefix_end')


def test_an_empty_folder_is_a_400_not_the_whole_library() -> None:
    with pytest.raises(ValueError, match='folder'):
        build(SCOPE, ListSpec(LibraryFilterSpec(folder='')))
