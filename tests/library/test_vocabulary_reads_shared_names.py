"""The vocabulary reads borrow the suggestion reads' view rule through public names only."""

from __future__ import annotations

import inspect

from src.db.repos import (
    library_search_reads as search_reads,
    library_vocabulary_reads as vocabulary,
)


def test_the_view_rule_is_public_where_the_vocabulary_reads_borrow_it() -> None:
    for name in ('kept_sql', 'named_rows', 'PERSON_IN_VIEW', 'ALBUM_IN_VIEW', 'PLACE_IN_VIEW'):
        assert hasattr(search_reads, name), name


def test_the_vocabulary_reads_reach_into_no_private_name() -> None:
    source = inspect.getsource(vocabulary)
    assert 'reads._' not in source
