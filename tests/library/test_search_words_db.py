"""The word list of the library search on a real PostgreSQL (pending the wave run): a quoted phrase
matches in sequence (``websearch_to_tsquery``: quoted text becomes ``<->``,
https://www.postgresql.org/docs/18/textsearch-controls.html), unquoted words all must be present,
and a word unknown to the copy finds nothing."""

from __future__ import annotations

import pytest
from db._library_people_seed import PeopleWorld, new_people_world

from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_search_reads as reads
from src.db.repos.photo_state import store_photo_states
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


pytestmark = pytest.mark.db


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _titled(w: PeopleWorld, n: int, title: str) -> int:
    key = w.photo(n)
    w.sql(
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('capture_parser', "
        "'words-test', '1', %s) ON CONFLICT DO NOTHING",
        'd' * 64,
    )
    analyser = w.sql("SELECT analyser_id FROM analysers WHERE name = 'words-test'")[0][0]
    w.sql(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, title) '
        "VALUES (%s, %s, %s, 'ok', %s)",
        key, w.project, analyser, title,
    )  # fmt: skip
    w.run(lambda s: store_photo_states(s, w.project, [key]))
    return key


def _found(w: PeopleWorld, words: str) -> list[int]:
    built = query.build(
        LibraryScope(project_id=w.project, location_policy='store'),
        query.ListSpec(LibraryFilterSpec()),
    )
    return w.run(lambda s: reads.ranked_words(s, built.where, built.params, words, limit=10))


def test_a_quoted_phrase_matches_in_sequence_and_plain_words_in_any_order(w: PeopleWorld) -> None:
    in_order = _titled(w, 1, 'a red car on the road')
    apart = _titled(w, 2, 'the car was red')
    assert _found(w, '"red car"') == [in_order]
    assert set(_found(w, 'red car')) == {in_order, apart}
    assert _found(w, '"car red"') == []
    assert _found(w, 'unicorn') == []
