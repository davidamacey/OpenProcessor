"""``GET {L}/albums`` under the exclusion rules (audit L2, ruled): an album a hide rule names and an
album whose members a hide rule all hides leave the list and its total, as a person with no photo in
view leaves the people list; an empty album stays (it hides nothing). The list still orders by the
stored ``member_count`` (``ix_entity_state_list``): ordering by the count in view would need every
album's count before the first page.

The DB case is ``test_exclusion_surfaces.py::test_an_album_a_rule_names_or_hides_whole_leaves_the_album_list``
(pending the wave run).
"""

from __future__ import annotations

import uuid

from src.db.queries.cover_ready import COVER_READY
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_albums as repo
from src.domain.library_visibility import ActiveRule
from src.services.library.exclusion_filters import view_filter_of


ALBUM = str(uuid.UUID(int=9))


def test_the_view_names_the_albums_a_hide_rule_names() -> None:
    hide = ActiveRule(1, 'album', 'hide', {'album_id': ALBUM}, album_id=ALBUM)
    block = ActiveRule(2, 'album', 'block', {'album_id': str(uuid.UUID(int=8))}, album_id='x')
    scope = LibraryScope(
        project_id=uuid.UUID(int=3), location_policy='store', exclusion_rules=(hide, block)
    )
    assert view_filter_of(scope).hidden_albums == frozenset({ALBUM})


def test_the_page_leaves_out_the_named_albums_and_those_with_no_member_in_view() -> None:
    sql = repo.album_page_sql(after=False, view=('w1', 'w2'), hidden=True)
    inner = sql[: sql.index('LIMIT :limit')]
    assert 'es0.entity_key NOT IN' in inner
    assert 'CAST(:hidden_albums AS uuid[])' in inner
    assert 'es0.member_count = 0 OR EXISTS' in inner
    assert 'w1 AND w2' in inner


def test_with_no_rule_the_page_reads_as_before() -> None:
    sql = repo.album_page_sql(after=True, view=(), hidden=False)
    assert 'NOT IN' not in sql
    # the cover's own poster rule is an EXISTS too; what a view adds is the member-in-view test
    assert 'membership_state vm' not in sql
    assert 'member_count = 0 OR' not in sql
    assert COVER_READY in sql
    assert ':count' in sql


def test_the_total_in_view_counts_what_the_page_lists_to_the_cap() -> None:
    sql = repo.album_total_sql(view=('w1',), hidden=True)
    assert 'es0.member_count = 0 OR EXISTS' in sql
    assert 'NOT IN' in sql
    assert 'LIMIT :cap' in sql
