"""The stack and quality filter families and the timeline's defaults for them."""

from __future__ import annotations

import uuid

import pytest

from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query, timeline
from tests._fake_args import fake_arg


PROJECT = uuid.uuid4()
RUN = uuid.uuid4()


def _where(f: LibraryFilterSpec, scope: LibraryScope) -> str:
    return ' AND '.join(query.build(scope, query.ListSpec(f)).where)


def _scope(**kw: object) -> LibraryScope:
    return LibraryScope(project_id=PROJECT, **fake_arg(kw))


def test_a_collapsed_list_keeps_unstacked_photos_and_the_top_of_each_stack() -> None:
    built = query.build(
        _scope(stack_run_id=RUN), query.ListSpec(LibraryFilterSpec(collapse_stacks=True))
    )
    sql = ' AND '.join(built.where)
    assert 'near_dup_members' in sql
    assert "purpose = 'dedup'" in sql
    assert 'WHEN g.auto_top_key IS NOT NULL' in sql
    assert 'COALESCE' not in sql, 'under row-level security a COALESCE probe is a scan'
    assert 'ps.stack_pick_group = g.lineage_id' in sql
    assert RUN in built.params.values()


def test_a_stack_whose_top_is_not_in_the_list_falls_apart_instead_of_vanishing() -> None:
    sql = _where(LibraryFilterSpec(collapse_stacks=True), _scope(stack_run_id=RUN))
    assert 'THEN (s.photo_key = pick.top_key OR NOT pick.shown)' in sql
    for top in ('g.auto_top_key', 'g.representative_id'):
        assert (
            f'(s.photo_key = {top} OR NOT EXISTS (SELECT 1 FROM photo_state ts '
            f'WHERE ts.photo_key = {top} AND'
        ) in sql
    assert 'ts.trashed_at IS NULL AND NOT ts.hidden AND NOT ts.archived' in sql


def test_a_person_pick_beats_the_automatic_top_only_while_it_is_in_the_group() -> None:
    sql = _where(LibraryFilterSpec(collapse_stacks=True), _scope(stack_run_id=RUN))
    assert 'ps.stack_pick_group = g.lineage_id' in sql
    assert 'pm.group_id = g.id' in sql


def test_no_current_run_collapses_nothing() -> None:
    assert 'near_dup' not in _where(LibraryFilterSpec(collapse_stacks=True), _scope())


@pytest.mark.parametrize('value', [None, False])
def test_a_filter_that_does_not_ask_never_collapses(value: bool | None) -> None:
    sql = _where(LibraryFilterSpec(collapse_stacks=value), _scope(stack_run_id=RUN))
    assert 'near_dup' not in sql


def test_low_keeps_photos_below_the_blur_limit_and_ok_the_others() -> None:
    scope = _scope(blur_max=30.0)
    low = query.build(scope, query.ListSpec(LibraryFilterSpec(quality='low')))
    ok = query.build(scope, query.ListSpec(LibraryFilterSpec(quality='ok')))
    low_sql, ok_sql = ' AND '.join(low.where), ' AND '.join(ok.where)
    assert 'photo_signals' in low_sql
    assert '.sharpness <' in low_sql
    assert 30.0 in low.params.values()
    assert 'NOT EXISTS (SELECT 1 FROM photo_signals' in ok_sql
    assert '.sharpness <' in ok_sql


def test_a_quality_filter_without_the_profile_limit_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match='quality'):
        query.build(_scope(), query.ListSpec(LibraryFilterSpec(quality='low')))


def test_the_timeline_collapses_by_default_except_in_the_trash_and_in_an_album() -> None:
    plain = timeline.with_defaults(LibraryFilterSpec(), hide_low_quality=False)
    assert plain.collapse_stacks is True
    assert plain.quality is None
    for f in (
        LibraryFilterSpec(visibility='trash'),
        LibraryFilterSpec(album='a'),
        LibraryFilterSpec(smart_album='s'),
    ):
        assert timeline.with_defaults(f, hide_low_quality=False).collapse_stacks is None


def test_a_person_who_asked_keeps_their_choice() -> None:
    f = LibraryFilterSpec(collapse_stacks=False, quality='low')
    assert timeline.with_defaults(f, hide_low_quality=True) == f


def test_hide_low_quality_makes_the_timeline_show_ok_photos_only() -> None:
    assert timeline.with_defaults(LibraryFilterSpec(), hide_low_quality=True).quality == 'ok'
    trash = LibraryFilterSpec(visibility='trash')
    assert timeline.with_defaults(trash, hide_low_quality=True).quality is None


def test_a_collapsing_timeline_is_counted_from_its_photos_never_from_the_summary() -> None:
    scope = _scope(stack_run_id=RUN)
    plain = query.ListSpec(LibraryFilterSpec())
    defaulted = query.ListSpec(timeline.with_defaults(LibraryFilterSpec(), hide_low_quality=False))
    assert query.summary_vis_of(scope, plain) is not None
    assert query.summary_vis_of(scope, defaulted) is None
    trash = query.ListSpec(
        timeline.with_defaults(LibraryFilterSpec(visibility='trash'), hide_low_quality=False)
    )
    assert query.summary_vis_of(scope, trash) is not None
