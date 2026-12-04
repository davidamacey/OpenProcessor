"""The project purge never deletes a project's audit rows: the log outlives what it audits."""

from __future__ import annotations

from src.services.projects.delete import ForeignKey, plan_purge


def test_a_table_with_a_project_id_is_in_the_plan_unless_it_is_kept_by_design() -> None:
    plan = dict(plan_purge([], ['photos', 'audit_events']))
    assert set(plan) == {'photos'}


def test_audit_events_is_kept_even_when_a_foreign_key_would_make_it_owned() -> None:
    fk = ForeignKey('audit_events', 'projects', 'c', ('project_id',), ('id',))
    plan = [t for t, _ in plan_purge([fk], ['audit_events'])]
    assert 'audit_events' not in plan
