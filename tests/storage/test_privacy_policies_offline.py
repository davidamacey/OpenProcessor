"""The privacy row's write statement names every display action (offline).

A ``PUT`` replaces the whole row, so the compare-and-set carries the six actions with the mode and the retention;
a write that left them out would keep an older action, and one that defaulted them would reset a person's blur to
``show``. The plans against PostgreSQL are in ``tests/db/test_plate_text_policy_db.py``.
"""

from __future__ import annotations

import uuid

from sqlalchemy.dialects import postgresql

from src.db.repos.privacy_policies import update_statement
from src.domain.privacy_display import ACTION_COLUMNS, PrivacyValues


def _compiled(actions: PrivacyValues) -> dict[str, object]:
    statement = update_statement(
        uuid.UUID(int=1),
        plate_mode='raw',
        raw_retention_days=30,
        actions=actions,
        expected_revision=2,
        by='test',
    )
    return dict(statement.compile(dialect=postgresql.dialect()).params)


def test_the_compare_and_set_writes_all_six_actions() -> None:
    actions = PrivacyValues(face_in_app='blur', plate_shares='hide', plate_exports='blur')
    params = _compiled(actions)
    for column in ACTION_COLUMNS.values():
        assert params[column] == getattr(actions, column), column
    assert params['face_shares'] == 'show'
