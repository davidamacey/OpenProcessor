"""Revision 0055_query_indexes rendered to SQL with no database, and the models against the foreign-key rule.

The planner's use of each index is the plan tests of this lane (pending the wave run); what is checked here is that
the revision builds exactly the planned indexes, concurrently, that the models declare them (``alembic check``
compares the migrated database with the models), and, over the models, that every foreign key is led by an index.
"""

from __future__ import annotations

import importlib
import io
import re

import _db_audit_plan as plan
import _unused_schema_plan as unused
import pytest
from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from sqlalchemy import Column

from scripts.db import migrate
from src.db.base import Base
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0055_query_indexes'
IDENTIFIER_LIMIT = 63  # a longer name is cut by PostgreSQL, and then differs from the model's


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


def _built(sql: str) -> dict[str, str]:
    return dict(re.findall(r'CREATE INDEX CONCURRENTLY (\w+) ON (.*?);', ' '.join(sql.split())))


def test_the_revision_follows_the_vchord_indexes_and_is_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0055_query_indexes'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0054_vchord_indexes'
    # 0056_playable_attempts follows it (0070_transcript_link_key is the head)
    assert code_head() == HEAD
    assert (
        ScriptDirectory.from_config(migrate.alembic_config())
        .get_revision('0056_playable_attempts')
        .down_revision
        == module.revision
    )


def test_the_revision_builds_exactly_the_planned_indexes_concurrently() -> None:
    built = _built(_render('upgrade'))
    assert set(built) == plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES
    assert all(len(name) <= IDENTIFIER_LIMIT for name in built)
    assert 'CREATE INDEX ' not in _render('upgrade').replace('CREATE INDEX CONCURRENTLY', '')


def test_a_nullable_foreign_key_is_a_partial_index_and_a_not_null_one_is_plain() -> None:
    built = _built(_render('upgrade'))
    for table, column, nullable in plan.FOREIGN_KEY_INDEXES:
        name = f'ix_{table}_{column}'
        assert built[name] == f'{table} ({column})' + (
            f' WHERE {column} IS NOT NULL' if nullable else ''
        )
        assert (name in plan.PARTIAL_INDEXES) == nullable


def test_the_partial_flag_is_the_column_nullability_of_the_model() -> None:
    dropped = unused.DROPPED_FOREIGN_KEY_INDEXES | unused.DROPPED_FOREIGN_KEY_INDEXES_0099
    for table, column, nullable in plan.FOREIGN_KEY_INDEXES - dropped:
        assert Base.metadata.tables[table].columns[column].nullable == nullable, (table, column)


def test_the_gauge_index_names_the_open_statuses_the_gauges_read() -> None:
    from src.services.periodic.job_stats import STATUSES

    built = _built(_render('upgrade'))
    assert built['ix_jobs_open'] == (
        'jobs (kind, status) INCLUDE (queued_at) WHERE status IN ('
        + ', '.join(f"'{s}'" for s in STATUSES)
        + ')'
    )


def test_the_downgrade_drops_every_index_and_restores_the_replaced_one() -> None:
    down = ' '.join(_render('downgrade').split())
    dropped = set(re.findall(r'DROP INDEX CONCURRENTLY IF EXISTS (\w+)', down))
    assert dropped >= plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES
    assert (
        'CREATE INDEX CONCURRENTLY ix_photo_capture_project_id ON photo_capture (project_id)'
        in down
    )


def test_the_models_declare_every_planned_index_and_not_the_replaced_one() -> None:
    declared = {i.name for t in Base.metadata.tables.values() for i in t.indexes}
    dropped = unused.DROPPED_INDEXES | unused.DROPPED_INDEXES_0099
    assert declared >= (plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES) - dropped
    assert not (plan.DROPPED_INDEXES | dropped) & declared


def _leading(table) -> set[str]:
    """The columns an index of ``table`` leads with, whole (a partial index counts when it holds every non-null
    row, ``WHERE <column> IS NOT NULL``)."""
    lead = {c.name for c in list(table.primary_key.columns)[:1]}
    for index in table.indexes:
        first = list(index.expressions)[:1]
        if not first or not isinstance(first[0], Column):
            continue
        where = index.dialect_options['postgresql']['where']
        if where is None or re.sub(r'\w+\.', '', str(where)) == f'{first[0].name} IS NOT NULL':
            lead.add(first[0].name)
    for constraint in table.constraints:
        if constraint.__class__.__name__ == 'UniqueConstraint':
            lead.add(next(iter(constraint.columns)).name)
    return lead


@pytest.mark.parametrize('table', sorted(Base.metadata.tables))
def test_every_foreign_key_of_the_models_is_led_by_an_index(table: str) -> None:
    """Deleting a row looks up the rows that reference it by the referencing column: with no index that is a scan
    of the referencing table per deleted row (the audit counted 3,700 scans of ``events`` for 3,626 deleted jobs)."""
    model = Base.metadata.tables[table]
    lead = _leading(model)
    unindexed = sorted(
        (fk.elements[0].parent.name, fk.referred_table.name)
        for fk in model.foreign_key_constraints
        if fk.referred_table.name not in plan.NEVER_DELETED
        and fk.elements[0].parent.name not in lead
    )
    assert unindexed == [], f'{table}: foreign keys with no index leading with the column'
