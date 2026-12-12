"""Revision 0057_vector_key_cover (offline): the chain, the frozen statements, and that an upgraded table's key is
the one a new space's table gets (``src/db/vector_ddl.py``)."""

from __future__ import annotations

import importlib

import pytest
from _released_names import revision_named
from _schema_head import HEAD

from src.db import vector_ddl
from src.db.migrations.schema_0057 import changes
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0057_vector_key_cover'
TABLES = [
    vector_ddl.table_name(7, 'item', 'pe_core_l14_336_v1'),
    vector_ddl.table_name(2**31 - 1, 'box', 'a' + 'b' * 40),
    'v3_x_arcface_v1',
]


def test_the_revision_follows_the_playable_attempts_and_the_plate_text_library_follows_it() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0057_vector_key_cover'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0056_playable_attempts'
    following = importlib.import_module(f'src.db.migrations.versions.{revision_named("0058")}')
    assert following.down_revision == module.revision
    assert code_head() == HEAD


@pytest.mark.parametrize('table', TABLES)
def test_the_staging_name_fits_an_identifier_and_differs_per_table(table: str) -> None:
    name = changes.staging_name(table)
    assert name.startswith('kc_')
    assert len(name.encode()) <= changes.MAX_NAME
    assert len({changes.staging_name(t) for t in TABLES}) == len(TABLES)


def test_the_upgrade_builds_the_key_a_new_space_gets_concurrently_and_swaps_it_in() -> None:
    table = TABLES[0]
    create = changes.create_staging(table, covered=True)
    assert create == (
        f'CREATE UNIQUE INDEX CONCURRENTLY {changes.staging_name(table)} '
        f'ON vec.{table} (subject_key) INCLUDE (project_id)'
    )
    new_table = vector_ddl.create_statements(
        7, 'item', 'pe_core_l14_336_v1', 768, app_role='op_app'
    )[0]
    assert 'PRIMARY KEY (subject_key) INCLUDE (project_id)' in new_table
    assert changes.swap_key(table, f'{table}_pkey') == (
        f'ALTER TABLE vec.{table} DROP CONSTRAINT {table}_pkey, '
        f'ADD CONSTRAINT {table}_pkey PRIMARY KEY USING INDEX {changes.staging_name(table)}'
    )
    assert changes.drop_staging(table) == (
        f'DROP INDEX CONCURRENTLY IF EXISTS vec.{changes.staging_name(table)}'
    )


def test_the_downgrade_builds_the_plain_key() -> None:
    sql = changes.create_staging(TABLES[0], covered=False)
    assert sql.endswith('(subject_key)')
    assert 'INCLUDE' not in sql


@pytest.mark.parametrize(
    ('table', 'key'),
    [('items', 'items_pkey'), ('v1_i_abc', 'k; DROP TABLE x'), ('v1_i_abc; DROP TABLE x', 'k')],
)
def test_a_name_the_code_would_not_build_is_refused(table: str, key: str) -> None:
    with pytest.raises(ValueError, match='not a vector table and key'):
        changes.swap_key(table, key)
