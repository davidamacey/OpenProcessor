"""Revision 0044_place_aliases rendered to SQL with no database: the alias table of the first-level regions."""

from __future__ import annotations

import importlib
import re

from src.db.base import Base


MODULE = 'src.db.migrations.versions.0044_place_aliases'


def test_the_revision_follows_the_place_parents_revision() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0044_place_aliases'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0043_place_parents'


def test_the_table_is_keyed_by_the_folded_name_first_so_the_key_serves_the_lookup() -> None:
    sql = importlib.import_module(MODULE).GEO_PLACE_ALIASES.create_sql()
    assert re.search(
        r'CONSTRAINT pk_geo_place_aliases PRIMARY KEY \(key_name, country_code, admin1_code\)', sql
    ), sql
    for column in ('key_name text NOT NULL', 'country_code char(2) NOT NULL', 'name text NOT NULL'):
        assert column in sql, column
    assert 'REFERENCES' not in sql, (
        'the loader replaces the table whole; a key would refuse its order'
    )


def test_the_model_has_the_same_columns_in_the_same_order() -> None:
    table = Base.metadata.tables['geo_place_aliases']
    assert list(table.columns.keys()) == [
        'key_name', 'country_code', 'admin1_code', 'name', 'source',
    ]  # fmt: skip
    assert [c.name for c in table.primary_key.columns] == [
        'key_name',
        'country_code',
        'admin1_code',
    ]
