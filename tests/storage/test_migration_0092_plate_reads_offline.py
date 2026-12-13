"""Revision 0092_plate_search_reads with no database (plan 15 card PV5): four ``SECURITY DEFINER`` readers, each bound to
the transaction's project and schema qualified, made and revoked from ``PUBLIC``, dropped by the downgrade; no table, no
index.

Pending the wave run: ``tests/db/test_plate_reads_isolation.py`` (each function answers its own project's rows only and
refuses with no project bound) and ``tests/db/test_vehicle_analyst_plans.py`` (the index each body reads), on a
PostgreSQL 18.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

from _schema_head import HEAD  # tests/db is put on the path by tests/storage/conftest.py
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.migrations.schema_0092 import definer_reads
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0092_plate_search_reads'
VERSIONS = Path('src/db/migrations/versions')
FUNCTIONS = (
    'op_plate_folds_by_key(text[], integer)',
    'op_video_plate_near_keys(text, integer, integer)',
    'op_video_plate_fragment_keys(text, integer)',
    'op_tracks_in_box(box)',
)


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


@cache
def upgrade_sql() -> str:
    return ' '.join(_render('upgrade').split())


@cache
def downgrade_sql() -> str:
    return ' '.join(_render('downgrade').split())


def test_the_revision_chains_on_0090_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0092_plate_search_reads' == HEAD
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0090_export_template_kind'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD


def test_the_signatures_are_the_types_of_every_function() -> None:
    assert definer_reads.TYPE_SIGNATURES == FUNCTIONS


def test_the_upgrade_makes_each_function_a_definer_of_the_bound_project_and_revokes_public() -> (
    None
):
    up = upgrade_sql()
    for signature in FUNCTIONS:
        name = signature.split('(')[0]
        assert f'CREATE OR REPLACE FUNCTION public.{name}(' in up
    assert up.count('SECURITY DEFINER') == len(FUNCTIONS)
    assert up.count('SET search_path = pg_catalog, pg_temp') == len(FUNCTIONS)
    assert up.count('public.op_bound_project_strict()') == len(FUNCTIONS)
    assert up.count('project_id = v_project') == len(FUNCTIONS)
    revoke = re.search(r'REVOKE ALL ON FUNCTION (.*?) FROM PUBLIC', up)
    assert revoke is not None
    for signature in FUNCTIONS:
        assert f'public.{signature}' in revoke.group(1)


def test_the_bodies_read_what_the_indexes_serve() -> None:
    up = upgrade_sql().replace(
        '%%', '%'
    )  # the offline renderer doubles the percent signs of a text statement
    assert 'txt.lookalike_key(b.text_fold) = ANY(q_keys)' in up  # ix_box_state_text_key
    assert 'r.text_del_keys @> ARRAY[u.del_key]' in up  # ix_video_still_boxes_del_keys
    assert "r.text_key LIKE '%' || q_frag || '%'" in up  # ix_video_still_boxes_key_trgm
    assert 'point(t.best_lon, t.best_lat) <@ q_box' in up  # ix_video_object_tracks_place


def test_the_downgrade_drops_the_functions_and_nothing_else() -> None:
    down = downgrade_sql()
    assert down.startswith('DROP FUNCTION ')
    for signature in FUNCTIONS:
        assert f'public.{signature}' in down
    assert 'INDEX' not in upgrade_sql() + down
