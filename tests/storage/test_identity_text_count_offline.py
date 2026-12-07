"""Revision 0059_identity_text_count rendered to SQL with no database (lane c-purgeoff): the one definer function
that counts the box-text copy for the purge, its place in the role list and in the file that holds its body. What
only a server can answer is in ``tests/db/test_identity_text_count_plans.py`` (pending the wave run)."""

from __future__ import annotations

import importlib
import io
import re

from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db import roles
from src.db.migrations.schema_0011 import txt_search
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0059_identity_text_count'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_the_identity_text_library_and_the_head_is_later() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0059_identity_text_count'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0058_identity_text_library'
    following = importlib.import_module('src.db.migrations.versions.0060_triton_model_residency')
    assert following.down_revision == module.revision
    assert code_head() == HEAD


def test_the_upgrade_makes_the_function_as_the_owner_of_the_copies_and_revokes_public() -> None:
    up = _render('upgrade')
    assert up.startswith('SET ROLE op_text_owner')
    assert (
        'CREATE OR REPLACE FUNCTION txt.box_text_count(q_item_keys bigint[], q_cap integer)' in up
    )
    assert 'SECURITY DEFINER' in up
    assert 'txt.box_text_count(bigint[], integer)' in up.split('REVOKE ALL ON FUNCTION', 1)[1]
    assert up.rstrip(' ;').endswith('RESET ROLE')


def test_the_upgrade_makes_no_other_function() -> None:
    created = re.findall(r'CREATE OR REPLACE FUNCTION (txt\.\w+)', _render('upgrade'))
    assert created == ['txt.box_text_count']


def test_the_downgrade_drops_only_that_function() -> None:
    down = _render('downgrade')
    assert down == (
        'SET ROLE op_text_owner; DROP FUNCTION IF EXISTS txt.box_text_count(bigint[], integer); RESET ROLE;'
    )


def test_the_function_is_in_the_role_list_and_in_the_file() -> None:
    assert 'box_text_count(bigint[], integer)' in roles.TEXT_FUNCTIONS
    names = [
        m.group(1)
        for s in txt_search.statements('functions')
        if (m := re.match(r'CREATE OR REPLACE FUNCTION txt\.(\w+)\(', s))
    ]
    assert 'box_text_count' in names


def test_the_body_reads_only_the_bound_projects_rows_and_is_bounded() -> None:
    body = next(
        s
        for s in txt_search.statements('functions')
        if s.startswith('CREATE OR REPLACE FUNCTION txt.box_text_count(')
    )
    assert 'public.op_bound_project_strict()' in body
    assert 't.project_id = v_project' in body
    assert 'LIMIT q_cap' in body
    assert 'STABLE' in body
    assert 'plan_cache_mode = force_custom_plan' in body


def test_the_revisions_that_change_the_copy_revoke_only_the_functions_they_make() -> None:
    """0058 runs on an install that has not got ``box_text_count`` yet (0059 makes it): a revoke naming it fails."""
    from src.db.migrations.schema_0058 import apply as apply_0058

    def revoked(statements: list[str]) -> set[str]:
        return {
            m.group(1)
            for s in statements
            if (m := re.search(r'REVOKE ALL ON FUNCTION txt\.(\w+)\(', s))
        }

    assert revoked(apply_0058._changed_functions()) == {
        'deletion_keys',
        'near_folds',
        'put_box_text',
    }
    assert revoked(_render('upgrade').split(';')) == {'box_text_count'}
