"""Revision 0086_copy_text_searchable (SQL checked with no database).

Pending the wave run: ``tests/db/test_migration_0086.py`` on a PostgreSQL 18 with a seeded library.
"""

from __future__ import annotations

import importlib

import pytest

from src.db.migrations.schema_0067 import apply as weight
from src.db.migrations.schema_0068 import apply as lines
from src.db.migrations.schema_0086 import apply


MODULE = importlib.import_module('src.db.migrations.versions.0086_copy_text_searchable')

# the scopes as revisions 0067 and 0068 released them (the literals of the code at the base of plan 15b)
RELEASED_OBJECT_TEXT = (
    'WHERE EXISTS (SELECT 1 FROM items xi JOIN box_state xb ON xb.item_key = xi.item_key '
    'WHERE xi.photo_key = p.photo_key AND xb.text IS NOT NULL)'
)
RELEASED_LINE_ON_BOX = (
    'WHERE EXISTS (SELECT 1 FROM text_lines tl WHERE tl.photo_key = p.photo_key AND tl.item_key IS NULL '
    'AND EXISTS (SELECT 1 FROM items li JOIN box_state b ON b.item_key = li.item_key '
    'WHERE li.photo_key = tl.photo_key AND greatest(0, least(tl.box_norm[3], b.bbox[3]) - '
    'greatest(tl.box_norm[1], b.bbox[1])) * greatest(0, least(tl.box_norm[4], b.bbox[4]) - '
    'greatest(tl.box_norm[2], b.bbox[2])) >= 0.5 * (tl.box_norm[3] - tl.box_norm[1]) * '
    '(tl.box_norm[4] - tl.box_norm[2]) AND (tl.box_norm[3] - tl.box_norm[1]) * '
    '(tl.box_norm[4] - tl.box_norm[2]) > 0))'
)


@pytest.fixture
def executed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    log: list[str] = []
    monkeypatch.setattr(apply.op, 'execute', log.append)
    monkeypatch.setattr(weight.op, 'execute', log.append)
    return log


def test_the_revision_follows_0085() -> None:
    assert MODULE.revision == '0086_copy_text_searchable'
    assert MODULE.down_revision == '0085_culling_faces_and_focus'


def test_the_moved_scopes_equal_their_released_text() -> None:
    assert weight.WHERE_OBJECT_TEXT == RELEASED_OBJECT_TEXT
    assert lines.WHERE_LINE_ON_BOX == RELEASED_LINE_ON_BOX


def test_the_rebuild_scope_is_the_union_of_the_two_released_scopes() -> None:
    assert (
        f'WHERE ({RELEASED_OBJECT_TEXT.removeprefix("WHERE ")}) '
        f'OR ({RELEASED_LINE_ON_BOX.removeprefix("WHERE ")})'
    ) == apply.REBUILD_SCOPE


def test_the_upgrade_undoes_the_function_steps_of_0067_then_rebuilds_the_union(
    executed: list[str],
) -> None:
    apply.upgrade_all()
    assert executed[0].startswith('SET LOCAL lock_timeout')
    functions = executed[1:-1]
    assert 'DROP FUNCTION IF EXISTS public.op_photos_matching(tsquery, boolean)' in functions
    assert any('FUNCTION public.op_photos_matching(q_query tsquery)' in s for s in functions)
    assert 'DROP FUNCTION IF EXISTS public.op_search_doc(tsvector, boolean)' in functions
    rebuild = executed[-1]
    assert rebuild.startswith('INSERT INTO photo_search')
    assert apply.REBUILD_SCOPE in rebuild
    assert 'setweight(' not in rebuild


def test_the_downgrade_restores_the_two_argument_function_without_a_rebuild(
    executed: list[str],
) -> None:
    apply.downgrade_all()
    joined = '\n'.join(executed)
    assert 'public.op_photos_matching(q_query tsquery, q_plates boolean)' in joined
    assert 'op_search_query' in joined
    assert 'DROP FUNCTION IF EXISTS public.op_photos_matching(tsquery)' in executed
    assert not any(s.startswith('INSERT INTO photo_search') for s in executed)
