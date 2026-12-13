"""The released revisions that rebuild ``photo_search`` run the statement v0.7.0 shipped.

Revisions 0022, 0067 and 0068 are released: a database upgraded from nothing must end on the schema the tag
shipped, so each must emit the statement the tag's ``search_copy.rebuild_sql`` built. The writer's current
statement is another function (``rebuild_documents_sql``) and ``0086_copy_text_searchable`` is what moves the
documents to it. The digests are of the text of the tag's helper (SHA-256 of the statement for the named
configuration and scope).
"""

from __future__ import annotations

import hashlib
import importlib
from unittest import mock

import pytest

from src.db.repos import search_copy


#: ``rebuild_sql('@CFG@', scope='@SCOPE@')`` of ``src/db/repos/search_copy.py`` at v0.7.0.
V070_TEMPLATE_SHA256 = '2ce629d25993ffd7950302041f5c62ebce2196ac2869f6dca454e62ff2d9903a'
#: ``rebuild_sql('op_simple')`` at v0.7.0 (revision 0022's upgrade).
V070_PLAIN_SHA256 = '009a18ee3aa329f165d16110f82f3948ecf7ee764d785e2ded06f323f266641b'
#: ``rebuild_sql('op_simple', scope=WHERE_OBJECT_TEXT)`` and the same with ``WHERE_LINE_ON_BOX`` at v0.7.0.
V070_0067_SHA256 = 'efc585cb0955d0517e8dd7a8b9c7e5fb02aa1e425de4b32bafa8d938f6f27a82'
V070_0068_SHA256 = '515a38201e8e9918909385e815be12bbd982dd9f8f93df671aea2ebc8ea90368'


def _sha(statement: str) -> str:
    return hashlib.sha256(statement.encode()).hexdigest()


def _rebuilds(module: object, call: str) -> list[str]:
    with mock.patch.object(module, 'op') as op:
        op.get_bind.return_value.execute.return_value.scalar_one.return_value = True
        getattr(module, call)()
    statements = [c.args[0] for c in op.execute.call_args_list]
    return [s for s in statements if s.startswith('INSERT INTO photo_search')]


def test_the_helper_the_released_revisions_import_is_the_statement_of_v0_7_0() -> None:
    assert _sha(search_copy.rebuild_sql('@CFG@', scope='@SCOPE@')) == V070_TEMPLATE_SHA256


def test_the_released_statement_has_the_plate_weight_and_the_line_rule() -> None:
    sql = search_copy.rebuild_sql('op_simple')
    assert "setweight(to_tsvector('op_simple', coalesce(bx.body, '')), 'C')" in sql
    assert 'AND NOT EXISTS (SELECT 1 FROM items li JOIN box_state b' in sql


def test_the_writers_current_statement_is_another_one() -> None:
    assert search_copy.rebuild_documents_sql('op_simple') != search_copy.rebuild_sql('op_simple')


@pytest.mark.parametrize(
    ('module', 'call', 'digest'),
    [
        ('src.db.migrations.versions.0022_search_unaccent', 'upgrade', V070_PLAIN_SHA256),
        ('src.db.migrations.schema_0067.apply', 'upgrade_all', V070_0067_SHA256),
        ('src.db.migrations.schema_0068.apply', 'upgrade_all', V070_0068_SHA256),
    ],
)
def test_each_released_revision_emits_its_v0_7_0_rebuild(
    module: str, call: str, digest: str
) -> None:
    (statement,) = _rebuilds(importlib.import_module(module), call)
    assert _sha(statement) == digest
