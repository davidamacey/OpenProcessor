"""``op_relations_touching``: the relations a set of events supported, read through the GIN index of ``support``.

``bigint[] && bigint[]`` is not ``LEAKPROOF``, so under the forced row-level security of the application role the
planner will not use ``ix_entity_relations_support`` for it (PostgreSQL 18, "Row Security Policies":
https://www.postgresql.org/docs/18/ddl-rowsecurity.html; ``schema_0024/definer_reads.py`` explains the rule and the
shape of the function, which is made from its template). The function reads the index for the bound project and
returns keys only; the caller joins them by primary key, which is leakproof.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0024.definer_reads import FUNCTION_HEAD


NAME: Final = 'op_relations_touching'
SIGNATURE: Final = f'{NAME}(text, bigint[])'
"""``name(argument types)``, as ``REVOKE`` and ``DROP`` name it."""

CREATE_STATEMENT: Final = FUNCTION_HEAD.format(
    name=NAME,
    args='q_relation text, q_events bigint[]',
    returns='TABLE (src_key bigint, dst_key bigint)',
    body=(
        'SELECT r.src_key, r.dst_key FROM public.entity_relations AS r '
        'WHERE r.project_id = v_project AND r.relation = q_relation AND r.support && q_events'
    ),
)

REVOKE_STATEMENT: Final = f'REVOKE ALL ON FUNCTION public.{SIGNATURE} FROM PUBLIC'
DROP_STATEMENT: Final = f'DROP FUNCTION public.{SIGNATURE}'
