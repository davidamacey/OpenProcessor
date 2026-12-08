"""What revision 0053 changes: autovacuum and analyze storage parameters of the hot multi-tenant tables.

``TUNING`` maps a table to the storage parameters set on it; the upgrade sets them, the downgrade resets them
to the server defaults. Why each value is in the revision file's docstring.
"""

from __future__ import annotations


# Heavily updated by the fold and the review screens: dead tuples pile up in a fraction of a very large table.
_CHURN = {
    'autovacuum_vacuum_scale_factor': 0.02,
    'autovacuum_analyze_scale_factor': 0.01,
}
# Mostly appended, now and then rewritten or erased by person or project.
_APPEND = {
    'autovacuum_vacuum_scale_factor': 0.05,
    'autovacuum_analyze_scale_factor': 0.02,
}

TUNING: dict[str, dict[str, float]] = {
    'photo_state': _CHURN,
    'membership_state': _CHURN,
    'face_state': _CHURN,
    'faces': _APPEND,
    'event_details': _APPEND,
    'entity_state': _APPEND,
    'entity_edges': _APPEND,
    'entity_relations': _APPEND,
}


def set_statements() -> tuple[str, ...]:
    return tuple(
        f'ALTER TABLE {table} SET ({", ".join(f"{k} = {v}" for k, v in params.items())})'
        for table, params in TUNING.items()
    )


def reset_statements() -> tuple[str, ...]:
    return tuple(
        f'ALTER TABLE {table} RESET ({", ".join(params)})' for table, params in TUNING.items()
    )
