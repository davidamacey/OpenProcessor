"""The frozen literals and statements of revision 0073 (the revision file only calls :mod:`apply`).

The names, the old and new parameters of the library's plate reading analyser and the SQL are written out here
and never imported from the live code, whose values may change again: a released revision must keep doing what
it did. Every statement binds the names (``:old``, ``:new``), so one text serves both directions.

What the revision moves, and why each is a stored model name that a decision reads:

* ``analysers.name``: the identity of what ran, which the ledger rows point at. The library's reading analyser
  hashes the reader's name into ``config_sha256`` (``readers.line``), so its hash is rewritten as well, or every
  stored plate would be read again. The plate box analyser's parameters hold no model name, so only its ``name``
  column changes and nothing is searched again.
* ``region_boxes.detector`` and ``box_state.detector``: which detector made a box (a per-photo range each).
* ``sum_box.detector`` and ``sum_deltas.detector``: the summaries are written by the application
  (``src/domain/tallies.py``), never by a trigger on the box tables, so a moved box needs its own count moved.
* ``model_suppression_settings.model_name``: a person's suppression change for the plate detector survives.
* ``serving_reports.model``: the report of a running server; a row the new name already holds replaces the old.
* ``config_revisions.body``: every JSON string value equal to a name (an ingest profile, a region profile).

Stored text that merely quotes a name in a finished record (``region_text_runs.params``, ``jobs.result``) is left.
"""

from __future__ import annotations

from typing import Any, Final


RENAMED: Final = (
    ('identity_text_detector', 'plate_detector'),
    ('identity_text_reader', 'plate_reader'),
)

OLD_READ_SHA: Final = '319a75911e2ca8c79a6ce8ad86430e90726c3c0435be07d50a6a40b9aa15639a'
NEW_READ_SHA: Final = '2f4039fbfc1fa87beb6067f2a7cf2b58ee4ffccba9942441a0fe1e322bee81ef'
READ_KIND: Final = 'identity_text_read'

# The hash is SHA-256 of the canonical JSON (sorted keys, no spaces, ASCII) of ``read_params(
# LIBRARY_PLATE_PROFILE, line_reader_installed=True)``; the parameters themselves are pinned in
# ``tests/storage/test_plate_model_names_offline.py``.

ANALYSER_NAMES = 'UPDATE analysers SET name = :new WHERE name = :old'
ANALYSER_READ_HASH = (
    'UPDATE analysers SET config_sha256 = :new_sha WHERE kind = :kind AND config_sha256 = :old_sha'
)
# A row of the new name left by an earlier run is kept.
SETTINGS = (
    'UPDATE model_suppression_settings SET model_name = :new WHERE model_name = :old '
    'AND NOT EXISTS (SELECT 1 FROM model_suppression_settings WHERE model_name = :new)'
)
SERVING_UPDATE = (
    'UPDATE serving_reports s SET model = :new WHERE s.model = :old AND NOT EXISTS '
    '(SELECT 1 FROM serving_reports x WHERE x.server = s.server AND x.model = :new AND x.version = s.version)'
)
SERVING_DELETE = 'DELETE FROM serving_reports WHERE model = :old'
SUM_BOX = (
    'WITH moved AS (DELETE FROM sum_box WHERE detector = :old RETURNING project_id, state, n) '
    'INSERT INTO sum_box (project_id, detector, state, n) SELECT project_id, :new, state, n FROM moved '
    'ON CONFLICT (project_id, detector, state) DO UPDATE SET n = sum_box.n + EXCLUDED.n'
)
SUM_DELTAS = 'UPDATE sum_deltas SET detector = :new WHERE detector = :old'

# (table, statement) moved in ranges of ``item_key``: ``:lo`` and ``:hi`` bound the key.
RANGED: Final = (
    (
        'region_boxes',
        'UPDATE region_boxes SET detector = :new WHERE detector = :old AND item_key BETWEEN :lo AND :hi',
    ),
    (
        'box_state',
        'UPDATE box_state SET detector = :new WHERE detector = :old AND item_key BETWEEN :lo AND :hi',
    ),
)
RANGE_BOUNDS = 'SELECT min(item_key), max(item_key) FROM {table} WHERE detector = :old'

CONFIG_SELECT = (
    'SELECT config_id, revision, body FROM config_revisions '
    'WHERE body::text LIKE :like_detector OR body::text LIKE :like_reader'
)
CONFIG_UPDATE = (
    'UPDATE config_revisions SET body = CAST(:body AS jsonb), body_sha256 = :sha '
    'WHERE config_id = :config_id AND revision = :revision'
)


def rename_values(body: Any, pairs: tuple[tuple[str, str], ...]) -> Any | None:
    """``body`` with every JSON string value that equals an old name replaced; ``None`` when nothing was.

    Keys and strings that merely contain a name are not touched."""
    mapping = dict(pairs)
    changed = False

    def walk(node: Any) -> Any:
        nonlocal changed
        if isinstance(node, str):
            if node in mapping:
                changed = True
                return mapping[node]
            return node
        if isinstance(node, list):
            return [walk(item) for item in node]
        if isinstance(node, dict):
            return {key: walk(value) for key, value in node.items()}
        return node

    renamed = walk(body)
    return renamed if changed else None
