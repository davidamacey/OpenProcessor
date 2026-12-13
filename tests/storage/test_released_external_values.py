"""A released revision that reads a value from outside the migrations package reads the value the release shipped.

The checksum of ``released_revisions.txt`` covers the revision file and the ``src.db.migrations`` modules it imports,
not a list or a constant it imports from ``src.db.models``, ``src.domain`` or ``src.config``. An edit to such a list
changes what the revision builds on a fresh database while an install that ran it keeps the old schema (v0.8.0 grew
six closed lists that revisions 0004, 0019 and 0031 built from the live code; a later revision of the chapter widens each
check again, so the installs end equal, but the fresh build of the release's head no longer equals the release's dump).

``released_external_values.json`` holds ``[module, name, digest]`` rows: the first eight hex digits of the SHA-256 of ``repr(value)`` of every plain constant the released revisions
import from outside the package, as the v0.7.0 tag held it. A change fails here, and the fix is to write the list as a
literal in the revision's own package (``schema_0034/changes.py``'s ``*_0034`` lists do this) and drop the pin, then
widen the live list in a NEW revision after the head.

Out of scope: functions and modules (code, not a value: ``rebuild_sql``, ``body_sha256``, ``phone_marks``, ``access``,
``size_counters``); ``src/db/sql/txt_search.sql``, which revision 0011 reads at run time (the file gained
``txt.lookalike_key``, which revision 0081 creates again, so the end states are equal).
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
from pathlib import Path

from scripts.db import released_revisions as released


PINS_FILE = Path(__file__).with_name('released_external_values.json')
DIGEST_LENGTH = 8
"""Eight hex digits tell a changed list from an unchanged one; a longer digest next to a name with ``KEY`` in it is
reported by gitleaks as an API key."""
OUTSIDE = ('src.', 'scripts.')
INSIDE = 'src.db.migrations'

# The constants a released revision still reads live whose value has changed since v0.7.0. Each entry goes when the
# revision that reads it carries the literal (the owner decided on 13 Dec 2026 to freeze them in the released
# revisions); a value that drifts and is not listed fails, and so does an entry that no longer drifts.
KNOWN_DRIFT: frozenset[str] = frozenset(
    {
        'src.db.models.analysis:ANALYSER_KINDS',
        'src.db.models.claims:ERASURE_SUBJECT_KINDS',
        'src.db.models.config:CONFIG_KINDS',
        'src.db.models.config:PROJECT_STATE_KEYS',
        'src.db.models.embeddings:SPACE_TARGETS',
        'src.db.models.near_dup:STACK_REASONS',
        'src.db.models.ops:PURGE_KINDS',
        'src.db.roles:TEXT_FUNCTIONS',
    }
)


def _imports_from_outside() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    paths = {p for revision in released.read_released() for p in released.files_of(revision)}
    for path in paths:
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.level == 0
                and node.module.startswith(OUTSIDE)
                and not node.module.startswith(INSIDE)
            ):
                found.update((node.module, alias.name) for alias in node.names)
    return found


def _value_digest(module: str, name: str) -> str | None:
    """The digest of the constant's repr, or ``None`` for a function, class or module (code, not a value)."""
    target = importlib.import_module(module)
    if not hasattr(target, name):
        return None
    value = getattr(target, name)
    if inspect.isroutine(value) or inspect.isclass(value) or inspect.ismodule(value):
        return None
    return hashlib.sha256(repr(value).encode()).hexdigest()[:DIGEST_LENGTH]


def test_the_values_a_released_revision_imports_are_the_ones_the_release_shipped() -> None:
    pins = {
        f'{module}:{name}': digest
        for module, name, digest in json.loads(PINS_FILE.read_text(encoding='utf-8'))
    }
    values = {
        f'{module}:{name}': digest
        for module, name in _imports_from_outside()
        if (digest := _value_digest(module, name)) is not None
    }
    unpinned = sorted(set(values) - set(pins))
    assert not unpinned, (
        f"a released revision imports {unpinned}: write the value as a literal in the revision's own package"
    )
    stale = sorted(set(pins) - set(values))
    assert not stale, f'no released revision imports {stale} any more: remove the pin'
    drifted = {key for key, digest in values.items() if digest != pins[key]}
    assert drifted == KNOWN_DRIFT, (
        f'drifted since v0.7.0: {sorted(drifted - KNOWN_DRIFT)}; '
        f'frozen already, remove from KNOWN_DRIFT: {sorted(KNOWN_DRIFT - drifted)}. '
        'Freeze the list as a literal in the revision and widen the live one in a new revision.'
    )
