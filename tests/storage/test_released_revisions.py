"""A revision an install has applied is never edited in place.

An install that has run a revision never runs it again, so an edit to it reaches fresh databases only and the
install stays behind with no error (``0040_installed_catchup`` repaired three such edits: a column type in
``schema_0010``, two indexes in ``0037``, and ``0038_sharing`` put before an applied ``0039``).
``src/db/migrations/released_revisions.txt`` lists every released revision with the checksum of its file and
of the ``src.db.migrations`` modules it imports (``scripts/db/released_revisions.py``); any change fails here.

The released set is every revision up to and including ``0039_phone_sync`` that an install applied, which
is all of them but ``0038_sharing`` (no install ran it: it reaches them through ``0040_installed_catchup``,
which runs its own create code, so it may still change until an install upgrades to 0040).

How to change the schema instead:

1. Add a new revision after the head (``down_revision`` = the current head) with its own ``schema_00NN``
   package; a helper a released revision imports is not edited either, add a new one beside it.
2. When the first install has applied the new revision, mark it released: append the line that
   ``python3 scripts/db/released_revisions.py <revision>`` prints to ``released_revisions.txt``.

A failure here means a released revision (or a module it imports) changed: undo the edit and move it into a
new revision. Updating a checksum line is only right when the change cannot alter any SQL the revision runs
(a comment or a docstring), and the reviewer checks that claim against the diff.
"""

from __future__ import annotations

import pytest
from alembic.script import ScriptDirectory

from scripts.db import migrate, released_revisions as released


NEVER_APPLIED = frozenset({'0038_sharing'})
"""Ancestors of a released revision that no install ran (see the module docstring)."""


@pytest.fixture(scope='module')
def listed() -> dict[str, str]:
    return released.read_released()


def test_every_released_revision_is_unchanged() -> None:
    changed = released.changed()
    assert not changed, (
        f'released revisions changed in place: {changed}. An install that already ran them '
        'never sees the edit; put the change in a new revision after the head (see this test module).'
    )


def test_the_released_set_holds_every_ancestor_an_install_applied(listed: dict[str, str]) -> None:
    script = ScriptDirectory.from_config(migrate.alembic_config())
    ancestors: set[str] = set()
    for rev in listed:
        ancestors.update(r.revision for r in script.iterate_revisions(rev, 'base'))
    assert ancestors - set(listed) == NEVER_APPLIED
    assert '0039_phone_sync' in listed


def test_the_checksum_covers_the_helpers_a_revision_imports() -> None:
    """The in-place edit 0040 repaired was in ``schema_0010/state.py``, not in a revision file."""
    files = {
        p.relative_to(released.REPO_ROOT).as_posix()
        for p in released.files_of('0010_storage_record')
    }
    assert 'src/db/migrations/schema_0010/state.py' in files
    assert 'src/db/migrations/versions/0010_storage_record.py' in files
    files_0037 = {
        p.relative_to(released.REPO_ROOT).as_posix()
        for p in released.files_of('0037_library_video')
    }
    assert 'src/db/migrations/schema_0037/moment_search.py' in files_0037
