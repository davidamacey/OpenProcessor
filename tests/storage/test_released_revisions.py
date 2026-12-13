"""A revision an install has applied is never edited in place.

An install that has run a revision never runs it again, so an edit to it reaches fresh databases only and the
install stays behind with no error (``0040_installed_catchup`` repaired three such edits: a column type in
``schema_0010``, two indexes in ``0037``, and ``0038_sharing`` put before an applied ``0039``).
``src/db/migrations/released_revisions.txt`` lists every released revision with the checksum of its file and
of the ``src.db.migrations`` modules it imports (``scripts/db/released_revisions.py``); any change fails here.

The released set is the head of the latest published release (``released_revisions.RELEASES``, v0.7.0:
``0070_transcript_link_key``) and every revision before it, no more and no less (``0038_sharing`` reached the first
install through ``0040_installed_catchup``, which runs its own create code). The 0.8.0 branch once reused 0069 and
0070 for its own revisions while v0.7.0 shipped other ones under those numbers, and an install on 0.7.0 could not
upgrade; a released revision is now checked to be in the chain the code's head walks, under its own id.

How to change the schema instead:

1. Add a new revision after the head (``down_revision`` = the current head) with its own ``schema_00NN``
   package; a helper a released revision imports is not edited either, add a new one beside it.
2. When a release ships, mark its revisions released: append the lines that
   ``python3 scripts/db/released_revisions.py <revision> ...`` prints to ``released_revisions.txt``, add the release
   to ``RELEASES`` and copy its schema dump to ``tests/db/released_schemas/<tag>.sql``
   (docs/releases/RELEASE_CHECKLIST.md, step 12).

A failure here means a released revision (or a module it imports) changed: undo the edit and move it into a
new revision. Updating a checksum line is only right when the change cannot alter any SQL the revision runs
(a comment or a docstring), and the reviewer checks that claim against the diff.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from alembic.script import ScriptDirectory

from scripts.db import migrate, released_revisions as released


if TYPE_CHECKING:
    from pathlib import Path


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
    assert ancestors - set(listed) == set()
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


def test_the_released_set_is_the_latest_release_and_its_ancestors(listed: dict[str, str]) -> None:
    """Not a revision short (an install has it and the code may edit it) and not one over (a later revision
    of this branch is still free to change)."""
    script = ScriptDirectory.from_config(migrate.alembic_config())
    release = released.RELEASES[-1]
    shipped = {r.revision for r in script.iterate_revisions(release.head, 'base')}
    assert set(listed) == shipped, release.tag


def test_the_code_head_upgrades_through_every_release_head() -> None:
    """An install records its release's head; the chain from the code's head must pass through that id."""
    script = ScriptDirectory.from_config(migrate.alembic_config())
    (head,) = script.get_heads()
    chain = {r.revision for r in script.iterate_revisions(head, 'base')}
    for release in released.RELEASES:
        assert release.head in chain, release.tag


def test_every_release_head_is_listed_and_its_dump_is_the_one_it_shipped() -> None:
    assert released.release_problems() == []
    for release in released.RELEASES:
        assert release.schema.read_bytes().splitlines()[0].decode() == (
            f'-- alembic revision: {release.head}'
        )


def test_a_wrong_dump_or_an_unlisted_head_is_a_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = released.RELEASES[-1]
    listed = tmp_path / 'released_revisions.txt'
    listed.write_text('0001_control_plane 00\n', encoding='utf-8')
    monkeypatch.setattr(released, 'RELEASED_SCHEMAS', tmp_path)
    (tmp_path / f'{release.tag}.sql').write_bytes(b'-- alembic revision: x\n')
    problems = released.release_problems(listed)
    assert any(f'its head {release.head} is not in' in p for p in problems)
    assert any('is not the dump it shipped' in p for p in problems)
