"""The statements of revision ``0027_override_pinned`` (offline; the swap on a server is in the wave run)."""

from __future__ import annotations

import importlib
from unittest import mock

from src.db.models.library_memories import OVERRIDE_DECISIONS


def _revision():
    return importlib.import_module('src.db.migrations.versions.0027_override_pinned')


def _statements(call) -> list[str]:
    with mock.patch.object(_revision(), 'op') as op:
        call()
    return [c.args[0] for c in op.execute.call_args_list]


def test_the_revision_follows_0024_and_the_model_names_pinned() -> None:
    module = _revision()
    assert (module.revision, module.down_revision) == (
        '0027_override_pinned',
        '0026_memories_calendar',
    )
    assert OVERRIDE_DECISIONS == ('added', 'removed', 'pinned')


def test_upgrade_makes_the_decision_check_again_with_pinned() -> None:
    drop, add = _statements(_revision().upgrade)
    assert (
        drop
        == 'ALTER TABLE smart_album_overrides DROP CONSTRAINT ck_smart_album_overrides_decision'
    )
    assert add == (
        'ALTER TABLE smart_album_overrides ADD CONSTRAINT ck_smart_album_overrides_decision '
        "CHECK (decision IN ('added', 'removed', 'pinned'))"
    )


def test_downgrade_restores_the_old_list_not_valid_so_a_pinned_row_stays() -> None:
    _, add = _statements(_revision().downgrade)
    assert add.endswith("CHECK (decision IN ('added', 'removed')) NOT VALID")
