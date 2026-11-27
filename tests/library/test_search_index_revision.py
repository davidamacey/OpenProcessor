"""The statements of revision ``0023_search_project_gin`` (offline; the swap on a server is in the wave run)."""

from __future__ import annotations

import importlib
from unittest import mock


def _revision():
    return importlib.import_module('src.db.migrations.versions.0023_search_project_gin')


def test_upgrade_builds_the_project_led_index_aside_drops_the_old_one_and_renames() -> None:
    module = _revision()
    with (
        mock.patch.object(module, 'op') as op,
        mock.patch.object(module, 'build_index') as build,
        mock.patch.object(module, 'drop_index') as drop,
    ):
        module.upgrade()
    name, create = build.call_args.args
    assert name == 'ix_photo_search_doc_swap'
    assert create == (
        'CREATE INDEX CONCURRENTLY ix_photo_search_doc_swap ON photo_search USING gin (project_id, doc)'
    )
    drop.assert_called_once_with('ix_photo_search_doc')
    op.execute.assert_called_once_with(
        'ALTER INDEX ix_photo_search_doc_swap RENAME TO ix_photo_search_doc'
    )


def test_downgrade_restores_the_plain_index_the_same_way() -> None:
    module = _revision()
    with (
        mock.patch.object(module, 'op'),
        mock.patch.object(module, 'build_index') as build,
        mock.patch.object(module, 'drop_index'),
    ):
        module.downgrade()
    assert build.call_args.args[1].endswith('USING gin (doc)')
