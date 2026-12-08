"""ST-4: keep-last retention for auto-named export directories.

``export_dataset`` (``src/services/curation/export.py``) had no retention at
all -- every export accumulated forever under ``CurationConfig.export_root``.
This module plans (and, best-effort, applies) a keep-last prune that never
touches:

* a **custom-named** export dir (e.g. an operator-supplied ``export_dir=``,
  or an example profile's fixed name) -- only auto-named,
  ``YYYYMMDDTHHMMSSZ``-stamped dirs are ever candidates;
* the folder the ``current`` link (a symlink, or the pointer object of a
  bucket) names;
* any export dir a training run (queued, running or finished) or a queued/
  running bake-off job still references (a "pin").

Folders are named, not resolved: the exports are listed from the store
(``list_folders``, on a folder store or a bucket) and deleted by prefix, and a
pin is a folder name. Planning and applying are separate on purpose:
``plan_export_prune`` is pure (given the names) and cheap to unit-test; only
``apply_export_prune`` deletes.
"""

from __future__ import annotations

import json
import re
from pathlib import PurePath
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from src.clients.s3_client import ObjectStoreError
from src.config.project_context import current_project_id
from src.core.logging import get_logger
from src.db.repos import dataset_exports as exports_repo, training_runs as runs_repo
from src.db.session import sync_project_tx, sync_session_factory
from src.domain.storage_keys import STORE_ROOT
from src.services.curation.export_current import read_current
from src.services.curation.export_support import export_store, exports_key
from src.services.training.bakeoff_pins import active_bakeoff_specs
from src.services.training.lineage import _manifest_export_id


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from src.clients.storage.roots import RootedStore
    from src.config import CurationConfig


logger = get_logger(__name__)

# Auto-named export dirs only (export.py:494's datetime.now(UTC).strftime
# format). A custom-named dir (an operator's --export-dir, an example
# profile's fixed name) never matches this and is never a prune candidate.
EXPORT_DIR_RE = re.compile(r'^\d{8}T\d{6}Z$')


def _folder_name(path: str) -> str:
    """The export folder a recorded path names: its last part. A pin is compared by name, so a
    path of another place that ends in the same name pins that folder too (kept, never lost)."""
    return PurePath(path).name


def _run_export_dirs() -> set[str]:
    with (
        sync_session_factory()() as session,
        sync_project_tx(session, current_project_id()),
    ):
        return runs_repo.export_dirs(session)


def collect_export_pins() -> set[str]:
    """The name of every export folder that must never be pruned.

    Sources (a database error propagates, so a prune never proceeds without its pins):

    * the folder the project's exports ``current`` link names;
    * every export directory a training run of the bound project was queued with or whose
      manifest records as its lineage, read from ``training_runs``;
    * every dataset ``path`` (and the quantize calibration dataset) in the params of an
      active ``bakeoff`` job, read from PostgreSQL.
    """
    pins: set[str] = set()

    current = read_current(export_store(), exports_key('current'))
    if current is not None:
        pins.add(current)

    pins.update(_folder_name(export_dir) for export_dir in _run_export_dirs())

    for spec in active_bakeoff_specs():
        paths = [ds.get('path') for ds in spec.get('datasets') or [] if isinstance(ds, dict)]
        quantize = spec.get('quantize')
        if isinstance(quantize, dict):
            paths.append(quantize.get('calib_dataset'))
        pins.update(_folder_name(path) for path in paths if path)

    return pins


def plan_export_prune(names: Sequence[str], keep_last: int, pins: set[str]) -> list[str]:
    """Auto-named export folders to remove, from the folder ``names`` of the exports folder:
    sorted newest-name-first, skip the first ``keep_last`` and anything pinned. ``keep_last <= 0``
    keeps all (an empty plan). A custom name never matches the auto-name shape."""
    if keep_last <= 0:
        return []
    candidates = sorted((n for n in names if EXPORT_DIR_RE.match(n)), reverse=True)
    return [name for name in candidates[keep_last:] if name not in pins]


def _forget_export(export_id: uuid.UUID) -> None:
    """Delete the ``dataset_exports`` row of a pruned folder; its member rows cascade."""
    with (
        sync_session_factory()() as session,
        sync_project_tx(session, current_project_id()),
    ):
        exports_repo.delete_export(session, export_id)


def _export_id_of(store: RootedStore, name: str) -> uuid.UUID | None:
    """The ``dataset_exports`` row id the folder's manifest names; ``None`` when it names none."""
    try:
        with store.open_read(exports_key(name, 'manifest.json')) as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.warning('export_prune_manifest_unreadable', export=name, error=str(exc))
        return None
    return _manifest_export_id(manifest) if isinstance(manifest, dict) else None


def _folder_bytes(store: RootedStore, name: str) -> int:
    """The bytes of a folder of a local store; 0 with a bucket (the size would cost one request
    per object, and the number is only logged)."""
    if store.remote(STORE_ROOT):
        return 0
    try:
        return sum(store.stat(key).size for key in store.list_prefix(exports_key(name)))
    except OSError:
        return 0


def apply_export_prune(names: Sequence[str]) -> dict[str, int]:
    """Delete each planned folder by prefix and the export row its manifest names (its photo
    list goes with it); log name + size. Never raises -- a per-folder failure is logged and the loop
    continues. A folder with no id in its manifest has no row."""
    store = export_store()
    removed = 0
    removed_bytes = 0
    for name in names:
        export_id = _export_id_of(store, name)
        size = _folder_bytes(store, name)
        try:
            store.delete_prefix(exports_key(name))
        except (OSError, ObjectStoreError) as exc:
            logger.warning('export_prune_failed', export=name, error=str(exc))
            continue
        if export_id is not None:
            try:
                _forget_export(export_id)
            except SQLAlchemyError as exc:
                logger.warning(
                    'export_prune_row_not_deleted', export_id=str(export_id), error=str(exc)
                )
        removed += 1
        removed_bytes += size
        logger.info('export_pruned', export=name, bytes=size)
    return {'removed': removed, 'removed_bytes': removed_bytes}


def prune_exports_after_write(config: CurationConfig) -> None:
    """Synchronous keep-last prune, called after a successful export
    (``GenericYoloExportService.export_dataset``, via ``asyncio.to_thread``).

    Pins come from the bound project's training runs and the active bake-offs in PostgreSQL. A
    no-op when ``export_keep_last <= 0``.
    """
    keep_last = config.export_keep_last
    if keep_last <= 0:
        return
    pins = collect_export_pins()
    plan = plan_export_prune(export_store().list_folders(exports_key()), keep_last, pins)
    if not plan:
        return
    result = apply_export_prune(plan)
    logger.info(
        'export_retention_pruned',
        removed=result['removed'],
        removed_bytes=result['removed_bytes'],
        keep_last=keep_last,
    )


__all__ = [
    'EXPORT_DIR_RE',
    'apply_export_prune',
    'collect_export_pins',
    'plan_export_prune',
    'prune_exports_after_write',
]
