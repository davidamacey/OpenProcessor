"""Path validation and removal for the filesystem directories a project owns.

Split out of ``delete.py``; every path is checked to sit under a
project-scoped directory before anything is removed.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.services.rejections import rejection


if TYPE_CHECKING:
    from pathlib import Path

    from src.config.projects import ProjectRecord


logger = get_logger(__name__)


def _require_project_scoped_path(path: Path, shared_root: Path, name: str) -> None:
    """m1 / P3F pass-3 m-a: require ``path`` to resolve to
    ``<shared_root>/<name>`` itself, or a proper descendant of it --
    never ``shared_root`` itself (a corrupted/hand-edited registry
    ``resources`` record pointing straight at the multi-project root
    would otherwise let a delete wipe every sibling project's dir), and
    never a sibling project's own ``<shared_root>/<other_slug>`` tree.

    The prior guard (``_rm_dir_guarded``, ``_path_within``) accepted
    ``path == shared_root`` for most of the project's dirs -- only
    ``train_jobs_dir`` got a real per-slug check. This
    is the one guard every dir now goes through, each with its own
    independently-computed ``shared_root`` (never derived from the path
    being checked), and it always raises the plan's ``path_escape``
    code, never ``internal_isolation_error``."""
    project_root = (shared_root / name).resolve()
    try:
        path.resolve().relative_to(project_root)
    except ValueError:
        logger.error('project_delete_path_escape', path=str(path), expected_root=str(project_root))
        raise rejection(500, 'path_escape', f'refusing to delete outside {project_root}') from None


def _project_scoped_dirs(record: ProjectRecord) -> list[tuple[Path, Path, str]]:
    """Every one of the project's own dirs as ``(path, shared root, name)``: the path must
    resolve strictly inside ``shared root / name`` (§4 step 6: "a path outside
    refuses"). The exports folder of a project with a key is in the store: ``(export_root,
    <store>/projects, <key>)``; with a bucket it is the scratch build folder ``(export_root,
    <scratch root>/projects, <key>)``. A new project's dirs are siblings under
    ``OP_PROJECTS_DATA_ROOT`` (exports, class registry, bakeoff eval) or
    under the deployment ``state_dir``/jobs roots (uploads, job dirs,
    autolabel state) -- never under ``default``'s own dirs, which
    :func:`resources_for_new` never nests anything into."""
    from src.config.curation_accessors import base_curation_config
    from src.config.projects import projects_data_root
    from src.config.storage import scratch_root, store_is_bucket, store_local_dir

    base = base_curation_config()
    data_root = projects_data_root()
    state_projects_root = base.state_dir / 'projects'
    store = store_local_dir()
    exports = (record.resources.export_root, data_root, record.slug)
    if record.lock_key is not None:
        if store is not None:
            exports = (record.resources.export_root, store / 'projects', str(record.lock_key))
        elif store_is_bucket():
            # The exports of a bucket are built in the scratch folder; the bucket's own prefix goes
            # through ``forget_derived``. A scratch folder that is not there is not an error.
            exports = (
                record.resources.export_root,
                scratch_root() / 'projects',
                str(record.lock_key),
            )
    slug = record.slug
    return [
        exports,
        (record.resources.class_registry_path.parent, data_root, slug),
        (record.resources.bakeoff_eval_root, data_root, slug),
        (record.resources.project_state_dir, state_projects_root, slug),
        (record.resources.upload_root, state_projects_root, slug),
        (record.resources.bakeoff_results_dir, state_projects_root, slug),
    ]


def _validate_delete_paths(record: ProjectRecord) -> None:
    """P3F pass-3 m-a: validate every one of the project's 8 dirs BEFORE
    any irreversible step runs. The prior ordering ran this check (for
    the 2 dirs it covered) only from inside ``_delete_dirs``, which runs
    after the project's models were unloaded and its originals and
    derived files removed -- a ``path_escape`` raised there left the
    record wedged ``deleting`` forever (every retry hits the same escape
    again) with those steps already done. Called as a preflight in
    :func:`delete_project_finish`, before the drain wait, the model
    unload or any removal."""
    for path, shared_root, name in _project_scoped_dirs(record):
        _require_project_scoped_path(path, shared_root, name)


def _ignore_missing(_function: object, _path: str, error: BaseException) -> None:
    """``shutil.rmtree``'s ``onexc``: what is already gone is what was wanted; anything else is
    raised. https://docs.python.org/3.13/library/shutil.html#shutil.rmtree"""
    if not isinstance(error, FileNotFoundError):
        raise error


async def _delete_dirs(record: ProjectRecord) -> None:
    """Remove every per-project dir. Paths are already validated by
    :func:`_validate_delete_paths` earlier in
    :func:`delete_project_finish`; re-validate here too (cheap, and this
    function has its own unit-test callers) rather than trusting that
    nothing mutated ``record.resources`` in between.

    A folder that cannot be removed refuses the finish (409 ``project_busy``) before any row is
    purged, so the project stays ``deleting`` and a retry after the cause is gone completes."""
    _validate_delete_paths(record)
    for path, _shared_root, _name in _project_scoped_dirs(record):
        try:
            shutil.rmtree(path, onexc=_ignore_missing)
        except OSError as exc:
            logger.error(
                'project_delete_folder_not_removed',
                project=record.slug,
                path=str(path),
                error=str(exc),
            )
            raise rejection(
                409,
                'project_busy',
                f"'{record.slug}' delete could not remove one of the project's folders "
                f'({exc.strerror or exc}); fix the cause on the server, where the log names the '
                'folder, and retry the delete',
                project=record.slug,
            ) from exc
