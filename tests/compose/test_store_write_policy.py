"""Every job kind that writes the durable store runs on a worker that mounts the store read-write.

A kind that writes under ``store/projects/<n>/derived/...`` and is consumed by a worker whose mount is
read-only fails every run with ``OSError: [Errno 30] Read-only file system`` (the print export did, on the
library worker). The kinds come from the code, not from a hand list:

* ``JobKind.writes_store`` is the declaration, next to the queue;
* a scan of each kind's handler (its module and the first-party modules it imports directly) finds the
  calls that write through the rooted store (``reserve_path``, ``write_atomic``, ``delete_prefix``,
  ``put_tree``, ``local_path_for(write=True)``): a kind found writing must declare ``writes_store`` or be
  listed in ``PROJECTS_ROOT_WRITERS`` (they write the ``projects`` root, ``./data``, not the store).

The queue-to-service map is read from each service's ``celery ... -Q`` command, like
``test_consumers_after_b2.py``; the store mount from the compose file. No Docker runs.
"""

from __future__ import annotations

import ast
from functools import cache
from typing import TYPE_CHECKING, Any

import pytest
from _scan import parsed

from compose._helpers import REPO_ROOT, _services
from compose.test_consumers_after_b2 import consumers
from compose.test_store_volume import STORE_VOLUME, mounts
from src.config.job_kinds import KINDS


if TYPE_CHECKING:
    from pathlib import Path


WRITE_CALLS = frozenset({'reserve_path', 'write_atomic', 'delete_prefix', 'put_tree'})
# Kinds that write through the rooted store but into the `projects` root (OP_PROJECTS_DATA_ROOT, the
# `./data` mount every worker that runs them has read-write), never into `store/`.
PROJECTS_ROOT_WRITERS = {
    'library_render': 'the mp4 of a render: `projects/<slug>/library/renders`',
    'library_render_sweep': 'deletes those render files',
    'library_music_analyse': 'the beats file next to an uploaded track: `projects/<slug>/library/music`',
}
# Kinds that write the store without the rooted store (restic puts the files back).
OTHER_STORE_WRITERS = {'backup_restore': 'restic restore into /data/store (the backup worker)'}
TASKS = REPO_ROOT / 'src' / 'tasks'


def _module_file(module: str) -> Path | None:
    base = REPO_ROOT.joinpath(*module.split('.'))
    for candidate in (base / '__init__.py', base.with_suffix('.py')):
        if candidate.exists():
            return candidate
    return None


@cache
def _facts(module: str) -> tuple[frozenset[str], frozenset[str]]:
    """The first-party modules ``module`` imports (anywhere in the file) and the write calls it makes."""
    path = _module_file(module)
    if path is None:
        return frozenset(), frozenset()
    imports: set[str] = set()
    writes: set[str] = set()
    for node in ast.walk(parsed(path)):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('src'):
            imports.add(node.module)
            imports.update(f'{node.module}.{alias.name}' for alias in node.names)
        elif isinstance(node, ast.Attribute) and node.attr in WRITE_CALLS:
            writes.add(node.attr)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'local_path_for'
            and any(k.arg == 'write' for k in node.keywords)
        ):
            writes.add('local_path_for(write=True)')
    return frozenset(imports), frozenset(writes)


@cache
def _handlers() -> dict[str, str]:
    """Kind name to the module of its handler, for the ``register_job('kind', module.func)`` calls."""
    found: dict[str, str] = {}
    for path in TASKS.glob('*.py'):
        tree = parsed(path)
        names = {
            alias.asname or alias.name: f'{node.module}.{alias.name}'
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
            for alias in node.names
        }
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and getattr(node.func, 'id', None) == 'register_job'
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[1], ast.Attribute)
                and isinstance(node.args[1].value, ast.Name)
                and node.args[1].value.id in names
            ):
                continue
            found[str(node.args[0].value)] = names[node.args[1].value.id]
    return found


def _writes(kind: str) -> set[str]:
    module = _handlers()[kind]
    modules = {module} | {
        i for i in _facts(module)[0] if _module_file(i) and not i.startswith('src.clients.storage')
    }
    return {call for m in modules for call in _facts(m)[1]}


def _store_is_writable(service: dict[str, Any]) -> bool:
    mount = mounts(service).get('/data/store')
    return bool(
        mount
        and mount['source'] == STORE_VOLUME
        and not mount['read_only']
        and mount['subpath'] is None
    )


WRITING_KINDS = sorted(name for name, kind in KINDS.items() if kind.writes_store)


def test_the_kinds_that_write_the_store_are_declared() -> None:
    assert {'library_print_export', 'library_print_sweep', 'library_zip'} <= set(WRITING_KINDS)
    assert set(OTHER_STORE_WRITERS) <= set(WRITING_KINDS)
    # A project delete removes the export folders and `current` link the front's erasure leaves
    # behind, with `shutil.rmtree`, which the call scan below does not see.
    assert 'project_delete' in WRITING_KINDS


@pytest.mark.parametrize('kind', WRITING_KINDS)
def test_every_consumer_of_a_store_writing_kind_mounts_the_store_read_write(kind: str) -> None:
    queue = KINDS[kind].queue
    services = _services()
    serving = sorted(consumers(services).get(queue, ()))
    assert serving, f'no service consumes queue {queue!r} of {kind}'
    read_only = [name for name in serving if not _store_is_writable(services[name])]
    assert not read_only, (
        f'{kind} writes the store on queue {queue!r}, but {read_only} mount /data/store read-only '
        'or through a subpath: every run fails with Errno 30'
    )


@pytest.mark.parametrize('kind', sorted(k for k in KINDS if k in _handlers() and _writes(k)))
def test_a_kind_that_writes_through_the_rooted_store_declares_where(kind: str) -> None:
    writes = _writes(kind)
    assert KINDS[kind].writes_store or kind in PROJECTS_ROOT_WRITERS, (
        f'{kind} calls {sorted(writes)}: set writes_store=True on its JobKind (it writes the store), or '
        'list it in PROJECTS_ROOT_WRITERS with the folder it writes'
    )


def test_the_projects_root_writers_do_not_declare_the_store() -> None:
    assert all(not KINDS[k].writes_store for k in PROJECTS_ROOT_WRITERS)
