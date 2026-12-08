"""``RootedStore``: one ``BlobStore`` over every named root, routed by the key's first segment."""

from __future__ import annotations

from typing import TYPE_CHECKING, BinaryIO

from src.clients.storage.base import BlobStat, BlobStore, ReadOnlyRootError
from src.clients.storage.local import LocalFsStore
from src.clients.storage.s3 import S3Store, s3_store
from src.config.storage import PROJECT_STATE_ROOT
from src.domain.storage_keys import (
    INCOMING_ROOT,
    STORE_ROOT,
    is_store_writable,
    make_key,
    parse_key,
)


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from pathlib import Path

    from src.config.storage import S3StoreSettings, StorageRootPaths

# ``store`` is read only except four kinds of derived file (``is_store_writable``).
READ_ONLY_ROOTS = frozenset({'source'})
# Roots that exist only when a setting names a directory or bucket for them: the setting a message points at.
_ROOT_SETTINGS = {
    STORE_ROOT: 'OP_STORAGE_URL (a file:// or s3:// URL)',
    INCOMING_ROOT: 'OP_STORAGE_URL (an s3:// URL: the incoming root exists only with a bucket)',
}
# A project's bake-off results stay where 0.6.0 put them: ``<slug>/bakeoff_jobs/out/<job_id>``.
BAKEOFF_RESULTS_LAYOUT = ('bakeoff_jobs', 'out')
# Uploaded weights live on their own mount, not under the Triton model repository.
PYTORCH_MODELS_PART = 'pytorch_models'
# A project's dataset-import and combine copies: ``source/project_state/<slug>/uploads/...``.
UPLOADS_PART = 'uploads'


class RootNotConfiguredError(RuntimeError):
    """A key named a root that has no directory in this deployment."""


class RootedStore:
    """Keys carry their root (``projects/<slug>/...``); each root is its own ``LocalFsStore``.

    The ``source`` root is a set of folders: ``source/<root name>/<relative path>`` reaches the
    folder of that root name (``source_roots``).
    """

    def __init__(
        self,
        roots: dict[str, Path],
        source_roots: Mapping[str, Path] | None = None,
        s3: S3StoreSettings | None = None,
    ) -> None:
        """``s3`` is the settings of an ``s3://`` store: its ``store`` and ``incoming`` roots are
        then ``S3Store`` objects on one client, and ``roots`` holds no ``store`` folder."""
        self._stores: dict[str, BlobStore] = {
            name: LocalFsStore(p) for name, p in roots.items() if name != PYTORCH_MODELS_PART
        }
        if s3 is not None:
            self._stores[STORE_ROOT] = s3_store(s3)
            self._stores[INCOMING_ROOT] = s3_store(s3, INCOMING_ROOT)
        self._sources: dict[str, BlobStore] = {
            name: LocalFsStore(p) for name, p in (source_roots or {}).items()
        }
        self._pytorch_models: BlobStore | None = (
            LocalFsStore(roots[PYTORCH_MODELS_PART]) if PYTORCH_MODELS_PART in roots else None
        )

    def _route(
        self, key: str, *, write: bool = False, incoming_ok: bool = False
    ) -> tuple[BlobStore, str]:
        """``incoming_ok`` is set only by the two calls the ``incoming`` root allows."""
        parsed = parse_key(key)
        if write and parsed.root in READ_ONLY_ROOTS:
            raise ReadOnlyRootError(f'storage root {parsed.root!r} is read only')
        if write and parsed.root == 'store' and not is_store_writable(parsed.parts):
            msg = f'storage key {key!r} is read only: only exports, training, snapshots and video may be written'
            raise ReadOnlyRootError(msg)
        if not parsed.parts:
            raise ValueError(f'storage key names a root, not an object: {key!r}')
        parts = parsed.parts
        if parsed.root == 'bakeoff_results' and parts:
            parts = (parts[0], *BAKEOFF_RESULTS_LAYOUT, *parts[1:])
        if (
            parsed.root == 'models'
            and self._pytorch_models is not None
            and parts[:1] == (PYTORCH_MODELS_PART,)
            and len(parts) > 1
        ):
            return self._pytorch_models, '/'.join(parts[1:])
        if parsed.root == 'source':
            return self._source_route(key, parts)
        store = self._stores.get(parsed.root)
        if store is None:
            setting = _ROOT_SETTINGS.get(parsed.root, 'its setting')
            msg = f'storage root {parsed.root!r} has no directory here: set {setting}'
            raise RootNotConfiguredError(msg)
        if parsed.root == INCOMING_ROOT and not incoming_ok:
            msg = f'storage root {INCOMING_ROOT!r} allows only list_prefix and delete_prefix'
            raise ReadOnlyRootError(msg)
        return store, '/'.join(parts)

    def _source_route(self, key: str, parts: tuple[str, ...]) -> tuple[BlobStore, str]:
        name, *relative = parts
        store = self._sources.get(name)
        if store is None:
            raise RootNotConfiguredError(f'storage key {key!r} names no source root {name!r} here')
        if not relative:
            raise ValueError(f'storage key names a source root, not an object: {key!r}')
        return store, '/'.join(relative)

    def open_read(self, key: str) -> BinaryIO:
        store, rel = self._route(key)
        return store.open_read(rel)

    def write_atomic(self, key: str, data: bytes) -> None:
        store, rel = self._route(key, write=True)
        store.write_atomic(rel, data)

    def exists(self, key: str) -> bool:
        store, rel = self._route(key)
        return store.exists(rel)

    def stat(self, key: str) -> BlobStat:
        store, rel = self._route(key)
        return store.stat(rel)

    def list_prefix(self, prefix: str) -> list[str]:
        prefix = prefix.removesuffix('/')
        store, rel = self._route(prefix, incoming_ok=True)
        root = parse_key(prefix).root
        found = [k.split('/') for k in store.list_prefix(rel)]
        if root == 'source':
            found = [[parse_key(prefix).parts[0], *k] for k in found]
        elif root == 'bakeoff_results':
            n = len(BAKEOFF_RESULTS_LAYOUT)
            found = [[k[0], *k[n + 1 :]] for k in found]
        elif root == 'models' and store is self._pytorch_models:
            found = [[PYTORCH_MODELS_PART, *k] for k in found]
        return [make_key(root, *k) for k in found]

    def delete_prefix(self, prefix: str) -> int:
        """Remove everything under ``prefix`` (``projects/<slug>/`` takes every area of a project)."""
        prefix = prefix.removesuffix('/')
        store, rel = self._route(prefix, write=True, incoming_ok=True)
        return store.delete_prefix(rel)

    def list_folders(self, prefix: str) -> list[str]:
        """The names of the immediate sub-folders of ``prefix``, on either backend."""
        prefix = prefix.removesuffix('/')
        store, rel = self._route(prefix)
        return store.list_folders(rel)

    def delete_upload(self, key: str, project_slug: str) -> bool:
        """Remove one dataset-import or combine copy of the project being erased: exactly
        ``source/project_state/<project_slug>/uploads/<relative path>``. The one write the read-only
        ``source`` root takes; any other root (``store`` included: an uploaded original goes only
        through the front), another slug, a folder or a ``..`` part is refused. ``False`` when the
        file is already gone."""
        parsed = parse_key(key)
        head = (PROJECT_STATE_ROOT, project_slug, UPLOADS_PART)
        if parsed.root != 'source' or parsed.parts[:3] != head or len(parsed.parts) < 4:
            msg = f'not an upload copy of project {project_slug!r}: {key!r}'
            raise ValueError(msg)
        store, rel = self._source_route(key, parsed.parts)
        path = store.local_path(rel)
        if path.is_dir():
            raise IsADirectoryError(f'an upload copy is one file, not a folder: {key!r}')
        if not path.exists():
            return False
        path.unlink()
        return True

    def local_path_for(self, key: str, *, write: bool = False) -> Path:
        """The local path of ``key`` on the local backend: the one hand-out of a path, for code
        whose tool cannot take a key. ``write=True`` asks for a path to write to and refuses a
        read-only root, as every write does."""
        store, rel = self._route(key, write=write)
        return store.local_path(rel)

    def local_path(self, key: str) -> Path:
        return self.local_path_for(key)

    def reserve_path(self, key: str) -> Path:
        """The path of a writable ``key`` for a tool that writes the file itself, with its folder
        made. Refused like every write: a read-only root, or a ``store`` kind that is not writable."""
        store, rel = self._route(key, write=True)
        return store.reserve_path(rel)

    def commit(self, part_key: str, final_key: str) -> None:
        """Rename a finished file to its final key. Both keys are writable and in the same root, so a
        reader sees the whole file or none."""
        part_store, part_rel = self._route(part_key, write=True)
        final_store, final_rel = self._route(final_key, write=True)
        if part_store is not final_store:
            raise ValueError(f'a commit stays in one root: {part_key!r} -> {final_key!r}')
        part_store.commit(part_rel, final_rel)

    def remote(self, root: str) -> bool:
        """Whether ``root`` is a bucket: its files have no path, only ``reserve_path`` and ``fetch``."""
        return isinstance(self._stores.get(root), S3Store)

    def fetch(self, key: str, dest_file: Path) -> None:
        """Download a bucket object into ``dest_file``, a file under the scratch root. A local root
        hands out a path instead (``local_path``): ask :meth:`remote` first."""
        store, rel = self._route(key)
        if not isinstance(store, S3Store):
            raise ValueError(f'{key!r} is in a local root: use local_path, not fetch')
        store.fetch(rel, dest_file)

    def put_tree(self, local_dir: Path, prefix: str, last: str | None = None) -> int:
        """Upload a finished folder to a bucket under ``prefix`` (a key Python may write, the same
        rule as every write); ``last`` is sent after the rest. A local root is built in place:
        ask :meth:`remote` first."""
        prefix = prefix.removesuffix('/')
        store, rel = self._route(prefix, write=True)
        if not isinstance(store, S3Store):
            raise ValueError(f'{prefix!r} is in a local root: a folder is built in place there')
        return store.put_tree(local_dir, rel, last)

    def fetch_tree(self, prefix: str, dest_dir: Path, skip: Collection[str] = ()) -> int:
        """Download everything under ``prefix`` of a bucket into ``dest_dir``, a folder under the
        scratch root, leaving out the sub-folders named in ``skip``. A local root hands out a path
        instead (``local_path``)."""
        prefix = prefix.removesuffix('/')
        store, rel = self._route(prefix)
        if not isinstance(store, S3Store):
            raise ValueError(f'{prefix!r} is in a local root: use local_path, not fetch_tree')
        return store.fetch_tree(rel, dest_dir, skip)

    def tree_size(self, prefix: str, skip: Collection[str] = ()) -> int:
        """The bytes :meth:`fetch_tree` of ``prefix`` would download, from the bucket's listing."""
        prefix = prefix.removesuffix('/')
        store, rel = self._route(prefix)
        if not isinstance(store, S3Store):
            raise ValueError(f'{prefix!r} is in a local root: nothing is downloaded from it')
        return store.tree_size(rel, skip)

    def delete_project_incoming(self, project_slug: str) -> int:
        """Remove the unfinished direct uploads of the project being erased: exactly
        ``incoming/<project_slug>/`` and nothing else. A slug that is empty or holds ``/``, ``\\`` or
        ``..`` is refused (``ValueError``). A folder store has no ``incoming`` root, so it answers 0.
        Returns how many objects went."""
        make_key(INCOMING_ROOT, project_slug)
        store = self._stores.get(INCOMING_ROOT)
        if store is None:
            return 0
        return store.delete_prefix(project_slug)


def build_rooted_store(paths: StorageRootPaths) -> RootedStore:
    if paths.s3 is not None and paths.store is not None:
        raise ValueError('the store root is a folder or a bucket, not both')
    roots = {
        'projects': paths.projects,
        'models': paths.models,
        'staging': paths.staging,
        'upgrade': paths.upgrade,
        'bakeoff_results': paths.bakeoff_results,
        PYTORCH_MODELS_PART: paths.pytorch_models,
    }
    if paths.store is not None:
        roots[STORE_ROOT] = paths.store
    return RootedStore(roots, paths.source_roots, s3=paths.s3)
