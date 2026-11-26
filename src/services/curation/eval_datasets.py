"""Evaluation datasets for the model comparison (bake-off): discovery, ids, identity.

Two sources:

* ``export`` -- every real directory (not a symlink) at depth 1 or 2 under
  ``CurationConfig.export_root`` that holds ``manifest.json``, ``data.yaml``
  and a non-empty ``labels/test/``. Depth 2 covers single-class exports at
  ``<export_root>/<profile_name>/<timestamp>/``. ``is_current`` is true when
  the ``current`` symlink at that level points at it.
* ``external`` -- a frozen third-party set: a directory with
  ``TEST_FROZEN.json`` under ``CurationConfig.bakeoff_eval_root/{curated,public,sample}``.

Ids are ``export:<path relative to export_root>`` and
``external:<group>/<name>``. :func:`resolve_dataset_id` refuses anything that
does not resolve inside its root.

With a folder store everything the comparison relies on is computed from the files (class counts,
test-split identity and content hashes), not trusted from manifest counts;
only ``dataset_sha`` / ``exported_at`` / ``unlabeled_items_on_exported_images``
come from the export manifest. Results are cached per directory, keyed by the
test labels', the manifest's, ``data.yaml``'s and the test image directory's mtimes.
Registry class names are resolved per response, not cached.

With a bucket an export is listed and resolved from its manifest object alone: the counts are the
``eval_summary`` block both exporters wrote at export time (a bucket export without it is skipped
with a warning), and nothing is downloaded. The record's ``store_key`` names the export for the
evaluator, which downloads it into its own scratch folder.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.curation.bakeoff.class_map import read_export_id_map, read_names
from scripts.curation.bakeoff.freeze import LOCK_NAME, test_sha as freeze_test_sha
from src.config import get_curation_config
from src.config.storage import store_is_bucket
from src.core.logging import get_logger
from src.services.curation.export_datasets import (
    MULTI_CLASS_DATASET_KIND,
    SINGLE_CLASS_DATASET_KIND,
    ExportVersion,
    current_export_name,
    iter_export_versions,
    read_manifest,
)
from src.services.curation.export_manifest import export_label_stems
from src.services.curation.export_support import export_path, exports_key, frozen_test_sha_of
from src.services.curation.export_test_split import (
    SplitTally,
    label_files_of_test,
    parse_eval_summary,
    tally_test_split,
)


logger = get_logger(__name__)


def export_root() -> Path:
    """The bound project's export root."""
    return Path(get_curation_config().export_root)


def external_root() -> Path:
    """The bound project's external eval-dataset root."""
    return Path(get_curation_config().bakeoff_eval_root)


EXTERNAL_GROUPS: tuple[str, ...] = ('curated', 'public', 'sample')

DATASET_ID_RE = re.compile(r'^(export|external):[A-Za-z0-9_.\-]+(/[A-Za-z0-9_.\-]+)?$')


class UnknownDatasetError(ValueError):
    """A dataset id that is malformed, escapes its root, or names no eval dataset."""


@dataclass(frozen=True)
class EvalClassCount:
    eval_class_id: int
    name: str
    registry_class_id: int | None
    n_objects: int
    n_images: int


@dataclass(frozen=True)
class EvalDatasetRecord:
    """One eval dataset with everything computed from its files."""

    id: str
    source: str  # 'export' | 'external'
    group: str | None
    name: str
    path: Path
    is_current: bool
    dataset_kind: str  # 'multi_class' | 'single_class' | 'external'
    class_names: dict[int, str]
    export_id_map: dict[int, int]
    classes: tuple[EvalClassCount, ...]
    n_images: int
    n_objects: int
    n_background_images: int
    frozen_test_sha: str | None
    test_label_sha: str | None
    sha_source: str  # 'manifest' | 'computed'
    dataset_sha: str | None = None
    exported_at: str | None = None
    unlabeled_items_on_exported_images: int | None = None
    frozen_ok: bool | None = None
    store_key: str | None = None  # an export of a bucket: its key; the evaluator downloads it

    @property
    def present_class_ids(self) -> list[int]:
        return [c.eval_class_id for c in self.classes]

    @property
    def dir_name(self) -> str:
        """Per-dataset output dir name in a job: ``:`` and ``/`` become ``__``."""
        return self.id.replace(':', '__').replace('/', '__')

    def to_wire(self, registry_names: dict[int, str]) -> dict[str, Any]:
        """The wire form; ``registry_names`` is the live registry id -> name, looked up by id so a
        registry rename shows here and the cached record never holds a stale name."""
        return {
            'id': self.id,
            'source': self.source,
            'group': self.group,
            'name': self.name,
            'path': str(self.path),
            'is_current': self.is_current,
            'dataset_kind': self.dataset_kind,
            'nc': len(self.class_names),
            'classes': [
                {
                    **c.__dict__,
                    'registry_class_name': registry_names.get(c.registry_class_id)
                    if c.registry_class_id is not None
                    else None,
                }
                for c in self.classes
            ],
            'n_images': self.n_images,
            'n_objects': self.n_objects,
            'n_background_images': self.n_background_images,
            'frozen_test_sha': self.frozen_test_sha,
            'test_label_sha': self.test_label_sha,
            'sha_source': self.sha_source,
            'dataset_sha': self.dataset_sha,
            'exported_at': self.exported_at,
            'unlabeled_items_on_exported_images': self.unlabeled_items_on_exported_images,
            'frozen_ok': self.frozen_ok,
        }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _has_test_labels(d: Path) -> bool:
    labels = d / 'labels' / 'test'
    return labels.is_dir() and any(labels.rglob('*.txt'))


def _is_export_dir(d: Path) -> bool:
    return (
        d.is_dir()
        and not d.is_symlink()
        and (d / 'manifest.json').is_file()
        and (d / 'data.yaml').is_file()
        and _has_test_labels(d)
    )


def _is_current(level: Path, d: Path) -> bool:
    cur = level / 'current'
    return cur.is_symlink() and cur.resolve() == d.resolve()


def _mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def _cache_key(d: Path, lock: Path) -> tuple[Any, ...]:
    """Directory + newest label mtime + manifest/lock, ``data.yaml`` and test-image dir mtimes.

    The newest label-file mtime is included (not only the dir mtime, which a
    content edit does not change) so an edited test label invalidates the
    cached content hash instead of serving a stale ``test_label_sha``.
    """
    labels = d / 'labels' / 'test'
    files = label_files_of_test(d)
    newest = max((f.stat().st_mtime_ns for f in files), default=0)
    lock_mtime = lock.stat().st_mtime_ns if lock.is_file() else 0
    return (
        str(d.resolve()),
        labels.stat().st_mtime_ns,
        newest,
        len(files),
        lock_mtime,
        _mtime_ns(d / 'data.yaml'),
        _mtime_ns(d / 'images' / 'test'),
    )


def _class_counts(
    names: dict[int, str], export_id_map: dict[int, int], tally: SplitTally
) -> tuple[EvalClassCount, ...]:
    registry_of = {e: r for r, e in export_id_map.items()}
    return tuple(
        EvalClassCount(
            eval_class_id=cid,
            name=names.get(cid, str(cid)),
            registry_class_id=registry_of.get(cid),
            n_objects=tally.objects[cid],
            n_images=tally.images_per_class[cid],
        )
        for cid in sorted(tally.objects)
        if tally.objects[cid] > 0
    )


_CACHE: dict[tuple[Any, ...], EvalDatasetRecord] = {}


def clear_cache() -> None:
    _CACHE.clear()


def _build(
    d: Path,
    *,
    dataset_id: str,
    source: str,
    group: str | None,
    is_current: bool,
) -> EvalDatasetRecord:
    lock = d / ('manifest.json' if source == 'export' else LOCK_NAME)
    key = (_cache_key(d, lock), dataset_id, is_current)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    meta = _read_json(lock)
    names = read_names(d / 'data.yaml')
    export_id_map = read_export_id_map(d)
    tally = tally_test_split(d)

    current_label_sha = freeze_test_sha(d)[0]
    if source == 'export':
        recorded_label_sha = meta.get('test_label_sha')
        frozen_test_sha = meta.get('frozen_test_sha') or frozen_test_sha_of(d)
        kind = 'single_class' if meta.get('dataset_kind') == 'single_class' else 'multi_class'
        frozen_ok = None
    else:
        # freeze.py wrote the content hash under the legacy key in an earlier version.
        recorded_label_sha = meta.get('test_label_sha') or meta.get('frozen_test_sha')
        frozen_test_sha = frozen_test_sha_of(d)
        kind = 'external'
        frozen_ok = bool(recorded_label_sha) and recorded_label_sha == current_label_sha
    record = EvalDatasetRecord(
        id=dataset_id,
        source=source,
        group=group,
        name=d.name,
        path=d,
        is_current=is_current,
        dataset_kind=kind,
        class_names=names,
        export_id_map=export_id_map,
        classes=_class_counts(names, export_id_map, tally),
        n_images=tally.n_images,
        n_objects=sum(tally.objects.values()),
        n_background_images=tally.n_background,
        frozen_test_sha=frozen_test_sha or None,
        test_label_sha=recorded_label_sha or current_label_sha,
        sha_source='manifest' if recorded_label_sha else 'computed',
        dataset_sha=meta.get('dataset_sha') if source == 'export' else None,
        exported_at=meta.get('exported_at') if source == 'export' else None,
        unlabeled_items_on_exported_images=(
            meta.get('unlabeled_items_on_exported_images') if source == 'export' else None
        ),
        frozen_ok=frozen_ok,
    )
    _CACHE[key] = record
    return record


def _bucket_record(version: ExportVersion) -> EvalDatasetRecord | None:
    """The record of an export of a bucket, from its manifest alone (no label file is opened).

    ``None`` for an export that cannot be an eval dataset: no test images, or a manifest that
    lacks what the comparison needs (an export made before the manifest carried ``eval_summary``
    is skipped with a warning, never guessed at).
    """
    meta = version.meta
    parts = (
        (version.name,) if version.profile_name is None else (version.profile_name, version.name)
    )
    rel = '/'.join(parts)
    summary = parse_eval_summary(meta)
    if summary is None or not meta.get('test_label_sha'):
        logger.warning('eval_dataset_skip_no_summary', export=rel)
        return None
    if not summary.tally.n_images:
        return None
    return EvalDatasetRecord(
        id=f'export:{rel}',
        source='export',
        group=None,
        name=version.name,
        path=export_path(exports_key(*parts)),
        is_current=version.is_current,
        dataset_kind='single_class'
        if meta.get('dataset_kind') == 'single_class'
        else 'multi_class',
        class_names=summary.class_names,
        export_id_map=summary.export_id_map,
        classes=_class_counts(summary.class_names, summary.export_id_map, summary.tally),
        n_images=summary.tally.n_images,
        n_objects=sum(summary.tally.objects.values()),
        n_background_images=summary.tally.n_background,
        frozen_test_sha=meta.get('frozen_test_sha') or None,
        test_label_sha=meta['test_label_sha'],
        sha_source='manifest',
        dataset_sha=meta.get('dataset_sha'),
        exported_at=meta.get('exported_at'),
        unlabeled_items_on_exported_images=meta.get('unlabeled_items_on_exported_images'),
        store_key=exports_key(*parts),
    )


def _bucket_export(rel: str) -> EvalDatasetRecord | None:
    """The record of the export ``rel`` (``<name>`` or ``<profile>/<name>``) of a bucket: one
    manifest read."""
    parts = rel.split('/')
    meta = read_manifest(export_path(exports_key(*parts)))
    if meta is None:
        return None
    profile = parts[0] if len(parts) == 2 else None
    return _bucket_record(
        ExportVersion(
            SINGLE_CLASS_DATASET_KIND if profile else MULTI_CLASS_DATASET_KIND,
            profile,
            parts[-1],
            meta,
            current_export_name(profile) == parts[-1],
        )
    )


def _export_record(root: Path, d: Path, level: Path) -> EvalDatasetRecord:
    rel = d.relative_to(root).as_posix()
    return _build(
        d, dataset_id=f'export:{rel}', source='export', group=None, is_current=_is_current(level, d)
    )


def _iter_export_dirs(root: Path) -> list[tuple[Path, Path]]:
    """``(export_dir, level_dir)`` for real export dirs at depth 1 or 2."""
    out: list[tuple[Path, Path]] = []
    if not root.is_dir():
        return out
    for child in sorted(root.iterdir()):
        if child.is_symlink() or not child.is_dir():
            continue
        if _is_export_dir(child):
            out.append((child, root))
            continue
        out.extend((g, child) for g in sorted(child.iterdir()) if _is_export_dir(g))
    return out


def _is_external_dir(d: Path, root: Path) -> bool:
    return (
        d.is_dir()
        and (d / LOCK_NAME).is_file()
        and d.resolve().is_relative_to(root.resolve())
        and _has_test_labels(d)
    )


def list_eval_datasets(source: str | None = None) -> list[EvalDatasetRecord]:
    """Every eval dataset; exports newest ``exported_at`` first, then external by id."""
    exports: list[EvalDatasetRecord] = []
    external: list[EvalDatasetRecord] = []
    if source in (None, 'export'):
        if store_is_bucket():
            exports = [r for v in iter_export_versions() if (r := _bucket_record(v)) is not None]
        else:
            root = export_root()
            exports = [_export_record(root, d, level) for d, level in _iter_export_dirs(root)]
        exports.sort(key=lambda r: r.id)
        exports.sort(key=lambda r: r.exported_at or '', reverse=True)
    if source in (None, 'external'):
        root = external_root()
        for group in EXTERNAL_GROUPS:
            gdir = root / group
            if not gdir.is_dir():
                continue
            external.extend(
                _build(
                    d,
                    dataset_id=f'external:{group}/{d.name}',
                    source='external',
                    group=group,
                    is_current=False,
                )
                for d in sorted(gdir.iterdir())
                if _is_external_dir(d, root)
            )
        external.sort(key=lambda r: r.id)
    return exports + external


def resolve_dataset_id(dataset_id: str) -> EvalDatasetRecord:
    """The record for an ``export:`` / ``external:`` id; :class:`UnknownDatasetError` otherwise."""
    if not DATASET_ID_RE.fullmatch(dataset_id):
        raise UnknownDatasetError(f'invalid dataset id {dataset_id!r}')
    source, rel = dataset_id.split(':', 1)
    if source == 'export' and store_is_bucket():
        record = _bucket_export(rel)
        if record is None:
            raise UnknownDatasetError(f'unknown eval dataset {dataset_id!r}')
        return record
    root = export_root() if source == 'export' else external_root()
    candidate = root / rel
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise UnknownDatasetError(f'dataset id {dataset_id!r} is outside its root')
    if source == 'export':
        if not _is_export_dir(candidate) or any(p.is_symlink() for p in _parents(candidate, root)):
            raise UnknownDatasetError(f'unknown eval dataset {dataset_id!r}')
        return _export_record(root, candidate, candidate.parent)
    group = rel.split('/', 1)[0]
    if '/' not in rel or group not in EXTERNAL_GROUPS or not _is_external_dir(candidate, root):
        raise UnknownDatasetError(f'unknown eval dataset {dataset_id!r}')
    return _build(
        candidate, dataset_id=dataset_id, source='external', group=group, is_current=False
    )


def _parents(d: Path, root: Path) -> list[Path]:
    """``d`` and its ancestors below ``root``."""
    out: list[Path] = []
    while d not in (root, d.parent):
        out.append(d)
        d = d.parent
    return out


def _test_stems(dataset: EvalDatasetRecord) -> set[str]:
    """The label stems of the test split: of an export through the store (a bucket's listing), of an
    external set from its folder."""
    if dataset.source == 'export':
        return export_label_stems(dataset.path, 'test')
    return {f.stem for f in label_files_of_test(dataset.path)}


def train_test_overlap(train_export_dir: Path, dataset: EvalDatasetRecord) -> dict[str, Any]:
    """Eval test images whose stem is also in the training export's train/val labels.

    A leakage warning, never a block. ``fraction`` is over the eval
    split's images.
    """
    train_stems: set[str] = set()
    for split in ('train', 'val'):
        train_stems |= export_label_stems(Path(train_export_dir), split)
    n = len(train_stems & _test_stems(dataset))
    return {'n_images': n, 'fraction': (n / dataset.n_images) if dataset.n_images else 0.0}


__all__ = [
    'DATASET_ID_RE',
    'EvalClassCount',
    'EvalDatasetRecord',
    'UnknownDatasetError',
    'clear_cache',
    'export_root',
    'external_root',
    'list_eval_datasets',
    'resolve_dataset_id',
    'train_test_overlap',
]
