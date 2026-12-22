"""What an engine build leaves in the model cache (``--cache-dir``), shared by installs and reinstalls.

- ``prepared/<model>/<key>/`` (:class:`PreparedCache`): the cut and proved graph of a model and the FP16 graphs
  baked from it. The export, the cut, the identity proof and the AutoCast reference run cost minutes, every
  precision of a model needs the same cut graph, and none of them depends on the engine that follows.
- ``engines/<model>/<version>/<key>/<engine key>/`` (:func:`cached_engine`, :func:`copy_engine`): each built
  engine, under the ``<key>`` of the prepared graph it was built from. That key holds what ``engine_key``'s key
  leaves out: the recipe's text, the graph's input side and ``mean`` / ``std``, and the installed libraries.

Nothing here is trusted for being there: a graph and a plan must be the bytes their records name, and an engine
must pass ``engine_key.check_engine`` for what is asked of it now.

Docs read: ``export/onnx_cache.py`` (a stamp written last and removed before a rebuild) and ``engine_key.py``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import logging
import shutil
import tempfile
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx_cache

from src.utils.atomic_write import atomic_write_json
from src.utils.http_download import sha256_file
from trt import engine_folders as folders, engine_key as ek
from trt.backend import BuildError
from trt.onnx_cut import CutTensor, Prepared


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

    from weights import common

logger = logging.getLogger(__name__)

PREPARED_DIR = 'prepared'
ENGINES_DIR = 'engines'
PREPARED_JSON = 'prepared.json'


def libraries_digest() -> str:
    """Every installed distribution by name, version and, for one installed from a repository or a path, where from
    (``direct_url.json``): any of them may change the bytes of a graph or of an engine."""
    installed = {
        (str(d.metadata['Name']).lower(), d.version, d.read_text('direct_url.json') or '')
        for d in importlib.metadata.distributions()
    }
    return hashlib.sha256(ek.canonical_json(sorted(installed)).encode()).hexdigest()


def _cache_key(fields: dict[str, Any]) -> str:
    """``fields`` with the text of ``export/*.py`` and the versions of the ONNX writers (``onnx_cache``)."""
    return onnx_cache.build_key((), ek.canonical_json(fields))[: ek.KEY_LENGTH]


def prepared_key(
    family: str,
    opt_shapes: Sequence[tuple[int, int]],
    manifest: common.ModelManifest,
    *,
    tool: str,
    weights_tool: str,
    libraries: str,
) -> str:
    """The folder name of a prepared graph and of the engines built from it: everything a family's ``prepare``
    reads or runs.

    ``tool`` digests ``export/trt`` (the family's recipe), ``weights_tool`` ``export/weights`` (the loaders and
    the NumPy forwards of the identity proof) and ``libraries`` the installed distributions. Of ``model.json`` all but ``verification`` counts: its measured errors
    need not repeat from one conversion of the same weights to the next, and nothing of the graph follows from them.
    """
    return _cache_key(
        {
            'family': family,
            'opt_shapes': opt_shapes,
            'source_sha256': manifest.source.sha256,
            'model': manifest.model_dump(mode='json', exclude={'verification'}),
            'tool': tool,
            'weights_tool': weights_tool,
            'libraries': libraries,
        }
    )


class PreparedCache:
    """``<root>/<model>/<key>/``: ``prepared.json`` (the attributes of :class:`Prepared`, naming the graph),
    ``cut-<sha>.onnx`` and one ``fp16-<key>.onnx`` per bake.

    Both records are written through ``onnx_cache.reuse_or_build``, and a graph is named by what it holds, so two
    builders sharing the cache never read a mix. ``fresh`` (``--rebuild``) drops an entry the first time this run
    asks for it, and keeps the engine cache unread too.
    """

    def __init__(self, root: Path, *, fresh: bool = False) -> None:
        self.root = root
        self.fresh = fresh
        self._made: set[Path] = set()

    @cached_property
    def libraries(self) -> str:
        """:func:`libraries_digest`, taken once a run."""
        return libraries_digest()

    def get(
        self, model: str, key: str, source: ModuleType, make: Callable[[Path], Prepared]
    ) -> tuple[Path, Prepared]:
        """The entry folder and its prepared graph; ``make(work)`` prepares it on a miss."""
        folder = self.root / model / key
        record = folder / PREPARED_JSON
        broken = record.is_file() and _read_prepared(folder, source) is None
        if broken or (self.fresh and folder not in self._made):
            shutil.rmtree(folder, ignore_errors=True)
        onnx_cache.reuse_or_build(record, lambda: _write_prepared(folder, make), params=key)
        self._made.add(folder)
        prepared = _read_prepared(folder, source)
        if prepared is None:
            raise BuildError(f'{model}: the prepared graph in {folder} cannot be read back')
        return folder, prepared


def baked_graph(entry: Path, fields: dict[str, Any], *, bake: Callable[[Path], None]) -> Path:
    """The FP16 graph of the entry ``entry`` for ``fields`` (the cut graph, the calibration photos, the AutoCast
    setting and the card's compute capability); ``bake(path)`` writes it on a miss. The recipe and the libraries
    are in the entry's own key."""
    key = _cache_key(fields)
    target = entry / f'fp16-{key}.onnx'

    def write() -> None:
        work = Path(tempfile.mkdtemp(dir=entry, prefix=folders.scratch_prefix()))
        try:
            bake(work / target.name)
            (work / target.name).replace(target)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    return onnx_cache.reuse_or_build(target, write, params=key)


def _write_prepared(folder: Path, make: Callable[[Path], Prepared]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    folders.drop_dead_scratch(folder)
    work = Path(tempfile.mkdtemp(dir=folder, prefix=folders.scratch_prefix()))
    try:
        prepared = make(work)
        graph = f'cut-{prepared.onnx_sha256[: ek.KEY_LENGTH]}.onnx'
        prepared.onnx_path.replace(folder / graph)
        atomic_write_json(
            folder / PREPARED_JSON,
            {
                'graph': graph,
                'input_name': prepared.input_name,
                'cut': [dataclasses.asdict(c) for c in prepared.cut],
                'onnx_sha256': prepared.onnx_sha256,
                'size': prepared.size,
                'mean': prepared.mean,
                'std': prepared.std,
                'calibrate': prepared.calibrate.__name__ if prepared.calibrate else None,
            },
            default=None,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _read_prepared(folder: Path, source: ModuleType) -> Prepared | None:
    """The :class:`Prepared` of the entry ``folder``, or ``None`` when it is absent or not whole."""
    try:
        raw = json.loads((folder / PREPARED_JSON).read_text(encoding='utf-8'))
        graph = folder / raw['graph']
        if sha256_file(graph) != raw['onnx_sha256']:
            return None
        cut = tuple(
            CutTensor(
                **{
                    **c,
                    'shape': tuple(c['shape']),
                    'levels': tuple(c['levels']),
                    'sources': tuple(c['sources']),
                }
            )
            for c in raw['cut']
        )
        return Prepared(
            graph,
            raw['input_name'],
            cut,
            raw['onnx_sha256'],
            raw['size'],
            None if raw['mean'] is None else tuple(raw['mean']),
            None if raw['std'] is None else tuple(raw['std']),
            getattr(source, raw['calibrate']) if raw['calibrate'] else None,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def cached_engine(
    entries: Path, want: ek.Expected, onnx_sha256: str, *, opt_batch: int, optimization_level: int
) -> Path | None:
    """The engine of ``entries`` (engine folders of one prepared graph) that may serve ``want``: the newest
    whose ``engine.json`` verdict is current for this cut graph, tuned for ``opt_batch``. ``model.json``'s own hash
    is not held against it: all of ``model.json`` but its verification is in the prepared key.

    An entry that is not whole (``corrupt`` or ``missing``) is removed. A ``stale`` one is another card's,
    TensorRT's or setting's engine and stays.
    """
    exact = dataclasses.replace(want, onnx_sha256=onnx_sha256)
    found: list[tuple[str, str, Path]] = []
    folders.drop_dead_scratch(entries)
    for folder in sorted(entries.iterdir()) if entries.is_dir() else []:
        if folder.name.startswith('.'):
            continue
        try:
            engine = _check_cached(folder, exact)
        except ek.EngineRefusalError as refusal:
            if refusal.status != 'stale':
                logger.warning('removing the cached engine %s: %s', folder, refusal)
                folders.remove(folder)
            continue
        if engine.build.optimization_level == optimization_level and all(
            p.opt == opt_batch for p in engine.profiles
        ):
            found.append((engine.built_at, folder.name, folder))
    return max(found)[2] if found else None


def _check_cached(folder: Path, want: ek.Expected) -> ek.EngineJson:
    try:
        return ek.check_engine(folder, want)
    except ek.EngineRefusalError as refusal:
        if refusal.field != 'model_json_sha256':
            raise
        return ek.check_engine(folder, dataclasses.replace(want, model_json_sha256=refusal.found))


def copy_engine(engine: Path, trt_dir: Path, model_json_sha256: str) -> Path:
    """``engine`` (a whole engine folder) copied to ``trt_dir`` under its key, recording ``model_json_sha256``.

    Raises:
        engine_key.EngineRefusalError: The record is not readable, or the plan copied is not the one it names.
        OSError: A file could not be read or written.
    """
    trt_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=trt_dir, prefix=folders.scratch_prefix()))
    try:
        record = ek.read_engine_json(engine).model_copy(
            update={'model_json_sha256': model_json_sha256}
        )
        shutil.copyfile(engine / ek.ENGINE_PLAN, work / ek.ENGINE_PLAN)
        copied = sha256_file(work / ek.ENGINE_PLAN)
        if copied != record.plan_sha256:
            raise ek.EngineRefusalError('corrupt', 'plan_sha256', record.plan_sha256, copied)
        (work / ek.ENGINE_JSON).write_text(ek.render(record), encoding='utf-8')
        return folders.place(work, trt_dir, engine.name)
    finally:
        shutil.rmtree(work, ignore_errors=True)
