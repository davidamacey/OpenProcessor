#!/usr/bin/env python3
"""Whether the export code still cuts each shipped detector into the graph its installed engine was built from.

An engine records the SHA-256 of the cut graph it was built from (``onnx_sha256`` of its ``engine.json``). This runs
the export's own cut (``trt.sources.yolo.prepare``: the Ultralytics export of the pinned checkpoint, the cut at the
head, the identity proof) into a scratch folder and compares the two. Equal for every detector means a change of the
export code left the installed detect engines as they were. No TensorRT and no card: the export runs on the CPU, so it
needs what the export image holds.

Each detector is reported per model version as

    equal          every installed engine of the current weights records the cut just made
    different      at least one records another graph
    not installed  no weights, or no engine of them
    error          the cut could not be made (no source checkpoint, the identity proof refused it)

Exit 0 only when every line is ``equal``; 1 otherwise. The detectors are the shipped ones of the code
(``builtin_engines.SHIPPED``); one whose checkpoint a user supplies is checked only where it is installed.

This file is deliberately outside ``export/``: a change there changes the model cache key of every install.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path


#: Where the export image keeps the repository's code; the runbook mounts only this script's folder there.
IMAGE_ROOT = Path('/app')
#: A file only a tree that holds the export code has.
MARKER = Path('export/trt/sources/yolo.py')


def code_root(script: Path, *, image: Path = IMAGE_ROOT) -> Path:
    """The tree whose ``export/`` and ``src/`` this check runs: the checkout ``script`` is in, else the image's.

    Raises:
        SystemExit: Neither holds the export code.
    """
    checkout = script.resolve().parents[2:3]
    for root in (*checkout, image):
        if (root / MARKER).is_file():
            return root
    raise SystemExit(f'no export code beside {script} or in {image}: run this in the export image')


_ROOT = code_root(Path(__file__))
for _entry in (str(_ROOT / 'export'), str(_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import model_sources
from trt import build_engines, engine_key as ek
from trt.onnx_cut import CutError
from trt.sources import yolo as yolo_source
from weights import common

from src.services.models import model_folder
from src.services.training import builtin_engines


def shipped_detectors(models_dir: Path) -> list[str]:
    """The detectors to check: every shipped detector with a published checkpoint, and a shipped detector whose
    checkpoint the user supplies when ``models_dir`` holds its weights (an install without it has no engine to lose).
    """
    names = []
    for shipped in builtin_engines.SHIPPED:
        if shipped.task != 'detect':
            continue
        recipe = model_sources.recipe_of(shipped.name)
        supplied = recipe is not None and bool(recipe.supplied)
        if not supplied or _versions(models_dir / shipped.name):
            names.append(shipped.name)
    return sorted(names)


def _versions(model_dir: Path) -> list[Path]:
    """The version folders of ``model_dir`` that hold a converted model."""
    folders = (model_dir / str(v) for v in model_folder.existing_versions(model_dir))
    return [folder for folder in folders if (folder / common.MANIFEST_FILE).is_file()]


def installed_digests(
    folder: Path, manifest: common.ModelManifest
) -> tuple[dict[str, str], list[str]]:
    """``onnx_sha256`` by engine folder name, of the engines of ``folder`` built from the weights it holds now (an
    engine of earlier weights is stale whatever its graph is), and why an ``engine.json`` could not be read."""
    digests: dict[str, str] = {}
    unread: list[str] = []
    for record in sorted(folder.glob(f'{build_engines.TRT_DIR}/*/{ek.ENGINE_JSON}')):
        key = record.parent.name
        if key.startswith('.'):
            continue
        try:
            engine = ek.read_engine_json(record.parent)
        except ek.EngineRefusalError as refusal:
            unread.append(f'engine {key} is not read: {refusal}')
            continue
        if (engine.source_sha256, engine.safetensors_sha256) == (
            manifest.source.sha256,
            manifest.file.sha256,
        ):
            digests[key] = engine.onnx_sha256
    return digests, unread


def check_version(model: str, folder: Path, sources_dir: Path, work: Path) -> tuple[str, str]:
    """``(state, detail)`` of one model version; the cut is made only when there is an engine to compare it with."""
    try:
        manifest = common.require_loadable(folder)
        digests, unread = installed_digests(folder, manifest)
        if not digests:
            return 'not installed', '; '.join(['no engine of these weights', *unread])
        checkpoint = build_engines.source_checkpoint(
            model, folder, sources_dir, manifest.source.sha256
        )
        scratch = Path(tempfile.mkdtemp(dir=work, prefix=f'{model}-'))
        try:
            # the shapes are not read: a detector's graph is dynamic in them
            cut = yolo_source.prepare(folder, checkpoint, scratch, ()).onnx_sha256
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    except (
        common.VerificationError,
        build_engines.BuildError,
        CutError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        return 'error', str(exc)
    others = [f'engine {key} records {sha}' for key, sha in digests.items() if sha != cut]
    if others:
        return 'different', '; '.join([f'the cut is now {cut}', *others, *unread])
    return 'equal', '; '.join([f'{cut}, {len(digests)} engine(s)', *unread])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--models-dir',
        type=Path,
        default=build_engines.DEFAULT_MODELS_DIR,
        help='the installed model repository; read only (default %(default)s)',
    )
    parser.add_argument(
        '--sources-dir',
        type=Path,
        default=build_engines.DEFAULT_SOURCE_DIR,
        help='the folder of the source checkpoints; read only (default %(default)s)',
    )
    parser.add_argument(
        '--work',
        type=Path,
        help='an existing or new scratch folder for the export and the cut (default: a temporary folder)',
    )
    parser.add_argument(
        '--model',
        action='append',
        dest='models',
        help='check this model instead of the shipped detectors (repeatable)',
    )
    args = parser.parse_args(argv)
    models = args.models or shipped_detectors(args.models_dir)
    if args.work:
        args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=args.work, prefix='detector-cut-'))
    states: list[str] = []
    try:
        for model in models:
            folders = _versions(args.models_dir / model)
            if not folders:
                states.append('not installed')
                print(f'{model}: not installed (no converted weights)', flush=True)
            for folder in folders:
                state, detail = check_version(model, folder, args.sources_dir, work)
                states.append(state)
                print(f'{model}/{folder.name}: {state} ({detail})', flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    equal = states.count('equal')
    print(f'{equal} of {len(states)} equal')
    return 0 if states and equal == len(states) else 1


if __name__ == '__main__':
    sys.exit(main())
