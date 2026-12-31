"""Put the verified weights of the model repository in place: the installer's model step.

The frame engine serves every model itself from ``<repository>/<name>/<version>/model.safetensors`` plus
``model.json``. Nothing is republished: for each model this step downloads the publisher's own
checkpoint, checks it against its pinned SHA-256 (``source_fetch.py``, recipes in ``model_sources.py``),
converts it on this machine with the family's converter (``weights/<family>.py``, which checks the written
pair against the source framework) and places the pair only when it is whole.

    python /app/export/install_weights.py --models-dir /app/models yolov11_small_trt_end2end ...

A model whose installed pair is loadable and records the pinned source digest is kept, so a second run
downloads and converts nothing. A transfer that stopped resumes from its ``.part`` file; a conversion that
stopped leaves no pair (it is made in a scratch folder of the repository and moved in at the end). One model
that fails does not stop the others; every failure is named with its step.

Exit 0: every named model is in place. Exit 1: a model failed (nothing of it was kept). Exit 3: no model failed
but one cannot be installed here (the message holds ``model unavailable``, which the installer reads as
"skip the group, not a fault"): the plate detector, which is not published and which you supply yourself.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess  # nosec B404  # the converters run as their own processes, from a fixed argument list
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import model_sources
import model_store
import source_fetch
from weights import common

from src.utils.http_download import sha256_file


VERSION_DIR = '1'
DEFAULT_SOURCE_DIR = model_store.SOURCE_DIR
DEFAULT_MODELS_DIR = Path('/app/models')
EXPORT_DIR = Path(__file__).resolve().parent
APP_DIR = EXPORT_DIR.parent
CONVERT_TIMEOUT_S = 3 * 3600
TAIL_LINES = 12
UNAVAILABLE = 'model unavailable'
REFUSAL_MARK = 'FAILED:'
CLASS_FILE = 'labels.txt'


class InstallError(RuntimeError):
    """A model failed at ``step`` (download, convert, verify, place); nothing of it was kept."""

    def __init__(self, model: str, step: str, why: str) -> None:
        self.model = model
        super().__init__(f'{model}: {step} failed: {why}')


class UnavailableError(RuntimeError):
    """A model that cannot be installed here, with no fault of the install."""


@dataclass(frozen=True)
class Converted:
    """A pair the converter wrote and the install verified."""

    folder: Path
    source_sha256: str


def convert_in_subprocess(argv: list[str], *, timeout: int = CONVERT_TIMEOUT_S) -> tuple[int, str]:
    """Run ``python -m <argv>`` from ``export/`` with the repository root on ``PYTHONPATH`` (as every
    converter's docstring says); ``(exit code, the tail of its output)``."""
    env = {**os.environ, 'PYTHONPATH': str(APP_DIR)}
    try:
        done = subprocess.run(  # nosec B603  # argv is built from the recipe table, never from input
            [sys.executable, '-m', *argv],
            cwd=EXPORT_DIR,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 1, f'{REFUSAL_MARK} the converter ran longer than {timeout} s'
    tail = (done.stdout + done.stderr).strip().splitlines()[-TAIL_LINES:]
    return done.returncode, '\n'.join(tail)


Runner = Callable[[list[str]], tuple[int, str]]
Fetcher = Callable[[source_fetch.SourceFile, Path], Path]


def _current(target: Path, source_sha256: str) -> bool:
    """The model's pair is loadable and was converted from the file with ``source_sha256``."""
    try:
        manifest = common.require_loadable(target)
    except (common.VerificationError, OSError, ValueError):
        return False
    return manifest.source.sha256 == source_sha256


def _loadable(target: Path) -> bool:
    try:
        common.require_loadable(target)
    except (common.VerificationError, OSError, ValueError):
        return False
    return True


def _supplied_file(recipe: model_sources.Recipe, source_dir: Path) -> Path:
    folder = source_dir / recipe.models[0]
    for name in recipe.supplied:
        if (folder / name).is_file():
            return folder / name
    raise UnavailableError(
        f'{UNAVAILABLE}: {recipe.models[0]} is not published and none was supplied; put a single-class '
        f'detector at {model_store.shown(folder / recipe.supplied[0])} (or {recipe.supplied[-1]}), then run '
        f'./openprocessor models install --only {recipe.models[0]}. Without it plate finding stays off.'
    )


def _sources(
    recipe: model_sources.Recipe, source_dir: Path, fetch: Fetcher
) -> tuple[dict[str, Path], str]:
    """The recipe's source files in ``source_dir`` (downloaded and checked) and the primary's SHA-256."""
    if recipe.supplied:
        path = _supplied_file(recipe, source_dir)
        return {path.name: path}, sha256_file(path)
    paths: dict[str, Path] = {}
    for source in recipe.sources:
        try:
            paths[source.name] = fetch(source, source_dir)
        except source_fetch.SourceError as exc:
            raise InstallError(recipe.models[0], 'download', str(exc)) from exc
    return paths, recipe.sources[0].sha256


def _check_supplied_detector(model: str, folder: Path, models_dir: Path) -> None:
    """A supplied plate detector is a one-class detector whose class is the name the engine config uses."""
    manifest = common.load_manifest(folder)
    labels = models_dir / model / CLASS_FILE
    wanted = labels.read_text(encoding='utf-8').split() if labels.is_file() else []
    if manifest.task != 'detect' or (wanted and manifest.class_names != wanted):
        raise InstallError(
            model,
            'verify',
            f'the supplied detector has task {manifest.task!r} and classes {manifest.class_names}; '
            f'the engine config needs a detector with the class {wanted}',
        )


def _convert(
    recipe: model_sources.Recipe,
    name: str,
    paths: dict[str, Path],
    models_dir: Path,
    run: Runner,
) -> Converted:
    stage = Path(tempfile.mkdtemp(dir=models_dir, prefix=f'.{name}.'))
    out = stage / VERSION_DIR
    code, tail = run(recipe.command(paths, out, name))
    if code != 0:
        shutil.rmtree(stage, ignore_errors=True)
        raise InstallError(name, 'convert', tail or f'the converter exited {code}')
    try:
        manifest = common.require_loadable(out)
    except common.VerificationError as exc:
        shutil.rmtree(stage, ignore_errors=True)
        raise InstallError(name, 'verify', str(exc)) from exc
    return Converted(out, manifest.source.sha256)


def _place(pair: Path, model: str, models_dir: Path) -> None:
    """Move the verified pair to ``<repository>/<model>/1``, under ``model``'s own name."""
    manifest = common.load_manifest(pair)
    if manifest.name != model:
        common.store_manifest(pair, manifest.model_copy(update={'name': model}))
    for file in pair.iterdir():
        file.chmod(0o644)  # the engine container reads what the export container wrote
    pair.chmod(0o755)
    target = models_dir / model / VERSION_DIR
    target.parent.mkdir(parents=True, exist_ok=True)
    old = target.with_name(f'.{VERSION_DIR}.old')
    shutil.rmtree(old, ignore_errors=True)
    if target.exists():
        target.rename(old)
    shutil.move(str(pair), target)
    shutil.rmtree(old, ignore_errors=True)


def install_recipe(
    recipe: model_sources.Recipe,
    wanted: Sequence[str],
    models_dir: Path,
    source_dir: Path,
    *,
    run: Runner | None = None,
    fetch: Fetcher | None = None,
    sources_only: bool = False,
) -> dict[str, str]:
    """Install the models of ``recipe`` named in ``wanted``; ``{model: 'kept' | 'installed'}``
    (``'fetched'`` for ``sources_only``: the publisher's files are downloaded and checked, nothing is converted).

    Raises:
        UnavailableError: the recipe's file is not published and none was supplied (a pair installed
            earlier is kept).
        InstallError: a download, conversion or check failed; nothing of the models was placed.
    """
    run = run or convert_in_subprocess
    fetch = fetch or source_fetch.fetch
    models = [m for m in recipe.models if m in wanted]
    targets = {m: models_dir / m / VERSION_DIR for m in models}
    if sources_only:
        if not recipe.supplied:
            _sources(recipe, source_dir, fetch)
        return dict.fromkeys(models, 'fetched')
    if recipe.supplied and all(_loadable(t) for t in targets.values()):
        try:
            _supplied_file(recipe, source_dir)
        except UnavailableError:
            return dict.fromkeys(models, 'kept')
    if not recipe.supplied:
        primary = recipe.sources[0].sha256
        if all(_current(t, primary) for t in targets.values()):
            return dict.fromkeys(models, 'kept')
    paths, primary = _sources(recipe, source_dir, fetch)
    pending = [m for m in models if not _current(targets[m], primary)]
    result = dict.fromkeys(models, 'kept')
    if not pending:
        return result
    models_dir.mkdir(parents=True, exist_ok=True)
    converted = _convert(recipe, pending[0], paths, models_dir, run)
    try:
        if converted.source_sha256 != primary:
            raise InstallError(
                pending[0],
                'verify',
                f'the pair records the source {converted.source_sha256}, not the {primary} it was given',
            )
        if recipe.supplied:
            _check_supplied_detector(pending[0], converted.folder, models_dir)
        # the copies for the other names are made before the first pair is moved away
        for model in (*pending[1:], pending[0]):
            pair = converted.folder
            if model != pending[0]:
                pair = converted.folder.with_name(f'{VERSION_DIR}.{model}')
                shutil.copytree(converted.folder, pair)
            _place(pair, model, models_dir)
            result[model] = 'installed'
    finally:
        shutil.rmtree(converted.folder.parent, ignore_errors=True)
    return result


def _fetch_once(fetch: Fetcher) -> Fetcher:
    """``fetch`` that answers a file a second recipe shares (the PE checkpoint) from the first answer."""
    answers: dict[str, Path] = {}

    def once(source: source_fetch.SourceFile, folder: Path) -> Path:
        if source.name not in answers:
            answers[source.name] = fetch(source, folder)
        return answers[source.name]

    return once


def install(
    models: Sequence[str],
    models_dir: Path,
    source_dir: Path,
    *,
    run: Runner | None = None,
    fetch: Fetcher | None = None,
    sources_only: bool = False,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Install every named model: ``(results, failures, unavailable)``. One failing model never stops
    the others; ``failures`` and ``unavailable`` hold their messages."""
    results: dict[str, str] = {}
    failures: list[str] = []
    unavailable: list[str] = []
    unknown = [m for m in models if model_sources.recipe_of(m) is None]
    failures += [f'{m}: no recipe converts a model of this name' for m in unknown]
    done: set[int] = set()
    fetch = _fetch_once(fetch or source_fetch.fetch)
    for model in models:
        recipe = model_sources.recipe_of(model)
        if recipe is None or id(recipe) in done:
            continue
        done.add(id(recipe))
        try:
            results |= install_recipe(
                recipe,
                models,
                models_dir,
                source_dir,
                run=run,
                fetch=fetch,
                sources_only=sources_only,
            )
        except UnavailableError as exc:
            unavailable.append(str(exc))
        except InstallError as exc:
            failures.append(str(exc))
    return results, failures, unavailable


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    parser.add_argument('models', nargs='*', help='repository model names')
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument(
        '--source-dir',
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="where the publishers' files are kept (downloads resume and are reused here)",
    )
    parser.add_argument(
        '--sources-only',
        action='store_true',
        help="only download and check the publishers' files (the video export reads them itself)",
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='every model that has a public source (with --sources-only)',
    )
    args = parser.parse_args(argv)
    if args.all:
        models = [m for r in model_sources.RECIPES if r.sources for m in r.models]
    else:
        models = args.models
    if not models:
        parser.error('name a model or use --all')
    results, failures, unavailable = install(
        models, args.models_dir, args.source_dir, sources_only=args.sources_only
    )
    for model in models:
        if model in results:
            print(f'{model}: {results[model]}')
    for message in unavailable:
        print(f'WARNING: {message}', file=sys.stderr)
    for message in failures:
        print(f'ERROR: {message}', file=sys.stderr)
    if failures:
        return 1
    return 3 if unavailable else 0


if __name__ == '__main__':
    sys.exit(main())
