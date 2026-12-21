"""vulture's scan, spread over the worker pool (``_ast_scan.map_files``).

vulture matches names across every file, so the files cannot be judged in separate runs. Scanning one
file reads nothing of another, though: ``Vulture.scan`` only adds to the definition lists and to
``used_names``. So the workers scan, the results are joined in file order into one ``Vulture``, and
that one reports, with the options the command line would read (``vulture.config.make_config``).
An instance whose state is not exactly the fields joined here is refused, so a vulture upgrade that
keeps more state fails the guard instead of losing findings.
"""

from __future__ import annotations

import fnmatch
import functools
import sys
from pathlib import Path

from vulture import utils
from vulture.config import make_config
from vulture.core import Vulture
from vulture.utils import ExitCode


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ast_scan


_JOINED = (
    'defined_attrs',
    'defined_classes',
    'defined_funcs',
    'defined_imports',
    'defined_methods',
    'defined_props',
    'defined_vars',
    'unreachable_code',
    'used_names',
)
#: Options, and the scan's scratch state for the file in hand.
_PER_SCAN = frozenset(
    {
        'verbose',
        'ignore_names',
        'ignore_decorators',
        'filename',
        'code',
        'exit_code',
        'noqa_lines',
        'reachability',
    }
)


def _new(ignore_names: list[str], ignore_decorators: list[str]) -> Vulture:
    vulture = Vulture(ignore_names=ignore_names, ignore_decorators=ignore_decorators)
    unknown = set(vars(vulture)) ^ (_PER_SCAN | set(_JOINED))
    if unknown:
        msg = (
            f'vulture keeps other state than the pool joins ({sorted(unknown)}); update {__file__}'
        )
        raise RuntimeError(msg)
    return vulture


def _scan_one(
    ignore_names: list[str], ignore_decorators: list[str], module: Path
) -> tuple[list[list[object]], ExitCode]:
    vulture = _new(ignore_names, ignore_decorators)
    try:
        source = utils.read_file(module)
    except utils.VultureInputException as exc:
        msg = f'vulture cannot read {module}: {exc.__cause__}'
        raise RuntimeError(msg) from exc
    vulture.scan(source, filename=module)
    return [list(getattr(vulture, name)) for name in _JOINED], vulture.exit_code


def report(root: Path, argv: list[str]) -> list[str]:
    """The lines ``vulture <argv>`` prints when run in ``root`` (paths relative to it).

    ``RuntimeError`` when a file cannot be read or parsed."""
    config = make_config(argv)
    vulture = _new(config['ignore_names'], config['ignore_decorators'])
    excluded = [p if any(c in p for c in '*?[') else f'*{p}*' for p in config['exclude']]
    modules = [
        module
        for module in utils.get_modules([root / path for path in config['paths']])
        if not any(fnmatch.fnmatch(str(module), pattern) for pattern in excluded)
    ]
    scan = functools.partial(_scan_one, config['ignore_names'], config['ignore_decorators'])
    broken: list[str] = []
    for module, (parts, exit_code) in zip(modules, _ast_scan.map_files(scan, modules), strict=True):
        if exit_code != ExitCode.NoDeadCode:
            broken.append(module.relative_to(root.resolve()).as_posix())
        for name, part in zip(_JOINED, parts, strict=True):
            target = getattr(vulture, name)
            if name == 'used_names':
                target.update(part)
            else:
                target.extend(part)
    if broken:
        msg = f'vulture cannot parse: {", ".join(broken)}'
        raise RuntimeError(msg)
    vulture.scavenge(
        []
    )  # no files left; this adds vulture's own whitelists of the imported modules
    lines = []
    for item in vulture.get_unused_code(min_confidence=config['min_confidence']):
        path = item.filename
        if path.is_relative_to(root.resolve()):
            path = path.relative_to(root.resolve())
        lines.append(
            f'{path.as_posix()}:{item.first_lineno}: {item.message} ({item.confidence}% confidence)'
        )
    return lines
