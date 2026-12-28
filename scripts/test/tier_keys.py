"""The content key of a tier: a hash of everything its result depends on (`tier_reuse.py` compares keys).

The key covers, for one commit:

* the git blob id of every tracked file the tier reads (`tier_inputs.toml`), so the round's own scripts too;
* the tier's row of `tiers.toml` and the facts the round adds to its command (a card number, the hooks it skips);
* what lies outside the repository: the round's inputs file (hashed, never printed), the packages of the Python and
  Node environments, and by the tier's `needs`:
    input:NAME          the files under the path NAME holds (names, sizes, times)
    gpu:, engines:      the same for every path of the inputs file, and the driver and cards of the host
    images, engines:, harness:, install:, archive:postgres-image, and every tier of an install track
                        the Docker version and OP_R3_OS_REFRESH, the pinned date of the images' OS packages
    install:, and every tier of an install track       the public sample photos (SAMPLES), which git ignores
    mac                 the macOS and Xcode versions of the Mac

The tools of the host (cargo, npm, a browser) are not in the key: `max_age_days` of the tier bounds what they drift.
What cannot be read or named has no key (`NoKeyError`): the tier then runs and its result is not recorded.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from tier_inputs import InputMap
    from tiers import Tier


COMMAND_TIMEOUT_S: Final = 60
MAX_FILES: Final = 300_000
"""Above this many files under one input path the tier has no key: walking it would cost more than it saves."""
WRITTEN_BY_THE_ROUND: Final = frozenset(
    {
        'OP_R3_HISTORY_DIR', 'OP_R3_SCAN_CACHE', 'OP_R3_MODEL_CACHE', 'OP_TRT_TEST_CACHE', 'OP_GATE_OUT',
        'OP_GATE_CAPTURE', 'OP_GATE_TIMES', 'OP_GATE_COCO_OUT',
    }
)  # fmt: skip
"""Inputs whose paths the round writes to: outputs, and caches of files the tree pins by revision (an
engine built from them is under OP_TRT_TEST_MODELS, which counts)."""
OS_PACKAGES_PIN: Final = 'OP_R3_OS_REFRESH'
SAMPLES: Final = 'data/samples/coco_va'
IMAGE_NEEDS: Final = frozenset({'images', 'engines', 'harness', 'install'})
_LINE = re.compile(r'(?:export )?([A-Za-z_]\w*)=(.+)')


class NoKeyError(Exception):
    """Something the tier depends on cannot be named: its result must not be reused."""


def command(*args: str, cwd: Path | None = None) -> str:
    """The output of a command; a command that fails, hangs or says nothing gives no key."""
    try:
        done = subprocess.run(  # nosec B603  argv list of this file, no shell
            args, cwd=cwd, capture_output=True, text=True, check=True, timeout=COMMAND_TIMEOUT_S
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise NoKeyError(f'{args[0]} did not answer ({type(exc).__name__})') from exc
    if not done.stdout.strip():
        raise NoKeyError(f'{args[0]} gave an empty answer')
    return done.stdout


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@functools.cache
def _tree(root: Path, commit: str) -> dict[str, str]:
    """`path -> mode and blob id` of every file of the commit."""
    files = {}
    for entry in command('git', 'ls-tree', '-r', '-z', commit, cwd=root).split('\0'):
        if entry:
            meta, _, path = entry.partition('\t')
            files[path] = meta
    return files


@functools.cache
def fingerprint(path: Path) -> str:
    """The names, sizes and modification times of the files at or under ``path``."""
    rows: list[tuple[str, int, int]] = []

    def failed(exc: OSError) -> None:
        raise exc

    try:
        if path.is_dir():
            for folder, _, names in os.walk(path, followlinks=True, onerror=failed):
                for name in names:
                    file = Path(folder, name)
                    stat = file.stat()
                    rows.append((str(file.relative_to(path)), stat.st_size, stat.st_mtime_ns))
                if len(rows) > MAX_FILES:
                    raise NoKeyError(f'an input folder holds more than {MAX_FILES} files')
        else:
            stat = path.stat()
            rows.append(('', stat.st_size, stat.st_mtime_ns))
    except OSError as exc:
        raise NoKeyError(f'an input path cannot be read ({type(exc).__name__})') from exc
    return _digest(sorted(rows))


@functools.cache
def _read_inputs(path: Path) -> tuple[str, tuple[tuple[str, str], ...]]:
    """The hash of the inputs file and its `NAME, value` lines (a name of two package sections comes twice)."""
    if not path.is_file():
        return 'none', ()
    data = path.read_bytes()
    lines = (_LINE.fullmatch(line.strip()) for line in data.decode().splitlines())
    return hashlib.sha256(data).hexdigest(), tuple((m[1], m[2]) for m in lines if m)


def _paths_print(values: list[str], *, must_exist: bool) -> list[str]:
    parts = sorted({p for v in values for p in v.strip('"\'').split(':') if p.startswith('/')})
    return [fingerprint(Path(p)) for p in parts if must_exist or Path(p).exists()]


@functools.cache
def _environments(root: Path) -> dict[str, str]:
    """The installed packages: `<name>-<version>.dist-info` folders, and the lock npm writes into node_modules."""
    found = {}
    for venv in ('.venv', 'frontend/e2e/.venv'):
        listed = sorted(
            p.name for p in (root / venv).glob('lib/python3*/site-packages/*.dist-info')
        )
        found[venv] = _digest(listed)
    for app in ('frontend', 'docs-site'):
        lock = root / app / 'node_modules' / '.package-lock.json'
        found[app] = hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else 'none'
    return found


def _outside(tier: Tier, root: Path, inputs_file: Path, mac_host: str) -> dict[str, object]:
    """The facts of the host that the tier's `needs` name."""
    file_hash, values = _read_inputs(inputs_file)
    facts: dict[str, object] = {'inputs-file': file_hash}
    kinds = {need.partition(':')[0] for need in tier.needs}
    if tier.round.startswith('inst'):
        kinds.add('install')
    for need in tier.needs:
        kind, _, name = need.partition(':')
        if kind == 'input':
            # `section.NAME`: the lines carry no section, so every value of the name counts
            named = [v for n, v in values if n == name.rpartition('.')[2]]
            if not named:
                raise NoKeyError(f'the input {name} is not set')
            facts[need] = _paths_print(named, must_exist=True)
    if kinds & {'gpu', 'engines'}:
        facts['input-paths'] = _paths_print(
            [v for n, v in values if n not in WRITTEN_BY_THE_ROUND], must_exist=False
        )
        facts['cards'] = command(
            'nvidia-smi', '--query-gpu=index,name,driver_version', '--format=csv,noheader'
        )
    if kinds & IMAGE_NEEDS or 'archive:postgres-image' in tier.needs:
        pin = dict(values).get(OS_PACKAGES_PIN)
        if not pin:
            raise NoKeyError(f'{OS_PACKAGES_PIN} is not set: the OS packages of the images move')
        facts['docker'] = command('docker', 'version', '--format', '{{.Server.Version}}')
    if 'install' in kinds:
        facts['samples'] = fingerprint(root / SAMPLES)
    if 'mac' in kinds:
        facts['mac'] = command(
            'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', mac_host,
            'sw_vers -productVersion && xcodebuild -version',
        )  # fmt: skip
    return facts


def tier_key(
    tier: Tier,
    inputs: InputMap,
    root: Path,
    inputs_file: Path,
    *,
    commit: str = 'HEAD',
    facts: dict[str, str] | None = None,
    mac_host: str = 'macstudio',
) -> str:
    """The key of the tier at the commit.

    Raises:
        NoKeyError: the tier is never reused, or something it depends on cannot be named.
    """
    if never := inputs.never(tier.name):
        raise NoKeyError(never)
    files = {p: blob for p, blob in _tree(root, commit).items() if inputs.reads(tier.name, p)}
    row = {k: v for k, v in asdict(tier).items() if k != 'ci'}
    return _digest(
        {
            'files': files,
            'row': row,
            'facts': facts or {},
            'environments': _environments(root),
            'outside': _outside(tier, root, inputs_file, mac_host),
        }
    )
