#!/usr/bin/env python3
"""A green result is not re-run on unchanged inputs (plan 11 section 2.3).

The ledger (default ``.claude/work/test_ledger.json``, private and untracked) records, per suite, the last green
run and the inputs that decide it: the content hash of each input path, the extra values (an image digest, a
GPU model), and, for a crate, the crate directory and its dependencies plus ``engine/Cargo.lock``. A suite whose
inputs match its green entry is skipped and the report says so; a suite with no entry, or with a changed input,
runs. A red run never writes an entry, so a failure always re-runs after a fix.

    scripts/codegen/test_ledger.py run SUITE [--input PATH]... [--crate NAME]... [--value KEY=VAL]... -- CMD...
    scripts/codegen/test_ledger.py check SUITE [same inputs]       exit 0 unchanged since green, 1 otherwise
    scripts/codegen/test_ledger.py record SUITE [same inputs]      record green now (for a runner that ran it)
    scripts/codegen/test_ledger.py list

``run`` skips (exit 0, says "skipped") when the inputs are unchanged since green; otherwise it runs CMD and records
the entry only when CMD exits 0. Exit code of ``run`` is CMD's. Typical rows::

    # an engine crate's tests: the crate, its dependencies, the lock file
    test_ledger.py run cargo-test:gpu_nn --crate gpu_nn -- scripts/dev/native_cargo.sh cargo test -p gpu_nn --locked
    # a GPU row: keyed on the kernel manifests and the crate tree, so a Python-only change never re-runs it
    test_ledger.py run gpu:yolors --crate yolors --input engine/kernels/manifests --value gpu="$GPU_MODEL" -- ...
    # an image check: keyed on the image digest
    test_ledger.py run install-steps --input scripts/release --value image="$DIGEST" -- scripts/release/install_steps_check.sh ...

An input path is a file or a directory of the repository; the files hashed are the tracked and the untracked,
not-ignored ones, by working-tree content, so an uncommitted edit counts. Standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import cargo_affected


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER = '.claude/work/test_ledger.json'
GIT_TIMEOUT_S = 60
LOCK_FILE = 'engine/Cargo.lock'


def tracked_files(repo: Path, rel: str) -> list[str]:
    """Tracked and untracked-not-ignored files under ``rel``, sorted."""
    done = subprocess.run(  # nosec B603 B607  fixed argv, no shell; git from PATH
        ['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard', '--', rel],
        cwd=repo,
        capture_output=True,
        check=True,
        timeout=GIT_TIMEOUT_S,
    )
    return sorted({p for p in done.stdout.decode('utf-8', 'surrogateescape').split('\0') if p})


def hash_path(repo: Path, rel: str) -> str:
    """One digest over the names and contents of the files under ``rel`` (a deleted tracked file counts as gone)."""
    digest = hashlib.sha256()
    for name in tracked_files(repo, rel):
        path = repo / name
        digest.update(name.encode('utf-8', 'surrogateescape') + b'\0')
        if path.is_file():
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        else:
            digest.update(b'absent')
    return digest.hexdigest()


def crate_inputs(repo: Path, names: list[str], metadata: dict) -> list[str]:
    """The crate directories of ``names`` and everything they depend on, transitively, then the lock file."""
    packages = {p.name: p for p in cargo_affected.parse_metadata(metadata, repo)}
    unknown = [n for n in names if n not in packages]
    if unknown:
        raise SystemExit(f'test_ledger: unknown crate: {", ".join(unknown)}')
    seen: set[str] = set()
    queue = list(names)
    while queue:
        name = queue.pop()
        if name not in seen:
            seen.add(name)
            queue.extend(packages[name].dependencies)
    return [*sorted(packages[n].directory for n in seen), LOCK_FILE]


def collect(repo: Path, inputs: list[str], crates: list[str], values: list[str]) -> dict[str, str]:
    """The labelled digests that decide a suite: ``path:<p>`` per input path, ``value:<k>`` per extra value."""
    paths = list(inputs)
    if crates:
        metadata = cargo_affected.read_metadata(repo)
        if metadata is None:
            raise SystemExit('test_ledger: cargo metadata failed, so the crate inputs are unknown')
        paths += crate_inputs(repo, crates, metadata)
    result = {f'path:{p}': hash_path(repo, p) for p in dict.fromkeys(paths)}
    for item in values:
        key, sep, val = item.partition('=')
        if not sep or not key:
            raise SystemExit(f'test_ledger: --value needs KEY=VALUE, got {item!r}')
        result[f'value:{key}'] = val
    if not result:
        raise SystemExit('test_ledger: a suite needs at least one --input, --crate or --value')
    return result


def load(path: Path) -> dict:
    if not path.exists():
        return {'schema': 1, 'suites': {}}
    loaded: dict = json.loads(path.read_text(encoding='utf-8'))
    return loaded


def save(path: Path, ledger: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(ledger, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    tmp.replace(path)


def changed_inputs(entry: dict | None, now: dict[str, str]) -> list[str]:
    """The labels that differ from the green entry (every label when there is none)."""
    if entry is None:
        return sorted(now)
    before = entry['inputs']
    return sorted(k for k in set(before) | set(now) if before.get(k) != now.get(k))


def head(repo: Path) -> str:
    done = subprocess.run(  # nosec B603 B607  fixed argv, no shell; git from PATH
        ['git', 'rev-parse', 'HEAD'],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
        timeout=GIT_TIMEOUT_S,
    )
    return done.stdout.strip() if done.returncode == 0 else ''


def record(ledger_path: Path, repo: Path, suite: str, now: dict[str, str]) -> None:
    ledger = load(ledger_path)
    ledger['suites'][suite] = {
        'inputs': now,
        'head': head(repo),
        'recorded': dt.datetime.now(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
    save(ledger_path, ledger)


def status(ledger_path: Path, suite: str, now: dict[str, str]) -> tuple[bool, str]:
    """(unchanged since green, a one-line account)."""
    entry = load(ledger_path)['suites'].get(suite)
    diff = changed_inputs(entry, now)
    if entry is None:
        return False, f'{suite}: no green run recorded'
    if diff:
        return False, f'{suite}: changed since green ({entry["recorded"]}): {", ".join(diff)}'
    return True, f'{suite}: unchanged since green ({entry["recorded"]}, head {entry["head"][:10]})'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Record green suites with the hashes of their inputs and skip a suite whose inputs are '
        'unchanged since green (plan 11 section 2.3). The ledger is private (default .claude/work/test_ledger.json).',
    )
    parser.add_argument(
        '--ledger', type=Path, help=f'ledger file (default <repo>/{DEFAULT_LEDGER})'
    )
    parser.add_argument('--repo-root', type=Path, default=REPO_ROOT)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('run', 'check', 'record'):
        p = sub.add_parser(name)
        p.add_argument('suite')
        p.add_argument(
            '--input', action='append', default=[], help='a file or directory of the repository'
        )
        p.add_argument(
            '--crate',
            action='append',
            default=[],
            help='an engine crate: its directory, its dependencies, the lock',
        )
        p.add_argument(
            '--value',
            action='append',
            default=[],
            help='KEY=VALUE: an image digest, a GPU model, ...',
        )
    sub.add_parser('list')
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if '--' in argv:  # argparse's REMAINDER would swallow the options before the command
        split = argv.index('--')
        argv, cmd = argv[:split], argv[split + 1 :]
    args = build_parser().parse_args(argv)
    repo: Path = args.repo_root
    ledger_path: Path = args.ledger or repo / DEFAULT_LEDGER
    if args.command == 'list':
        for suite, entry in sorted(load(ledger_path)['suites'].items()):
            print(f'{suite}\t{entry["recorded"]}\t{entry["head"][:10]}')
        return 0
    now = collect(repo, args.input, args.crate, args.value)
    if args.command == 'record':
        record(ledger_path, repo, args.suite, now)
        print(f'test_ledger: recorded {args.suite}')
        return 0
    unchanged, account = status(ledger_path, args.suite, now)
    if args.command == 'check':
        print(f'test_ledger: {account}')
        return 0 if unchanged else 1
    if not cmd:
        raise SystemExit('test_ledger: run needs a command after --')
    if unchanged:
        print(f'test_ledger: skipped, {account}')
        return 0
    print(f'test_ledger: running, {account}')
    rc = subprocess.run(cmd, cwd=repo, check=False).returncode  # nosec B603  the caller's own command, no shell
    if rc == 0:
        record(ledger_path, repo, args.suite, now)
    return rc


if __name__ == '__main__':
    sys.exit(main())
