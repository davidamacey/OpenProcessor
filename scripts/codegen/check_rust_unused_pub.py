#!/usr/bin/env python3
"""Pre-commit guard: no `pub` Rust item that nothing in the tree names.

rustc's ``dead_code`` never fires on a ``pub`` item of a library crate, because another crate may
use it, and every crate of the engine workspace is a library with ``pub mod`` modules
(https://github.com/rust-lang/rust-clippy/issues/5828 was closed as out of scope: no compiler
lint looks across crates). The dedicated tools are either methods-only and need a rust-analyzer
index (``cargo-workspace-unused-pub``) or unmaintained (``warnalyzer``), so this is the same
name-based scan they use, without a build.

An item is dead when its name is written nowhere else under ``engine/`` (comments removed, strings
kept so ``serde(default = "name")`` counts; test code does not count: a file under ``tests/`` or
named ``tests.rs`` / ``*_tests.rs``, a file declared as ``#[cfg(test)] mod name;``, and any item
under ``#[cfg(test)]``; the same for an item behind the ``test-support`` feature, the Cargo way to hand
a crate's integration tests an item that is not part of its public API) and, for the UniFFI surface of the phone core, nowhere
in ``phone/`` Kotlin or Swift (as snake_case, lowerCamelCase or UpperCamelCase). The scan checks
``pub`` free functions, methods, constants, statics, structs, enums, traits and type aliases, not
fields or variants. A same-named item elsewhere keeps both alive: the scan errs towards silence,
never towards a false alarm. Code only tests use is reported: it belongs behind ``#[cfg(test)]`` or in
the test.

Not scanned, with the reason:

* ``engine/kernels/``: the device crates build offline on their own pinned toolchain into the
  committed PTX and cubins, whose source hashes the ``engine-kernels`` gate checks; the host finds
  an entry by its name in a string.
* ``engine/crates/libraw_sys/src/bindings.rs``: bindgen output of ``libraw.h``, the C API mirrored
  whole (``scripts/codegen/libraw_bindings.sh``); it is never edited by hand.
* ``engine/video_engine/``: C++.

Findings that existed when the guard landed live in ``baselines/rust_unused_pub.txt`` as
``path::kind name``; the file can only shrink (see ``_baseline.py``).
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _baseline


REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = REPO_ROOT / 'scripts' / 'codegen' / 'baselines' / 'rust_unused_pub.txt'

RUST_ROOT = 'engine/'
NOT_SCANNED = (
    'engine/kernels/',
    'engine/video_engine/',
    'engine/crates/libraw_sys/src/bindings.rs',
)
FOREIGN_CALLERS = ('phone/',)
FOREIGN_SUFFIXES = ('.kt', '.swift')

# A string literal is matched first so a `//` inside it does not start a comment.
_COMMENT_OR_STRING = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.DOTALL)
_DEFINITION = re.compile(
    r'^[ \t]*pub[ \t]+(?:default[ \t]+)?(?:async[ \t]+)?(?:unsafe[ \t]+)?(?:const[ \t]+(?=fn\b))?'
    r'(?P<kind>fn|const|static|struct|enum|trait|type)[ \t]+(?P<name>[A-Za-z_][A-Za-z0-9_]*)',
    re.MULTILINE,
)
_IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


def _tracked(root: Path) -> list[str]:
    out = subprocess.run(  # nosec B603 B607  fixed argv, git from PATH
        ['git', 'ls-files', '-z'], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    return [p for p in out.split('\0') if p]


def _strip(source: str) -> str:
    def keep_strings(match: re.Match[str]) -> str:
        text = match.group(0)
        return text if text.startswith('"') else ' '

    return _COMMENT_OR_STRING.sub(keep_strings, source)


# Test code is `#[cfg(test)]` and what a crate's integration tests reach through its `test-support`
# feature: an item the crate keeps `pub` only for them, behind `#[cfg(feature = "test-support")]` or
# `#[cfg(any(test, feature = "test-support"))]` (https://doc.rust-lang.org/cargo/reference/features.html).
_TEST_CFG = (
    r'(?:test|feature\s*=\s*"test-support"|any\(\s*test\s*,\s*feature\s*=\s*"test-support"\s*\))'
)
_CFG_TEST = re.compile(rf'#\[cfg\({_TEST_CFG}\)\]')


def _is_test_file(rel: str) -> bool:
    name = rel.rsplit('/', 1)[-1]
    return '/tests/' in rel or name == 'tests.rs' or name.endswith('_tests.rs')


_CFG_TEST_MOD_FILE = re.compile(
    rf'#\[cfg\({_TEST_CFG}\)\]\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;'
)


def _cfg_test_module_files(rel: str, text: str) -> set[str]:
    """Files that ``text`` (the module file ``rel``) declares as ``#[cfg(test)] mod name;``."""
    directory, _, name = rel.rpartition('/')
    stem = name.removesuffix('.rs')
    base = directory if stem in ('mod', 'lib', 'main') else f'{directory}/{stem}'
    found: set[str] = set()
    for match in _CFG_TEST_MOD_FILE.finditer(text):
        found.update((f'{base}/{match[1]}.rs', f'{base}/{match[1]}/mod.rs'))
    return found


def _drop_cfg_test(text: str) -> str:
    """Remove every test item: up to its closing brace or its ``;`` outside any bracket (``[u8; 4]``)."""
    while match := _CFG_TEST.search(text):
        depth = 0
        end = match.end()
        while end < len(text):
            char = text[end]
            if char in '{([':
                depth += 1
            elif char in '})]':
                depth -= 1
            if (char == '}' and depth == 0) or (char == ';' and depth == 0):
                break
            end += 1
        text = text[: match.start()] + text[end + 1 :]
    return text


def _variants(name: str) -> set[str]:
    """``snake_case``, ``lowerCamelCase`` and ``UpperCamelCase``: how UniFFI names a Rust item in Kotlin and Swift."""
    parts = name.split('_')
    upper = ''.join(p[:1].upper() + p[1:] for p in parts)
    return {name, upper, upper[:1].lower() + upper[1:]}


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError):
        return None


def scan(root: Path) -> tuple[dict[str, int], list[str]]:
    rust_counts: Counter[str] = Counter()
    foreign_counts: Counter[str] = Counter()
    definitions: list[tuple[str, str, str]] = []
    broken: list[str] = []
    tracked = _tracked(root)
    test_modules: set[str] = set()
    for rel in tracked:
        if rel.startswith(RUST_ROOT) and rel.endswith('.rs'):
            source = _read(root / rel)
            if source is not None:
                test_modules |= _cfg_test_module_files(rel, _strip(source))
    for rel in tracked:
        is_rust = rel.startswith(RUST_ROOT) and rel.endswith('.rs')
        is_foreign = rel.startswith(FOREIGN_CALLERS) and rel.endswith(FOREIGN_SUFFIXES)
        if not (is_rust or is_foreign) or rel.startswith(NOT_SCANNED):
            continue
        text = _read(root / rel)
        if text is None:
            broken.append(rel)
            continue
        if is_rust and (_is_test_file(rel) or rel in test_modules):
            continue
        text = _strip(text)
        if is_rust:
            text = _drop_cfg_test(text)
        (rust_counts if is_rust else foreign_counts).update(_IDENTIFIER.findall(text))
        if is_rust:
            definitions.extend(
                (rel, match['kind'], match['name']) for match in _DEFINITION.finditer(text)
            )
    defined = Counter(name for _, _, name in definitions)
    found: dict[str, int] = {}
    for rel, kind, name in definitions:
        if rust_counts[name] > defined[name]:
            continue
        if any(foreign_counts[variant] for variant in _variants(name)):
            continue
        key = f'{rel}::{kind} {name}'
        found[key] = found.get(key, 0) + 1
    return found, broken


def main(argv: list[str] | None = None) -> int:
    return int(
        _baseline.run_scan_ratchet(
            argv,
            doc=__doc__,
            baseline_path=BASELINE_PATH,
            repo_root=REPO_ROOT,
            scan=scan,
            unit='unused pub item(s)',
            unreadable='cannot be read as UTF-8',
            failure=(
                'a pub Rust item nothing names. Delete it (and what only it used), narrow it '
                'to a private item if only its own file uses it, or put it behind '
                '`#[cfg(any(test, feature = "test-support"))]` if only tests use it.'
            ),
        )
    )


if __name__ == '__main__':
    sys.exit(main())
