#!/usr/bin/env python3
"""Pre-commit guard: the number of skipped and ignored tests only falls (plan 20, G7).

A skipped test is a test that did not run. This guard counts the sites that skip or ignore a test, per file,
and holds them to ``baselines/test_skips.txt`` (``path<TAB>count<TAB>reason``; one line per file, each with its
own reason; the file only shrinks, see ``_baseline.py``). What counts:

* Python (``ast``): ``pytest.skip``, ``pytest.importorskip``, ``pytest.xfail``, ``pytest.mark.skip``, ``skipif``,
  ``xfail``, ``self.skipTest``, ``unittest.skip*``. A name inside a string (a planted source) is not a site.
* Rust: ``#[ignore`` in a file that is not a card device file, unless its reason starts with ``writer:`` (a
  real-weights writer judged by ``scripts/native_parity/real_compare.py``). The ignores of card device files are the
  rule of ``check_device_tests.py`` (every one carries a reason there).
* vitest (``*.test.ts``): ``.skip``, ``.todo``, ``.only``, ``.skipIf``, ``xit``, ``xdescribe``.
* Swift tests: ``XCTSkip``, ``XCTExpectFailure``, ``.disabled``, ``withKnownIssue``.
* Kotlin tests: ``@Ignore`` and ``assume*``.

The run-time judge of a skip is ``scripts/dev/gate_pytest.py`` with the list ``scripts/dev/gate_skips.txt``; this
guard keeps new skip sites from being written at all. The Python parse is done only for files whose text names a
skip marker.

pre-commit runs it as a ``language: system`` hook (https://pre-commit.com/#system): given the staged test files
it reads only those, with no file names (CI) the whole tree.
"""

from __future__ import annotations

import ast
import functools
import re
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ast_scan
import _baseline
import _source_mask
import _test_paths
import check_device_tests


REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = REPO_ROOT / 'scripts' / 'codegen' / 'baselines' / 'test_skips.txt'

_PY_PREFILTER = re.compile(r'skip|xfail', re.IGNORECASE)
_PY_SKIPS = frozenset({'skip', 'skipif', 'importorskip', 'xfail', 'skipIf', 'skipUnless'})
_RUST_IGNORE = re.compile(r'#\[ignore\b(?:\s*=\s*"([^"]*)")?')
_VITEST_SKIP = re.compile(
    r'\b(?:it|test|describe|suite)\.(?:skip|todo|only|skipIf)\b|\bx(?:it|describe)\s*\('
)
_SWIFT_SKIP = re.compile(r'\bXCTSkip|\bXCTExpectFailure\b|\.disabled\b|\bwithKnownIssue\b')
_KOTLIN_SKIP = re.compile(r'@Ignore\b|\bassume[A-Z]\w*\s*\(')
_LINE_COMMENT = re.compile(r'//.*$')
# Comments and string or template literals of a TypeScript file, blanked before the vitest scan (a planted source
# in a string is not a skip).
_TS_NON_CODE = re.compile(
    r"//[^\n]*|/\*.*?\*/|'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\"|`(?:\\.|[^`\\])*`", re.DOTALL
)


def python_sites(text: str) -> int:
    """Skip, xfail and importorskip sites of a Python test file."""
    if not _PY_PREFILTER.search(text):
        return 0
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return 0
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _PY_SKIPS | {'skipTest'}:
            owner = ast.unparse(node.value)
            if (owner in {'pytest', 'unittest'} or owner.endswith('pytest.mark')) or (
                owner == 'self' and node.attr == 'skipTest'
            ):
                count += 1
        elif isinstance(node, ast.Name) and node.id in {'importorskip', 'skipif'}:
            count += 1
    return count


def rust_sites(rel: str, text: str) -> int:
    """``#[ignore`` sites of a file that is not a card device file and is not a judged writer."""
    if '/tests/' in rel and check_device_tests.uses_card(text):
        return 0
    code = '\n'.join(_LINE_COMMENT.sub('', line) for line in text.splitlines())
    return sum(
        1 for m in _RUST_IGNORE.finditer(code) if not (m.group(1) or '').startswith('writer:')
    )


def _blank(match: re.Match[str]) -> str:
    return re.sub(r'[^\n]', ' ', match.group(0))


def _regex_sites(pattern: re.Pattern[str], code: str) -> int:
    return len(pattern.findall(code))


def sites_in(rel: str, text: str) -> int:
    if _test_paths.is_python_test(rel):
        return python_sites(text)
    if _test_paths.is_rust(rel):
        return rust_sites(rel, text)
    if _test_paths.is_vitest(rel):
        return _regex_sites(_VITEST_SKIP, _TS_NON_CODE.sub(_blank, text))
    if _test_paths.is_swift_test(rel):
        return _regex_sites(_SWIFT_SKIP, _source_mask.mask(text, kotlin=False))
    if _test_paths.is_kotlin_test(rel):
        return _regex_sites(_KOTLIN_SKIP, _source_mask.mask(text, kotlin=True))
    return 0


def reads(rel: str) -> bool:
    return bool(
        _test_paths.is_python_test(rel)
        or _test_paths.is_rust(rel)
        or _test_paths.is_vitest(rel)
        or _test_paths.is_swift_test(rel)
        or _test_paths.is_kotlin_test(rel)
    )


def _sites_of(root: Path, rel: str) -> int | None:
    """The skip sites of one file, or None when it cannot be read."""
    try:
        text = (root / rel).read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError):
        return None
    return sites_in(rel, text)


def scan(root: Path, only: set[str] | None = None) -> tuple[dict[str, int], list[str]]:
    found: dict[str, int] = {}
    broken: list[str] = []
    rels = [
        rel
        for rel in (sorted(only) if only is not None else _ast_scan.tracked_files(root))
        if reads(rel) and (root / rel).is_file()
    ]
    counts = _ast_scan.map_files(functools.partial(_sites_of, root), rels)
    for rel, count in zip(rels, counts, strict=True):
        if count is None:
            broken.append(rel)
        elif count:
            found[rel] = count
    return found, broken


def main(argv: list[str] | None = None) -> int:
    return int(
        _baseline.run_scan_ratchet(
            argv,
            doc=__doc__,
            baseline_path=BASELINE_PATH,
            repo_root=REPO_ROOT,
            scan=scan,
            unit='skip site(s)',
            unreadable='cannot be read',
            failure=(
                'a new skipped or ignored test; fix the test or run it in its tier, '
                'see scripts/codegen/check_test_skips.py'
            ),
            unique_reasons=True,
            scoped=_baseline.Scoped(reads=reads, scan=scan, file_of_key=lambda key: key),
        )
    )


if __name__ == '__main__':
    sys.exit(main())
