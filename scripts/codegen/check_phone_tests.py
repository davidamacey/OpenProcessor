#!/usr/bin/env python3
"""Pre-commit guard: a Swift or Kotlin test of the phone apps can fail (plan 20, G4).

A brace-matching scanner over the test sources (``_source_mask.py`` blanks comments and strings first). SwiftLint
and ktlint have no rule for "a test without an assertion", and a full grammar is more than this needs, so this is a
scanner and says so. It reads ``phone/ios/*Tests/**/*.swift`` and ``phone/android/**/src/*[Tt]est*/**/*.kt``.

Swift (``func test*`` of XCTest, ``@Test func`` of Swift Testing):

* ``no-assertion``: no ``XCTAssert*``, ``XCTFail``, ``#expect``, ``#require`` or ``Issue.record``, and no call of a
  helper of the same test target that has one.
* ``env-return``: ``guard ... environment ... else { return }`` (or an ``if`` that returns): a test that passes
  without running when a variable is unset.
* ``skip``: ``XCTSkip`` in a test whose ``Class::test`` name no line of ``scripts/dev/gate_skips.txt`` names.
* ``expect-failure``: ``XCTExpectFailure`` without ``isStrict: true``.
* ``disabled``: ``.disabled`` or ``withKnownIssue``.
* ``sleep-assert``: a ``sleep`` statement directly followed by an assertion (wait for the state instead). A sleep
  that proves nothing more happens says so: ``// settle: <what stays still>`` on the sleep line.

Kotlin (``@Test fun``): ``no-assertion`` (no ``assert*``, ``check``, ``fail``, ``verify`` or Compose ``waitUntil`` call,
and no helper of the same source set that has one; ``// smoke: <the claim>`` on a line of the test says it only proves
a call does not throw, as in the Python guard), ``assume`` (an ``assume*`` call), ``ignore`` (``@Ignore``).

There is no baseline: a violation fails. The planted cases are in ``tests/codegen/test_check_phone_tests.py``.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'dev'))
import _ast_scan
import _source_mask
import _test_paths
import gate_skips


REPO_ROOT = Path(__file__).resolve().parents[2]

_SWIFT_FUNC = re.compile(r'\bfunc\s+(\w+)')
_SWIFT_TEST_ATTR = re.compile(r'@Test\b(?:\s*\([^)]*\))?\s*(?:@\w+\s*)*(?:\w+\s+)*?func\s+(\w+)')
_SWIFT_ASSERT = re.compile(
    r'\bXCTAssert\w*\s*\(|\bXCTFail\s*\(|#expect\b|#require\b|\bIssue\.record\b'
)
_SWIFT_ENV_RETURN = re.compile(
    r'\b(?:guard|if)\b[^{};]*\benvironment\b[^{};]*(?:\belse\s*)?\{\s*return\b'
)
_SWIFT_SLEEP_ASSERT = re.compile(
    r'\b(?:u?sleep|Thread\.sleep|Task\.sleep)\s*\([^\n]*\)\s*\n\s*(?:XCTAssert\w*\s*\(|XCTFail\s*\(|#expect\b|#require\b)'
)
_SWIFT_EXPECT_FAILURE = re.compile(r'\bXCTExpectFailure\b([^\n]*)')
_KOTLIN_TEST = re.compile(
    r'@Test\b(?:\s*\([^)]*\))?\s*(?:@[\w.]+(?:\s*\([^)]*\))?\s*)*(?:\w+\s+)*?fun\s+(`[^`]+`|\w+)'
)
_KOTLIN_FUN = re.compile(r'\bfun\s+(`[^`]+`|\w+)')
_KOTLIN_ASSERT = re.compile(r'\b(?:assert\w*|check|fail|verify|expect\w*|waitUntil)\s*[({]')
_KOTLIN_ASSUME = re.compile(r'\bassume\w*\s*\(')
_KOTLIN_IGNORE = re.compile(r'@Ignore\b')
_SETTLE = re.compile(r'//\s*settle:\s*\S')
_SMOKE = re.compile(r'//\s*smoke:\s*\S')


@dataclass(frozen=True)
class Violation:
    rel: str
    line: int
    test: str
    rule: str

    def __str__(self) -> str:
        return f'{self.rel}:{self.line}: {self.test}: {self.rule}'


def _line(text: str, offset: int) -> int:
    return text.count('\n', 0, offset) + 1


def _line_text(text: str, line: int) -> str:
    return text.splitlines()[line - 1]


def _match_close(text: str, open_at: int, opener: str, closer: str) -> int:
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == opener:
            depth += 1
        elif text[i] == closer:
            depth -= 1
            if depth == 0:
                return i
    return len(text) - 1


def _body(text: str, after_name: int) -> tuple[int, int]:
    """Offsets of the body of the function whose name ends at ``after_name``: its parameters are skipped, then
    the first ``{`` (a ``= runTest {`` body of Kotlin included); an expression body ends at its line."""
    paren = text.find('(', after_name)
    if paren < 0:
        return after_name, after_name
    head_end = _match_close(text, paren, '(', ')') + 1
    brace = text.find('{', head_end)
    newline = text.find('\n', head_end)
    if brace < 0 or (
        0 <= newline < brace
        and '=' not in text[head_end:newline]
        and not text[head_end:brace].strip().startswith(('async', 'throws', '->', ':', 'suspend'))
    ):
        return head_end, newline if newline > 0 else len(text)
    return brace, _match_close(text, brace, '{', '}') + 1


def _functions(text: str, pattern: re.Pattern[str]) -> list[tuple[str, int, int, int]]:
    """``(name, line, body start, body end)`` of every function the pattern names."""
    return [
        (m.group(1), _line(text, m.start()), *_body(text, m.end())) for m in pattern.finditer(text)
    ]


def _target_of(rel: str) -> str:
    """The test target of a file: ``phone/ios/<Target>`` or the ``src/<set>`` folder of an Android module."""
    parts = rel.split('/')
    return '/'.join(parts[:3]) if parts[1] == 'ios' else '/'.join(parts[: parts.index('src') + 2])


def _helper_names(
    sources: dict[str, str], assertion: re.Pattern[str], fun: re.Pattern[str]
) -> dict[str, set[str]]:
    """Per test target, the names of functions that assert (found to a fixed point: helpers of helpers)."""
    by_target: dict[str, list[tuple[str, str]]] = {}
    for rel, text in sources.items():
        for name, _, start, end in _functions(text, fun):
            by_target.setdefault(_target_of(rel), []).append((name, text[start:end]))
    found: dict[str, set[str]] = {target: set() for target in by_target}
    changed = True
    while changed:
        changed = False
        for target, functions in by_target.items():
            for name, body in functions:
                if name not in found[target] and (
                    assertion.search(body)
                    or any(re.search(rf'\b{re.escape(h)}\s*\(', body) for h in found[target])
                ):
                    found[target].add(name)
                    changed = True
    return found


def _calls_helper(body: str, helpers: set[str]) -> bool:
    return any(re.search(rf'\b{re.escape(h)}\s*\(', body) for h in helpers)


def check_swift(
    rel: str, text: str, helpers: set[str], skips: list[gate_skips.SkipEntry]
) -> list[Violation]:
    code = _source_mask.mask(text, kotlin=False)
    found: list[Violation] = []
    classes = [
        (m.start(), m.group(1)) for m in re.finditer(r'\b(?:class|struct|extension)\s+(\w+)', code)
    ]
    tests = [
        (n, line, s, e) for n, line, s, e in _functions(code, _SWIFT_FUNC) if n.startswith('test')
    ]
    tests += _functions(code, _SWIFT_TEST_ATTR)
    for name, line, start, end in tests:
        body = code[start:end]
        owner = next((c for at, c in reversed(classes) if at < start), '')
        test_id = f'{owner}::{name}'
        if not _SWIFT_ASSERT.search(body) and not _calls_helper(body, helpers):
            found.append(Violation(rel, line, name, 'no-assertion'))
        if _SWIFT_ENV_RETURN.search(body):
            found.append(
                Violation(
                    rel, line, name, 'env-return: returns when an environment variable is unset'
                )
            )
        if 'XCTSkip' in body and not any(entry.pattern.search(test_id) for entry in skips):
            found.append(
                Violation(
                    rel,
                    line,
                    name,
                    f'skip: XCTSkip but {test_id} is in no line of scripts/dev/gate_skips.txt',
                )
            )
        found.extend(
            Violation(rel, line, name, 'expect-failure: XCTExpectFailure without isStrict: true')
            for m in _SWIFT_EXPECT_FAILURE.finditer(body)
            if 'isStrict: true' not in m.group(1)
        )
        if '.disabled' in body or 'withKnownIssue' in body:
            found.append(Violation(rel, line, name, 'disabled: .disabled or withKnownIssue'))
        found.extend(
            Violation(
                rel,
                line,
                name,
                'sleep-assert: a sleep right before an assertion; wait for the state',
            )
            for m in _SWIFT_SLEEP_ASSERT.finditer(body)
            if not _SETTLE.search(_line_text(text, _line(code, start + m.start())))
        )
    found.extend(
        Violation(rel, _line(code, m.start()), 'file', 'disabled: .disabled or withKnownIssue')
        for m in re.finditer(r'@Suite\b[^\n]*\.disabled|\.disabled\(', code)
        if not any(
            v.rule.startswith('disabled') and v.line == _line(code, m.start()) for v in found
        )
    )
    return found


def check_kotlin(rel: str, text: str, helpers: set[str]) -> list[Violation]:
    code = _source_mask.mask(text, kotlin=True)
    found = [
        Violation(rel, _line(code, m.start()), 'file', 'ignore: @Ignore')
        for m in _KOTLIN_IGNORE.finditer(code)
    ]
    for name, line, start, end in _functions(code, _KOTLIN_TEST):
        body = code[start:end]
        smoked = any(
            _SMOKE.search(row)
            for row in text.splitlines()[max(line - 2, 0) : line + body.count('\n') + 1]
        )
        if not smoked and not _KOTLIN_ASSERT.search(body) and not _calls_helper(body, helpers):
            found.append(Violation(rel, line, name, 'no-assertion'))
        if _KOTLIN_ASSUME.search(body):
            found.append(Violation(rel, line, name, 'assume: an assume call skips the test'))
    return found


def find_violations(root: Path, only: set[str] | None = None) -> tuple[list[Violation], list[str]]:
    skips = gate_skips.load_skip_list(root / 'scripts' / 'dev' / 'gate_skips.txt')
    swift: dict[str, str] = {}
    kotlin: dict[str, str] = {}
    broken: list[str] = []
    for rel in _ast_scan.tracked_files(root):
        is_swift, is_kotlin = _test_paths.is_swift_test(rel), _test_paths.is_kotlin_test(rel)
        if not (is_swift or is_kotlin):
            continue
        try:
            (swift if is_swift else kotlin)[rel] = (root / rel).read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError):
            broken.append(rel)
    swift_helpers = _helper_names(
        {r: _source_mask.mask(t, kotlin=False) for r, t in swift.items()},
        _SWIFT_ASSERT,
        _SWIFT_FUNC,
    )
    kotlin_helpers = _helper_names(
        {r: _source_mask.mask(t, kotlin=True) for r, t in kotlin.items()},
        _KOTLIN_ASSERT,
        _KOTLIN_FUN,
    )
    found: list[Violation] = []
    for rel, text in sorted(swift.items()):
        if only is None or rel in only:
            found.extend(check_swift(rel, text, swift_helpers.get(_target_of(rel), set()), skips))
    for rel, text in sorted(kotlin.items()):
        if only is None or rel in only:
            found.extend(check_kotlin(rel, text, kotlin_helpers.get(_target_of(rel), set())))
    return found, broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--root', type=Path, default=REPO_ROOT)
    parser.add_argument(
        'files', nargs='*', help='Staged files; the helpers of their target are still read.'
    )
    args = parser.parse_args(argv)
    only = {
        f for f in args.files if _test_paths.is_swift_test(f) or _test_paths.is_kotlin_test(f)
    } or None
    found, broken = find_violations(args.root, only)
    for rel in broken:
        sys.stderr.write(f'{rel}: cannot be read\n')
    for violation in found:
        sys.stderr.write(f'{violation}\n')
    if found or broken:
        sys.stderr.write(
            f'ERROR: {len(found)} phone test(s) that cannot fail or are skipped; see scripts/codegen/check_phone_tests.py\n'
        )
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
