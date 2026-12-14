#!/usr/bin/env python3
"""Guard: a device test of the Rust engine never passes by not running.

A device test needs a card and often data that is not in the repository. Cargo has no runtime
"skip": a test that returns early is reported as passed, and a gate that runs it shows green for a
path that never ran (the G1 baseline of 13 Dec 2026: about 167 device tests finished in 0.00 s,
because ``CUDAKIT_REQUIRE_GPU`` was unset and each one returned). The rule (``gpu_parity::inputs``):

1. A device test file reads no environment variable directly. Every input (``OP_*``) and the switch
   ``CUDAKIT_REQUIRE_GPU`` come through ``gpu_parity::inputs``, whose ``required`` panics with
   ``missing input <VAR>: <what it is>`` and whose ``require_gpu_switch`` panics unless the switch
   is ``1``.
2. No test file of a card crate has ``eprintln!("skipping ...")``: nothing returns early for a missing
   input, a missing tool or a card that is too old; a test that cannot run on the host fails.
3. Every ``#[test]`` of a card test file is ``#[ignore]``d, so ``cargo test`` reports it as ignored
   and never as passed; ``scripts/test/gpu_device_tests.sh`` runs them all, with the switch on. A test
   of such a file that runs on the host says ``// not a device test: <reason>`` on the line above
   ``#[test]`` instead.

A device test file is one under ``engine/crates/*/tests`` that mentions the switch, the helper, the
``gpu-tests`` feature, or reads an ``OP_`` variable (the real inputs of a device test). The host tests
of a card crate (lowering, fixtures, references) are not device tests and are not checked. The server crates
(``op_*``) are checked the same way: their real-input tests read through ``gpu_parity::inputs``, a dev-dependency
their layering rows list (the crate is CUDA-free: ``half``, ``serde``, ``thiserror``, ``toml``).

4. Every ``#[ignore]`` of the engine crates (tests and sources) carries a reason: ``#[ignore = "..."]``.
5. A ``#[test]`` that prints and asserts nothing (no ``assert*!``, ``panic!``, ``unreachable!``, and no call of a
   function of the file that has one) proves nothing: a timing table is a bench (``benches/``,
   ``harness = false``). The one exception is a real-weights writer, whose ignore reason names the script that
   judges its output and the tier that runs it: ``#[ignore = "writer: judged by <script> (tier <tier>)"]``. The
   script must exist and the tier must be in ``scripts/test/tiers.toml``; that check covers every writer. A
   test that is only the child process of another test (it prints for its parent) says ``// child of a test: <why>``
   above ``#[test]``. A call of an asserting function of any engine file (``gpu_parity::compare``) counts.

``#[ignore]`` outside a card file is not a violation here: a skipped test is counted per file by
``check_test_skips.py`` (a baseline that only shrinks) and judged by the test round.

The print-only tests that existed when rule 5 landed are in ``baselines/device_print_only.txt`` (``path::test``
with a reason, only shrinks: each becomes a bench); any other violation fails. Run ``--self-test`` to prove the rules catch each case.
"""

from __future__ import annotations

import argparse
import functools
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CRATES = REPO_ROOT / 'engine' / 'crates'
PRINT_ONLY_BASELINE = REPO_ROOT / 'scripts' / 'codegen' / 'baselines' / 'device_print_only.txt'

# Markers of a file that uses the card: its tests must be ``#[ignore]``d.
_CARD_MARKERS = (
    'CUDAKIT_REQUIRE_GPU',
    'require_gpu_switch',
    'feature = "gpu-tests"',
    '= card();',
    '= open()?;',
)
# Markers of a file that reads real inputs (a card is not needed): its reads go through the helper.
_INPUT_MARKERS = ('gpu_parity::inputs',)
_OP_READ = re.compile(r'\benv::var(?:_os)?\s*\(\s*"OP_')
# A test of a card file that runs on the host says so, with the reason, on the line above ``#[test]``.
_HOST_NOTE = re.compile(r'^\s*// not a device test: \S')
# A ``#[test]`` that is only the child process of another test (it prints for its parent) says so above ``#[test]``.
_PRINT_ONLY_LINE = re.compile(r'^([^:]+):\d+: a test that prints and asserts nothing \((\w+)\)')
_HELPER_NOTE = re.compile(r'^\s*// child of a test: \S')

_ENV_READ = re.compile(r'\benv::var(?:_os)?\s*\(')
_SKIP = re.compile(r'eprintln!\s*\(\s*"skipping')
_BARE_IGNORE = re.compile(r'^\s*#\[ignore\]', re.MULTILINE)
_TEST = re.compile(r'^\s*#\[test\]', re.MULTILINE)
_ATTR = re.compile(r'^\s*#\[')
_PRINT = re.compile(r'\b(?:e?print(?:ln)?)!')
_ASSERT = re.compile(r'\b(?:debug_)?assert\w*!|\bpanic!|\bunreachable!')
_WRITER = re.compile(r'#\[ignore\s*=\s*"writer:([^"]*)"')
_JUDGE = re.compile(r'judged by (\S+) \(tier ([a-z0-9][a-z0-9-]*)\)')
_FN = re.compile(r'\bfn\s+(\w+)')
_CHAR = re.compile(r"'(?:\\.|[^\\'])'")


def _strip_comments(text: str) -> str:
    """Drop ``//`` comments (doc comments and examples name variables without reading them)."""
    return '\n'.join(re.sub(r'//.*$', '', line) for line in text.splitlines())


_LITERAL = re.compile(
    r'//[^\n]*|/\*.*?\*/|(?P<raw>r(?P<hashes>#*)").*?"(?P=hashes)|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\\\'])\'',
    re.DOTALL,
)


def _blank(match: re.Match[str]) -> str:
    text = match.group(0)
    blanked = re.sub(r'[^\n]', ' ', text)
    if text[0] in '"\'':  # keep the quotes of a literal: its content is blank, its place is not
        return text[0] + blanked[1:-1] + text[-1]
    return blanked


def _mask(text: str) -> str:
    """The text with comments and the content of string and char literals blanked (offsets kept), so braces and
    macro names are read from code only."""
    return _LITERAL.sub(_blank, text)


def _block(code: str, start: int) -> str:
    """The text of the first ``{ ... }`` block at or after ``start`` (braces matched)."""
    open_at = code.find('{', start)
    if open_at < 0:
        return ''
    depth = 0
    for i in range(open_at, len(code)):
        depth += (code[i] == '{') - (code[i] == '}')
        if depth == 0:
            return code[open_at : i + 1]
    return code[open_at:]


def _asserting_fns(code: str) -> set[str]:
    return {m.group(1) for m in _FN.finditer(code) if _ASSERT.search(_block(code, m.end()))}


@functools.cache
def _workspace_asserting_fns() -> frozenset[str]:
    """Names of the test-support functions of the engine workspace that assert (a test may assert through a helper
    of another file: ``gpu_parity``, a ``support`` module under ``tests/``). Matched by name, not by path; the
    product code of ``src/`` is not a test helper."""
    names: set[str] = set()
    for path in [*CRATES.glob('*/tests/**/*.rs'), *CRATES.glob('gpu_parity/src/**/*.rs')]:
        names |= _asserting_fns(_mask(path.read_text(encoding='utf-8')))
    return frozenset(names)


def print_only_tests(text: str) -> list[tuple[int, str]]:
    """``(line, name)`` of the ``#[test]`` functions that print and assert nothing and are not judged writers."""
    code = _mask(text)
    asserting = _asserting_fns(code)
    lines = text.splitlines()
    found: list[tuple[int, str]] = []
    workspace: frozenset[str] | None = None
    for m in re.finditer(r'#\[test\]', code):
        fn = _FN.search(code, m.end())
        if fn is None:
            continue
        body = _block(code, fn.end())
        if not _PRINT.search(body) or _ASSERT.search(body):
            continue
        if any(re.search(rf'\b{re.escape(name)}\s*\(', body) for name in asserting - {fn.group(1)}):
            continue
        workspace = _workspace_asserting_fns() if workspace is None else workspace
        if any(re.search(rf'\b{re.escape(name)}\s*\(', body) for name in workspace - {fn.group(1)}):
            continue
        number = code.count('\n', 0, m.start()) + 1
        if number > 1 and _HELPER_NOTE.match(lines[number - 2]):
            continue
        attrs = ' '.join(lines[number - 1 : code.count('\n', 0, fn.start()) + 1])
        if _WRITER.search(attrs):
            continue
        found.append((code.count('\n', 0, fn.start()) + 1, fn.group(1)))
    return found


def writer_problems(text: str) -> list[tuple[int, str]]:
    """``(line, problem)`` of writer ignores whose judge script or tier does not exist."""
    problems: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), 1):
        writer = _WRITER.search(line)
        if writer is None:
            continue
        judge = _JUDGE.search(writer.group(1))
        if judge is None:
            problems.append((number, 'a writer ignore must say "judged by <script> (tier <tier>)"'))
        elif not (REPO_ROOT / judge.group(1)).is_file():
            problems.append(
                (
                    number,
                    f'the judge {judge.group(1)} of this writer is not a file of the repository',
                )
            )
        elif judge.group(2) not in _tier_names():
            problems.append(
                (
                    number,
                    f'the tier {judge.group(2)} of this writer is not in scripts/test/tiers.toml',
                )
            )
    return problems


def _tier_names() -> set[str]:
    sys.path.insert(0, str(REPO_ROOT / 'scripts' / 'test'))
    import tiers

    return {t.name for t in tiers.load(REPO_ROOT / 'scripts' / 'test' / 'tiers.toml')}


def uses_card(text: str) -> bool:
    code = _strip_comments(text)
    return any(marker in code for marker in _CARD_MARKERS)


def reads_inputs(text: str) -> bool:
    code = _strip_comments(text)
    return any(marker in code for marker in _INPUT_MARKERS) or bool(_OP_READ.search(code))


def unignored_tests(text: str) -> list[int]:
    """Lines of the ``#[test]`` functions that carry no ``#[ignore]`` attribute and no host note."""
    lines = text.splitlines()
    bad: list[int] = []
    for number, line in enumerate(lines):
        if not _TEST.match(line):
            continue
        if number > 0 and _HOST_NOTE.match(lines[number - 1]):
            continue
        attrs = [line]
        probe = number + 1
        while probe < len(lines) and _ATTR.match(lines[probe]):
            attrs.append(lines[probe])
            probe += 1
        if not any('#[ignore' in a for a in attrs):
            bad.append(number + 1)
    return bad


def check_text(path: Path, text: str) -> list[str]:
    """The violations of one device test file."""
    code = _strip_comments(text)
    found: list[str] = []
    found.extend(
        f'{path}:{code[: m.start()].count(chr(10)) + 1}: #[ignore] without a reason; write #[ignore = "..."]'
        for m in _BARE_IGNORE.finditer(code)
    )
    found.extend(
        f'{path}:{number}: a test that prints and asserts nothing ({name}); make it a bench, a judged writer, or note "// child of a test: <why>"'
        for number, name in print_only_tests(text)
    )
    found.extend(f'{path}:{number}: {problem}' for number, problem in writer_problems(text))
    card = uses_card(text)
    reads = card or reads_inputs(text)
    for number, line in enumerate(code.splitlines(), 1):
        if reads and _ENV_READ.search(line):
            found.append(f'{path}:{number}: reads the environment directly; use gpu_parity::inputs')
        if _SKIP.search(line):
            found.append(f'{path}:{number}: returns early ("skipping"); fail it instead')
    if not card:
        return found
    found.extend(
        f'{path}:{n}: a device test is not #[ignore]d: cargo would report it as passed without a card'
        for n in unignored_tests(text)
    )
    return found


def scan() -> list[str]:
    found: list[str] = []
    for path in sorted(CRATES.glob('*/src/**/*.rs')):
        code = _strip_comments(path.read_text(encoding='utf-8'))
        found.extend(
            f'{path.relative_to(REPO_ROOT)}:{code[: m.start()].count(chr(10)) + 1}: '
            '#[ignore] without a reason; write #[ignore = "..."]'
            for m in _BARE_IGNORE.finditer(code)
        )
    for path in sorted(CRATES.glob('*/tests/**/*.rs')):
        crate = path.relative_to(CRATES).parts[0]
        if crate == 'gpu_parity':
            continue  # gpu_parity tests the helper itself
        found.extend(check_text(path.relative_to(REPO_ROOT), path.read_text(encoding='utf-8')))
    return _without_baselined_print_only(found)


def _without_baselined_print_only(found: list[str]) -> list[str]:
    """Drop the print-only tests the baseline holds (``path::test``, only shrinks) and report stale entries."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _baseline

    baseline = _baseline.load(PRINT_ONLY_BASELINE)
    seen: set[str] = set()
    kept: list[str] = []
    for line in found:
        match = _PRINT_ONLY_LINE.match(line)
        key = f'{match.group(1)}::{match.group(2)}' if match else ''
        if key in baseline:
            seen.add(key)
        else:
            kept.append(line)
    kept.extend(
        f'{PRINT_ONLY_BASELINE.relative_to(REPO_ROOT)}: stale entry {key}: the test no longer prints without asserting'
        for key in sorted(set(baseline) - seen)
    )
    return kept


def _self_test() -> int:
    fake = CRATES / 'yolors' / 'tests' / 'x.rs'
    cases = {
        'a direct env read': ('#[test]\n#[ignore = "x"]\nfn a() { std::env::var("OP_X"); }', 1),
        'a skip print': (
            '#[test]\n#[ignore = "x"]\nfn a() { eprintln!("skipping: y"); assert!(true); }',
            1,
        ),
        'a test that is not ignored': (
            '#[test]\nfn a() { let c = card(); }\n// = card();\nlet c = card(); let d = card(); let _ = gpu_parity::inputs::optional("X");',
            1,
        ),
        'a host test with its note': (
            'let c = card();\n// not a device test: planned on the host\n#[test]\nfn a() {}',
            0,
        ),
        'a bare ignore': ('#[test]\n#[ignore]\nfn a() {}', 1),
        'a print-only test': ('#[test]\n#[ignore = "x"]\nfn a() { println!("t {}", 1); }', 1),
        'a print-only test judged as a writer': (
            (
                '#[test]\n#[ignore = "writer: judged by scripts/native_parity/real_compare.py (tier native-parity-real)"]\n'
                'fn a() { println!("t {}", 1); }'
            ),
            0,
        ),
        'a writer without a judge': (
            '#[test]\n#[ignore = "writer: judged by nothing.py (tier native-parity-real)"]\nfn a() { assert!(true); }',
            1,
        ),
        'a writer with an unknown tier': (
            '#[test]\n#[ignore = "writer: judged by scripts/native_parity/real_compare.py (tier no-such-tier)"]\nfn a() { assert!(true); }',
            1,
        ),
        'a printing child of another test': (
            '// child of a test: prints its reading for the parent\n#[test]\nfn a() { println!("t"); }',
            0,
        ),
        'a printing test that asserts': (
            '#[test]\n#[ignore = "x"]\nfn a() { println!("t"); assert_eq!(1, 1); }',
            0,
        ),
        'a printing test that calls an asserting helper': (
            'fn check() { assert!(true); }\n#[test]\n#[ignore = "x"]\nfn a() { println!("t"); check(); }',
            0,
        ),
        'a print in a string or comment': (
            '#[test]\n#[ignore = "x"]\nfn a() { let _s = "println!(1)"; // println!(2)\n }',
            0,
        ),
        'a clean file': ('#[test]\n#[ignore = "x"]\nfn a() { let v = required("OP_X", "w"); }', 0),
        'a comment naming the variable': (
            '// std::env::var("OP_X")\n#[test]\n#[ignore = "x"]\nfn a() {}',
            0,
        ),
    }
    failed = 0
    for name, (text, want) in cases.items():
        got = len(check_text(fake, text))
        status = 'ok' if got == want else 'FAILED'
        failed += got != want
        print(f'self-test {name}: {got} violation(s), want {want}: {status}')
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    parser.add_argument('--self-test', action='store_true', help='prove the rules catch each case')
    args = parser.parse_args()
    if args.self_test:
        return _self_test()
    found = scan()
    for line in found:
        print(line)
    if found:
        print(
            f'{len(found)} device test violation(s): see scripts/codegen/check_device_tests.py',
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
