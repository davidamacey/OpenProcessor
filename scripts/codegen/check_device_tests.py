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
of a card crate (lowering, fixtures, references) are not device tests and are not checked, nor are the
server crates (``op_*``): their real-input tests move to ``gpu_parity::inputs`` in lane v8-ti-rust, which adds
``gpu_parity`` to their layering rows (the crate is CUDA-free: ``half``, ``serde``, ``thiserror``, ``toml``).

4. Every ``#[ignore]`` of the engine crates (tests and sources) carries a reason: ``#[ignore = "..."]``.

There is no baseline: a violation fails. Run ``--self-test`` to prove the rules catch each case.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CRATES = REPO_ROOT / 'engine' / 'crates'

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

_ENV_READ = re.compile(r'\benv::var(?:_os)?\s*\(')
_SKIP = re.compile(r'eprintln!\s*\(\s*"skipping')
_BARE_IGNORE = re.compile(r'^\s*#\[ignore\]', re.MULTILINE)
_TEST = re.compile(r'^\s*#\[test\]', re.MULTILINE)
_ATTR = re.compile(r'^\s*#\[')


def _strip_comments(text: str) -> str:
    """Drop ``//`` comments (doc comments and examples name variables without reading them)."""
    return '\n'.join(re.sub(r'//.*$', '', line) for line in text.splitlines())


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
    card = uses_card(text)
    for number, line in enumerate(code.splitlines(), 1):
        if (card or reads_inputs(text)) and _ENV_READ.search(line):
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
        if crate.startswith('op_') or crate == 'gpu_parity':
            continue  # op_*: converted by lane v8-ti-rust; gpu_parity tests the helper itself
        found.extend(check_text(path.relative_to(REPO_ROOT), path.read_text(encoding='utf-8')))
    return found


def _self_test() -> int:
    fake = CRATES / 'yolors' / 'tests' / 'x.rs'
    cases = {
        'a direct env read': ('#[test]\n#[ignore = "x"]\nfn a() { std::env::var("OP_X"); }', 1),
        'a skip print': ('#[test]\n#[ignore = "x"]\nfn a() { eprintln!("skipping: y"); }', 1),
        'a test that is not ignored': (
            '#[test]\nfn a() { let c = card(); }\n// = card();\nlet c = card(); let d = card(); let _ = gpu_parity::inputs::optional("X");',
            1,
        ),
        'a host test with its note': (
            'let c = card();\n// not a device test: planned on the host\n#[test]\nfn a() {}',
            0,
        ),
        'a bare ignore': ('#[test]\n#[ignore]\nfn a() {}', 1),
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
