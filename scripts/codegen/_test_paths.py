"""Where the tests of each language live; shared by the test-integrity guards (plan 20, G2, G4, G7).

One place decides "this file is a test file", so the guards that read tests never disagree on which files they read.
"""

from __future__ import annotations

import re


_PYTHON_TEST_NAME = re.compile(r'(?:^|/)(?:test_[^/]*|[^/]*_test)\.py$')
_SWIFT_TEST_FILE = re.compile(r'^phone/ios/[^/]*Tests/.*\.swift$')
_KOTLIN_TEST_FILE = re.compile(r'^phone/android/.*/src/[^/]*[Tt]est[^/]*/.*\.kt$')
_VITEST_FILE = re.compile(r'^frontend/.*\.(?:test|spec)\.ts$')


def is_python_test(rel: str) -> bool:
    """A file pytest collects: ``test_*.py`` or ``*_test.py`` inside a ``tests`` folder or the e2e suite."""
    in_tests = rel.startswith(('tests/', 'frontend/e2e/')) or '/tests/' in rel
    return in_tests and _PYTHON_TEST_NAME.search(rel) is not None


def is_swift_test(rel: str) -> bool:
    return _SWIFT_TEST_FILE.match(rel) is not None


def is_kotlin_test(rel: str) -> bool:
    return _KOTLIN_TEST_FILE.match(rel) is not None


def is_vitest(rel: str) -> bool:
    return _VITEST_FILE.match(rel) is not None and '/node_modules/' not in rel


def is_rust(rel: str) -> bool:
    return rel.startswith('engine/') and rel.endswith('.rs')
