"""The pytest plugin of the skip policy: under `OP_GATE_STRICT=1` an unlisted skip is a failure.

Plan 20, decision 1: the only legitimate skip is one whose test passes in another tier of the same round,
written as a `covered-by:<tier>` line of `scripts/dev/gate_skips.txt`. Without the variable nothing here
acts, so a developer's quick run is unchanged. With it:

* a test-level skip (`pytest.skip`, `skipif`, `importorskip` inside a test or a fixture) whose
  `<test id> <reason>` matches no line is reported as a failure `unlisted skip: <id> <reason>`;
* a module-level skip (`pytest.importorskip` or `pytest.skip(allow_module_level=True)` at import) is
  reported as a collection error with the same text;
* a regeneration switch of a golden file (`REGENERATE`, `OP_REGEN_*`, `OP_REGENERATE_*`) that is set ends
  the session before it starts: a run that rewrites its own expected values proves nothing.

An `xfail` is not a skip and is left alone (the skip and ignore ratchet counts it).

How it hooks: `pytest_runtest_makereport` and `pytest_make_collect_report` are hook wrappers
(https://docs.pytest.org/en/stable/how-to/writing_hook_functions.html: a generator that yields once and
returns the report) that change the outcome of a skipped report; the outcome and the long report are
plain attributes of `TestReport`/`CollectReport`
(https://docs.pytest.org/en/stable/reference/reference.html#testreport). The junit file then shows a
failure or an error, never `<skipped>`
(https://docs.pytest.org/en/stable/how-to/output.html#creating-junitxml-format-files).

The plugin is loaded by path (`scripts/dev` is no package): `tests/_gate_plugin.py` re-exports the hooks
for `tests/conftest.py` (`pytest_plugins`) and `frontend/e2e/conftest.py` does the same.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import gate_skips
import pytest


STRICT_ENV: Final = 'OP_GATE_STRICT'
REGEN_SWITCH: Final = re.compile(r'^(REGENERATE|OP_REGEN(ERATE)?_[A-Z0-9_]+)$')
SKIPS_INI: Final = 'gate_skips_file'
_ENTRIES_KEY: Final = pytest.StashKey[list[gate_skips.SkipEntry]]()


def strict_on() -> bool:
    return os.environ.get(STRICT_ENV) == '1'


def regeneration_switches(environ: Mapping[str, str]) -> list[str]:
    """The names of the golden-file regeneration switches that are set (to anything but empty)."""
    return sorted(k for k, v in environ.items() if REGEN_SWITCH.match(k) and v)


def _entries(config: pytest.Config) -> list[gate_skips.SkipEntry]:
    if _ENTRIES_KEY not in config.stash:
        named = str(config.getini(SKIPS_INI))
        config.stash[_ENTRIES_KEY] = gate_skips.load_skip_list(
            Path(named) if named else gate_skips.DEFAULT_SKIPS
        )
    return config.stash[_ENTRIES_KEY]


def _skip_reason(longrepr: Any) -> str:
    """A skip report's longrepr is `(path, line, 'Skipped: <reason>')`."""
    text = longrepr[2] if isinstance(longrepr, tuple) and len(longrepr) == 3 else str(longrepr)
    return str(text).removeprefix('Skipped: ')


def _unlisted(config: pytest.Config, test_id: str, reason: str) -> str:
    """The failure text when the skip is on no line; '' when it is listed."""
    if gate_skips.skip_allowed(_entries(config), test_id, reason):
        return ''
    return (
        f'unlisted skip: {test_id} {reason} (a skip needs a covered-by line in '
        'scripts/dev/gate_skips.txt, and only when another tier runs this test)'
    )


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini(
        SKIPS_INI, 'the skip list the strict mode reads (default scripts/dev/gate_skips.txt)'
    )


def pytest_configure() -> None:
    if not strict_on():
        return
    set_switches = regeneration_switches(os.environ)
    if set_switches:
        raise pytest.UsageError(
            f'{STRICT_ENV}=1: a golden-file regeneration switch is set ({", ".join(set_switches)}); '
            'unset it: a run that rewrites its own expected values proves nothing'
        )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item) -> Any:
    report = yield
    if strict_on() and report.skipped and not hasattr(report, 'wasxfail'):
        failure = _unlisted(item.config, item.nodeid, _skip_reason(report.longrepr))
        if failure:
            report.outcome = 'failed'
            report.longrepr = failure
    return report


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Any:
    report = yield
    if strict_on() and report.skipped:
        failure = _unlisted(collector.config, collector.nodeid, _skip_reason(report.longrepr))
        if failure:
            report.outcome = 'failed'
            report.longrepr = failure
    return report
