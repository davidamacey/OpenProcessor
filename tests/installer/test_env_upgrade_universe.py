"""Every setting of the 0.7.0 template has exactly one upgrade rule, and the upgrade ledger says which.

The other upgrade tests walk the retired lists, so a 0.7.0 name nobody listed is invisible to them: it stays in
``.env`` and silently does nothing. This one walks the 0.7.0 names themselves
(``fixtures/v070_env_keys.txt``, ``git show v0.7.0:env.template``).
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

from installer_harness import REPO_ROOT


_SPEC = importlib.util.spec_from_file_location(
    'env_keyset_diff', REPO_ROOT / 'scripts' / 'release' / 'env_keyset_diff.py'
)
assert _SPEC is not None
assert _SPEC.loader is not None
keyset: Any = importlib.util.module_from_spec(_SPEC)
sys.modules['env_keyset_diff'] = keyset
_SPEC.loader.exec_module(keyset)

LEDGER = REPO_ROOT / 'docs' / 'releases' / 'upgrade_0.7.0_to_0.8.0.md'
BEGIN = '<!-- settings-table:begin -->\n'
END = '<!-- settings-table:end -->\n'
JOB_SETTINGS = (
    'OP_DB_SSLROOTCERT',
    'OP_JOB_DRAIN_S',
    'OP_JOB_MAX_RUNNING',
    'OP_JOB_POLL_INTERVAL_S',
)


def test_every_v070_setting_has_exactly_one_upgrade_rule() -> None:
    names = keyset.v070_names()
    assert len(names) == 488
    assert len(set(names)) == 488
    rules = keyset.classify(names)
    wrong = {
        name: [kind for kind, _ in claims] for name, claims in rules.items() if len(claims) != 1
    }
    assert not wrong
    kinds = {name: claims[0][0] for name, claims in rules.items()}
    assert {kinds[name] for name in JOB_SETTINGS} == {'drop'}
    assert kinds['OP_E2E_GATE'] == 'not a setting'
    assert kinds['OP_TRITON_PRELOAD'] == 'rename + reset'
    assert kinds['OP_TRITON_ON_DEMAND'] == 'rename'


def test_the_settings_section_of_the_upgrade_ledger_is_current() -> None:
    text = LEDGER.read_text(encoding='utf-8')
    assert BEGIN in text, 'the ledger has no settings table'
    assert END in text
    assert text.split(BEGIN, 1)[1].split(END, 1)[0] == keyset.table(), (
        'stale: paste the output of scripts/release/env_keyset_diff.py --table between the markers'
    )
