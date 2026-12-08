#!/usr/bin/env python3
"""Render ``contracts/json/maintenance_file.json``: what the maintenance file holds and what each level refuses.

``src/domain/maintenance.py`` stays the one definition (the file model, the allow lists, the words of the
state a process invents when it cannot read the file). The Rust front embeds this file at build time
(``engine/crates/op_api``, module ``middleware::maintenance``), so it holds no allow list and no words of its own.
``--check`` exits 1 when the committed file differs from what the module renders (a pre-commit hook).

Usage:

    .venv/bin/python scripts/codegen/maintenance_contract.py          # write
    .venv/bin/python scripts/codegen/maintenance_contract.py --check  # drift check
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from _case_file import run


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'contracts' / 'json' / 'maintenance_file.json'
SCRIPT_REL = 'scripts/codegen/maintenance_contract.py'
SOURCE_REL = 'src/domain/maintenance.py'
REFUSED_STATUS = 503


def render() -> str:
    """The file's text for the module as it stands."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.domain import maintenance as m  # needs the app's dependencies: run with the venv

    document = {
        'generated_by': SCRIPT_REL,
        'source': SOURCE_REL,
        'refusal': {
            'status': REFUSED_STATUS,
            'error': m.ERROR_CODE,
            'retry_after_s': m.RETRY_AFTER_S,
        },
        'reread_s': m.REREAD_S,
        'read_only': {'allowed_methods': list(m.READ_METHODS)},
        'offline': {
            'allowed': [
                {'path': a.path, 'methods': list(a.methods), 'below': a.below}
                for a in m.OFFLINE_ALLOWED
            ]
        },
        'unreadable': m.unreadable_state().model_dump(mode='json'),
        'journal_last_step': m.STEPS_TOTAL,
        'schema': m.MaintenanceFile.model_json_schema(),
    }
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + '\n'


def main(argv: list[str] | None = None) -> int:
    code: int = run(argv, doc=__doc__, script=SCRIPT_REL, out=OUT, render=render)
    return code


if __name__ == '__main__':
    sys.exit(main())
