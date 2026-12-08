"""The live tier's gate mode (`OP_E2E_GATE=1`): the repository's one helper, loaded by path.

`skip_unless_seeded(reason)` replaces `pytest.skip(reason)` in a test that needs seeded data; under
the gate it is a RED unless `scripts/dev/gate_skips.txt` names the skip.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


_HELPER = Path(__file__).resolve().parents[2] / 'scripts' / 'dev' / 'gate_pytest.py'
_spec = importlib.util.spec_from_file_location('gate_pytest', _HELPER)
assert _spec is not None
assert _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
skip_unless_seeded = _module.skip_unless_seeded
