"""The strict skip policy as a pytest plugin of this suite (`tests/conftest.py` names it in `pytest_plugins`).

The plugin itself is `scripts/dev/gate_pytest.py`; `scripts/dev` is no package, so it is loaded by path (as
`frontend/e2e/conftest.py` does for its own venv) and its hooks are re-exported here, where pytest finds
them by name. Under `OP_GATE_STRICT=1` an unlisted skip is a failure; without it nothing changes.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_DEV = Path(__file__).resolve().parents[1] / 'scripts' / 'dev'
sys.path.insert(
    0, str(_DEV)
)  # gate_pytest imports gate_skips by name, as the scripts of this folder do
_spec = importlib.util.spec_from_file_location('gate_pytest', _DEV / 'gate_pytest.py')
assert _spec is not None
assert _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
sys.modules['gate_pytest'] = _module
_spec.loader.exec_module(_module)

pytest_addoption = _module.pytest_addoption
pytest_configure = _module.pytest_configure
pytest_make_collect_report = _module.pytest_make_collect_report
pytest_runtest_makereport = _module.pytest_runtest_makereport
