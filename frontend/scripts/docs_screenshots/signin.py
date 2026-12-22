"""Sign-in of the screenshot capture, through the readers every live tool uses: the owner's key or
session (frontend/e2e/fixtures/live_auth.py) and the trust of an install's own certificate
(frontend/e2e/fixtures/ca_trust.py). Both use the standard library only and are loaded by path."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from types import ModuleType


_FIXTURES = Path(__file__).resolve().parents[2] / 'e2e' / 'fixtures'


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _FIXTURES / f'{name}.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


live_auth = _load('live_auth')
ca_trust = _load('ca_trust')

LOGIN_NEEDED = (
    'this install requires sign-in: set OP_LIVE_OWNER_EMAIL and OP_LIVE_OWNER_PASSWORD_FILE '
    '(or OP_LIVE_SESSION_FILE); a browser cannot send an API key'
)
