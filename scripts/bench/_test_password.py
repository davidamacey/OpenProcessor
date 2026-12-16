"""The one password a gate kit gives the people it makes on a test stack.

A test stack is a closed home network: the password is generic and easy to type, and one place
sets it. ``OP_TEST_PASSWORD`` overrides the default (the server refuses one shorter than
its shortest-password setting, default 8). A password a row needs to be wrong, or a new one that must
differ from the old, is made by the row itself.
"""

from __future__ import annotations

import os
from typing import Final


TEST_PASSWORD_VAR: Final = 'OP_TEST_PASSWORD'
DEFAULT_TEST_PASSWORD: Final = 'openprocessor-test'  # nosec B105  a generic test-stack password


def generic_password() -> str:
    """``OP_TEST_PASSWORD`` when set and not empty, else the generic default."""
    return os.environ.get(TEST_PASSWORD_VAR) or DEFAULT_TEST_PASSWORD
