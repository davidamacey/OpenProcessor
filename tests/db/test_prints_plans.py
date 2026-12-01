"""Plan tests of the statements of chapter 12 (prints and books), run as the application role.

Each lane appends one function per statement it adds, with its own imports
(``tests/db/_app_plan.py``; the pattern of ``tests/db/test_events_cursor.py``).
"""

from __future__ import annotations

import pytest


pytestmark = pytest.mark.db
