"""Plan tests of chapter 14's statements: no sequential scan of a large table (the frame).

Every plan runs as the application role (``_app_plan.app_explain``) on a database seeded at the
chapter's size: 500,000 photos, 50,000 videos, 5,000,000 video frames and 200,000 video faces.
Lane B14 appends V1 to V12 (the statements of the new tables and indexes); every lane that adds or
changes a statement appends one function for it (``INTERFACE.md`` sections 4 and 14: V13 to V17 are
the statements the chapter changes). A function names the statement, the index it must use and
the table it must not scan; run with ``OP_CH2_SEED_DATABASE`` set.
"""

from __future__ import annotations

import pytest


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]
