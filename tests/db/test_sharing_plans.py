"""Query plans of chapter 15 (sharing), as the application role, at the sizes of the chapter's gate row.

A frame only: each lane that writes a statement of ``INTERFACE.md`` section 4 (S1 to S21) appends one
function here, in the pattern of ``test_events_cursor.py``: bind the scope as the application role with
``_app_plan.app_explain`` (a plan read as the owner role carries no row-security quals), assert the
index named in the table is used and that no plan has a ``JIT`` section.
"""

from __future__ import annotations

import pytest


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]
