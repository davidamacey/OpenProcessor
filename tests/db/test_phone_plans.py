"""Plans of the statements chapter 16 adds (pending the wave run: needs PostgreSQL 18).

Each lane appends one function for each statement it adds (S1 to S11 of the chapter's interface), with
its own imports. Every plan is explained as the application role under row-level security
(``_app_plan``) and must name its index, hold no JIT section and no sequential scan of a large table.
"""

from __future__ import annotations

import pytest


pytestmark = pytest.mark.db
