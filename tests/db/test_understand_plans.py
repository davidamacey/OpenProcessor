"""Plans of the statements chapter 10 adds (pending the wave run: needs PostgreSQL 18).

Each lane appends one function for each statement it adds. Every plan is explained as the application
role under row-level security (``_app_plan``) and must name its index, hold no JIT section and no
sequential scan of a large table.
"""

from __future__ import annotations

import pytest
from _app_plan import app_explain, as_app


pytestmark = pytest.mark.db

__all__ = ['app_explain', 'as_app']
