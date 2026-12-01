"""Plans of the statements chapter 17 adds (pending the wave run: needs PostgreSQL 18).

Each lane appends one function for each statement it adds (H1 to H6 of the chapter's interface, section 4),
with its own imports: H1 the hints of a page of photos, H2 the upsert of a batch of hints, H3 the memories
that want a draft for a device, H4 the draft of a memory, H5 the ``hdr_kind`` of a page of photos (inside
chapter 16's S2), H6 the shared albums a principal may read. Every plan is explained as the application
role under row-level security (``_app_plan``) at 500,000 photos (``OP_CH2_SEED_DATABASE``) and must name
its index, hold no JIT section and no sequential scan of a large table.
"""

from __future__ import annotations

import pytest


pytestmark = pytest.mark.db
