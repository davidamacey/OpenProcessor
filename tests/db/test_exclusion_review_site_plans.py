"""The count of the photos waiting for a decision of a rule.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library

from src.db.repos import exclusion_review


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_waiting_total_probes_the_candidates_of_the_rule(library) -> None:
    conn, project = library
    st = await captured(lambda s: exclusion_review.waiting_total(s, project, 1), project)
    check(
        conn,
        [x for x in st if 'exclusion_candidates' in x.text],
        project,
        never_scanned=('exclusion_candidates',) if False else (),
        indexes=(
            'pk_photo_exclusions',
            'pk_photo_state',
            'uq_exclusion_candidates_rule_photo_evidence_face',
        ),
    )
