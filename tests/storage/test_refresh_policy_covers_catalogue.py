"""Every erasure-catalogue table has one refresh decision, and no decision names another table.

docs/design/changed_file_same_photo_plan.md, section 5: a table added to the catalogue is added here
in the same change, so a photo edited in place never leaves a table unconsidered.
"""

from __future__ import annotations

from typing import get_args

from src.domain import photo_refresh as pr
from src.services.erasure.catalogue import CATALOGUE


def test_the_policy_names_exactly_the_catalogue_tables() -> None:
    catalogue = {e.table for e in CATALOGUE}
    policy = set(pr.REFRESH_POLICY)
    assert sorted(catalogue - policy) == [], 'catalogue tables with no refresh decision'
    assert sorted(policy - catalogue) == [], 'refresh decisions for tables not in the catalogue'


def test_every_decision_is_one_of_the_five() -> None:
    allowed = set(get_args(pr.RefreshDecision))
    assert allowed == {'keep', 'refresh', 'rederive', 'follow', 'na'}
    assert set(pr.REFRESH_POLICY.values()) <= allowed


def test_the_decisions_the_plan_names() -> None:
    p = pr.REFRESH_POLICY
    assert p['photos'] == 'refresh'
    assert p['library_health_findings'] == 'refresh'
    assert p['claims'] == 'keep'
    assert p['photo_state'] == 'follow'
    assert p['faces'] == 'follow'
    assert p['face_state'] == 'follow'
    assert p['photo_signals'] == 'rederive'
    assert p['analysis_ledger'] == 'rederive'
    assert p['photo_files'] == 'follow'
    assert p['library_videos'] == 'na'
    assert p['erasure_jobs'] == 'na'
    assert p['entities'] == 'keep'
