"""Exclude and restore on claims: what each builder writes for an item as the person saw it."""

from __future__ import annotations

from curation.seen_fakes import seen
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import Excluded
from src.services.curation.exclusion import exclude_builder, restore_builder


def test_exclude_writes_one_excluded_claim_with_the_reason_even_on_an_excluded_item() -> None:
    for item in (seen(), seen(excluded=True, excluded_reason='ignore')):
        act = exclude_builder('blurry', 'op-1')(item)
        [claim] = act.claims
        assert claim.kind is ClaimKind.EXCLUDED
        assert claim.payload == Excluded(reason='blurry')
        assert claim.op_id == 'op-1'


def test_restore_writes_a_restored_claim_for_an_excluded_item_only() -> None:
    [claim] = restore_builder('op-2')(seen(excluded=True, excluded_reason='ignore')).claims
    assert claim.kind is ClaimKind.RESTORED
    assert restore_builder('op-2')(seen()).empty
