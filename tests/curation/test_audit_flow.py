"""The accuracy audit's marks: the claim the draw writes and when an item is left alone.

The draw's candidate scan, the queue and the report over a real record are in
``tests/db/test_audit_reads.py``; the verdict of a later human label is the fold's (``tests/domain``).
"""

from __future__ import annotations

from typing import Any

import pytest

from curation.seen_fakes import seen
from src.domain.claim_payloads import AuditSampled
from src.services.curation import audit


@pytest.mark.parametrize(
    'change',
    [
        {'class_validated': True},
        {'holdout': True},
        {'class_source': 'human'},
        {'audit_sample': True},
        {'class_name': None},
        {'detector_class_name': None},
    ],
)
def test_an_item_that_is_decided_drawn_or_without_an_answer_is_not_marked(
    change: dict[str, Any],
) -> None:
    open_item = {'class_name': 'car', 'class_source': 'vlm', 'detector_class_name': 'car'}
    assert not audit.audit_builder('audit-1', 'op-1')(seen(**open_item)).empty
    assert audit.audit_builder('audit-1', 'op-1')(seen(**{**open_item, **change})).empty


def test_the_mark_keeps_the_machine_label_the_crop_had_when_drawn() -> None:
    item = seen(class_name='truck', class_source='vlm', detector_class_name='car')
    [claim] = audit.audit_builder('audit-9', 'op-1')(item).claims
    assert claim.payload == AuditSampled(batch_id='audit-9', label_name='truck', label_source='vlm')
    assert claim.op_id == 'op-1'
