"""The accuracy audit's marks: the claim the draw writes and when an item is left alone.

The draw's candidate scan, the queue and the report over a real record are in
``tests/db/test_audit_reads.py``; the verdict of a later human label is the fold's (``tests/domain``).
"""

from __future__ import annotations

import contextlib
import uuid
from typing import Any

import pytest

from curation.seen_fakes import seen
from src.db.repos.audit_reads import Verdict
from src.domain.claim_payloads import AuditSampled
from src.domain.results import RegistryClass, RegistrySnapshot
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


@pytest.mark.asyncio
async def test_the_report_names_each_word_by_the_class_it_means_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def verdicts(*_a: Any, **_k: Any) -> list[Verdict]:
        return [Verdict('car', 'car', 'vlm', 'automobile', 'agree')]

    async def totals(*_a: Any, **_k: Any) -> dict[str, int]:
        return {'audit': 0}

    async def load_registry(*_a: Any) -> RegistrySnapshot:
        return RegistrySnapshot((RegistryClass(1, 'automobile', former_keys=('car',)),))

    monkeypatch.setattr(audit, 'current_project_id', lambda: uuid.UUID(int=1))
    monkeypatch.setattr(audit, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(audit.audit_reads, 'verdicts', verdicts)
    monkeypatch.setattr(audit, 'tab_totals', totals)
    monkeypatch.setattr(audit, 'load_registry', load_registry)

    session: Any = None
    report = await audit.load_report(session, min_per_class=1)

    assert report['confusion'] == {'automobile': {'automobile': 1}}
    assert [(c['name'], c['precision']) for c in report['vlm']] == [('automobile', 1.0)]
