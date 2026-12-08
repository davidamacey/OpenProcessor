"""The open new-class proposals among plain item documents, for the tests that stand in for
``review_resolve._pending_crop_ids`` (the record read is ``tests/db/test_review_queue.py``)."""

from __future__ import annotations

from typing import Any


def in_proposal_queue(doc: dict[str, Any]) -> bool:
    """Whether an item document is in the new-class queue: flagged (or a pending VLM proposal), no
    class, no empty VLM answer, and not held out, excluded or dismissed. The queue itself is
    ``review_tabs.TABS['new_class_proposals']``, proved on PostgreSQL by
    ``tests/db/test_review_new_class_queue.py``; this is its hand-written twin over plain documents."""
    return (
        not (doc.get('class_excluded') or doc.get('test_holdout') or doc.get('review_dismissed_at'))
        and bool(doc.get('needs_new_class') or doc.get('class_source') == 'vlm_new_class_pending')
        and not doc.get('vlm_class_empty_reason')
        and doc.get('class_id') is None
    )


def proposal_ids_stand_in(docs: dict[str, dict[str, Any]]) -> Any:
    """Stands in for ``review_resolve._pending_crop_ids``: the open proposals of a term among the
    documents."""

    async def pending(_session: Any, label: str) -> list[str]:
        return [
            crop_id
            for crop_id, doc in docs.items()
            if in_proposal_queue(doc) and doc.get('vlm_proposed_class') == label
        ]

    return pending
