"""Automated class writers never overwrite a class state that changed after
they read it.

Live case (crop 5ae9c511...): a human undo restored the classifier's label;
17 s later the VLM label-batch write — decided on the state read before the
undo — replaced it and moved the item to another cluster. Every VLM /
auto-label class writer now records the class state it decided on and its
OCC merger drops the class write when the write-time state differs
(:mod:`src.services.curation.class_write_guard`).

Each test injects the human write between the writer's read and its
write-time re-read (the ``mget`` the OCC bulk writer issues), against the
query-evaluating OpenSearch fake.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _class_registry_fake import InMemoryRegistry

from curation.query_fakes import QueryFakeOpenSearch
from src.config import CurationConfig, get_region_fields
from src.config.curation_accessors import base_curation_config
from src.services.curation.class_write_guard import ClassWriteGuard, class_state_token
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


ITEMS = base_curation_config().items_index
F = get_region_fields()

UNDO_ENTRY = {'writer': 'human:unlabel_crop', 'at': '2026-09-24T10:56:34+00:00'}


pytestmark = pytest.mark.usefixtures('vlm_env_active')


def _restored_by_undo(doc: dict[str, Any]) -> None:
    """A human undo puts the classifier label back (same as the pre-discard
    state) and appends its own history entry."""
    doc.update(
        class_id=12,
        class_name='coupe',
        class_source='det_model',
        label_source='det_model',
        class_validated=False,
        cluster_id=12,
    )
    doc['class_id_history'] = [*(doc.get('class_id_history') or []), dict(UNDO_ENTRY)]


def _discarded(crop_id: str) -> dict[str, Any]:
    return {
        'crop_id': crop_id,
        'image_id': f'img-{crop_id}',
        'image_path': f'/data/{crop_id}.jpg',
        'bbox_norm': [0.1, 0.1, 0.5, 0.5],
        'pe_embedding': [0.1],
        'updated_at': '2026-09-01T00:00:00+00:00',
        'class_id': None,
        'class_source': None,
        'class_validated': False,
        'class_id_history': [{'writer': 'human:discard_crop', 'at': '2026-09-24T10:56:31+00:00'}],
    }


def _plain(crop_id: str) -> dict[str, Any]:
    return {**_discarded(crop_id), 'class_id_history': []}


def _hook_mget(fake: QueryFakeOpenSearch, mutate: Callable[[], None]) -> None:
    """Run ``mutate`` once, right before the first write-time ``mget``."""
    orig = fake.mget
    fired = False

    async def _mget(**kw: Any) -> dict[str, Any]:
        nonlocal fired
        if not fired:
            fired = True
            mutate()
        return await orig(**kw)

    fake.mget = _mget


# ---------------------------------------------------------------- the guard


def test_token_sees_a_round_trip() -> None:
    doc = {'class_id': 3, 'class_source': 'det_model', 'class_id_history': []}
    before = class_state_token(doc)
    doc['class_id_history'] = [{'writer': 'human:label_crop'}, {'writer': 'human:unlabel_crop'}]
    assert class_state_token(doc) != before


def test_guard_refuses_unread_and_locked_items() -> None:
    guard = ClassWriteGuard('w')
    doc = {'class_id': 3, 'class_source': 'det_model'}
    assert not guard.allows('never-read', doc)
    guard.remember('a', doc)
    assert guard.allows('a', dict(doc))
    assert not guard.allows('a', {**doc, 'class_validated': True})
    assert not guard.allows('a', {**doc, 'class_source': 'human'})


@pytest.mark.asyncio
async def test_registry_reclassify_skips_item_touched_after_read(tmp_path: Path) -> None:
    from src.services.curation.registry_reclassify import UnmatchedLabelSource, reclassify_unmatched

    index = 'test_items'
    reg = InMemoryRegistry()
    reg.add('widget')
    base = {
        'class_source': 'vlm_unmatched',
        'label_source': 'vlm',
        'vlm_raw_label': 'widget',
        'pe_embedding': [0.1],
    }
    fake = QueryFakeOpenSearch(
        {index: {'t': {'crop_id': 't', **base}, 'u': {'crop_id': 'u', **base}}}
    )

    def _label_then_undo() -> None:
        # A human labeled 't' and undid it after the reclassifier read it:
        # same class fields, two new history entries.
        fake.docs(index)['t']['class_id_history'] = [
            {'writer': 'human:label_crop', 'at': '2026-09-24T10:00:00+00:00'},
            dict(UNDO_ENTRY),
        ]

    _hook_mget(fake, _label_then_undo)
    await reclassify_unmatched(
        fake,
        source=UnmatchedLabelSource('vlm'),
        registry=reg,
        pack=GENERIC_ITEM_PACK,
        config=CurationConfig(items_index=index),
        dry_run=False,
    )
    docs = fake.docs(index)
    assert docs['t']['class_source'] == 'vlm_unmatched'
    assert docs['u']['class_source'] == 'vlm_reclassified'
