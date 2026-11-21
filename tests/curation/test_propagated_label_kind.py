"""The ``propagated`` label kind: a machine decision carried from a sampled class to
the rest of a node (auto-label loop, #286).

It is written like any class label, but as ``class_source: assist_propagated``,
unvalidated: never locked, never exported before review, never relabeled by the
automatic VLM paths, and never put back into the residual clustering pool.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from _embedding_registry_fake import DEFAULT_WRITE_FIELDS

from curation.query_fakes import matches
from scripts.curation.vlm_pending import _build_pending_query
from src.clients.occ import is_locked_class
from src.db.queries.cluster_pool import residual_pool_where
from src.db.repos.export_reads import exportable_clause
from src.domain.history import find_undo_snapshot, restore_class_state
from src.domain.ingest_class_sources import PROPAGATED_CLASS_SOURCE, confident_class_sources
from src.services.curation.autolabel.selection import vlm_selection_query
from src.services.curation.class_label import ItemLabel, class_label_fields, class_label_update
from src.services.curation.class_sources import CLASS_SOURCE_ROLES, class_source_catalog
from src.services.curation.class_write_guard import class_write_locked


RUN = 'alp_20261028T000000Z_abc123'


def _label() -> ItemLabel:
    return ItemLabel.propagated(
        class_id=4, class_name='widget', run_id=RUN, writer=f'assist_loop:{RUN}'
    )


def _vlm_item() -> dict[str, Any]:
    return {
        'crop_id': 'c1',
        'class_id': 7,
        'class_name': 'gadget',
        'class_source': 'vlm',
        'label_source': 'vlm',
        'class_validated': False,
        'cluster_uid': 'u1',
        'embedding_state': 'ready',
        'pe_embedding': [0.1],
    }


def test_the_source_constant_is_the_documented_value() -> None:
    assert PROPAGATED_CLASS_SOURCE == 'assist_propagated'


def test_fields_for_a_new_item() -> None:
    fields = class_label_fields(_label())
    stamp = fields.pop('class_labeled_at')
    assert isinstance(stamp, str)
    assert fields == {
        'class_id': 4,
        'class_name': 'widget',
        'class_source': 'assist_propagated',
        'class_validated': False,
        'label_source': 'assist_loop',
        'class_detector': 'assist_loop',
        'class_detector_version': RUN,
        'class_labeler': 'assist_loop',
    }


def test_update_snapshots_the_state_it_replaces_and_audits_nothing() -> None:
    current = _vlm_item()
    update = class_label_update(current, _label())

    entry = update['class_id_history'][-1]
    assert (entry['writer'], entry['restorable']) == (f'assist_loop:{RUN}', True)
    assert (entry['class_name'], entry['class_source']) == ('gadget', 'vlm')
    assert update['class_source'] == 'assist_propagated'
    assert update['class_validated'] is False
    assert update['updated_at']
    assert not any(key.startswith('audit') for key in update)
    restored = restore_class_state(entry)
    assert (restored['class_name'], restored['class_source']) == ('gadget', 'vlm')
    # a person's Undo walks human label writes only; the loop's write is not one
    assert find_undo_snapshot(update['class_id_history']) is None


def test_a_propagated_item_stays_open_to_later_fixes() -> None:
    written = {**_vlm_item(), **class_label_update(_vlm_item(), _label())}
    assert not is_locked_class(written)
    assert not class_write_locked(written)


def test_it_counts_as_confident_so_the_normalizer_and_residual_pool_leave_it() -> None:
    assert PROPAGATED_CLASS_SOURCE in confident_class_sources()
    item = {**_vlm_item(), **class_label_update(_vlm_item(), _label())}
    pool = residual_pool_where(exclude_holdout=False)
    bound = list(cast('list[str]', pool.params['pool_confident']))
    assert PROPAGATED_CLASS_SOURCE in bound
    assert item['class_source'] == PROPAGATED_CLASS_SOURCE
    assert 'unlabeled_proposal' not in bound


def test_it_is_not_exportable_until_a_human_validates_it() -> None:
    item = {**_vlm_item(), **class_label_update(_vlm_item(), _label())}
    # The export selects ``class_validated`` items only (the SQL clause is tested on the database),
    # and the propagated write does not set it.
    assert 'class_validated' in exportable_clause()
    assert not item.get('class_validated')


def test_the_automatic_vlm_paths_do_not_relabel_it() -> None:
    item = {
        **_vlm_item(),
        **class_label_update(_vlm_item(), _label()),
        'confidence': 0.1,
        'embedding_state': 'ready',
    }
    plain = {**item, 'class_source': 'unlabeled_proposal'}
    sweep = vlm_selection_query(
        embedding=DEFAULT_WRITE_FIELDS,
        class_id=None,
        cluster_uid=None,
        classifier_confidence_skip_vlm=0.9,
        now=None,
    )
    worker = _build_pending_query(0.9, vector_field='pe_embedding')
    for query in (sweep, worker):
        assert matches(plain, query), 'control: an unlabeled item is selected'
        assert not matches(item, query)


def test_the_catalog_lists_it_with_its_own_role() -> None:
    by_id = {entry['id']: entry for entry in class_source_catalog()}
    assert by_id['assist_propagated']['role'] == 'propagated'
    assert 'propagated' in CLASS_SOURCE_ROLES


def test_a_non_propagated_machine_kind_is_not_confused_with_it() -> None:
    with pytest.raises(TypeError):
        ItemLabel.propagated(class_id=1, class_name='x', writer='w')  # type: ignore[call-arg]


def test_a_propagated_write_is_an_opinion_row_tagged_with_its_operation() -> None:
    """The loop's rollback is the label-operation undo, which deletes the operation's opinion rows
    (so the fold ranks what was below them again); the write is never a claim."""
    import uuid

    from curation.seen_fakes import seen
    from src.services.curation.assist_loop.propagate import _propagation_builder

    op = '01a1b00f-8d37-77d2-a545-50e87fe15f52'
    locked: set[str] = set()
    build = _propagation_builder(_label(), op, 9, locked)
    act = build(seen(class_id=7, class_name='gadget', class_source='vlm'))
    assert list(act.claims) == []
    [write] = act.results
    [row] = write.rows
    assert (row['source'], row['op_id'], row['class_name']) == (
        'assist_propagated',
        uuid.UUID(op),
        'widget',
    )
    assert act.classified is not None
    assert act.classified['class_source'] == 'assist_propagated'
    assert locked == set()


@pytest.mark.parametrize(
    'owned',
    [{'class_validated': True}, {'holdout': True}, {'excluded': True}, {'class_source': 'human'}],
)
def test_a_propagated_write_leaves_a_member_a_person_owns_alone(owned: dict[str, Any]) -> None:
    from curation.seen_fakes import seen
    from src.services.curation.assist_loop.propagate import _propagation_builder

    locked: set[str] = set()
    act = _propagation_builder(_label(), '01a1b00f-8d37-77d2-a545-50e87fe15f52', 9, locked)(
        seen(class_id=7, class_name='gadget', **owned)
    )
    assert act.empty
    assert locked == {seen(**owned).view.crop_id}
