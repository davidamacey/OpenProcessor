"""The ``propagated`` label kind: a machine decision carried from a sampled class to
the rest of a node (auto-label loop, #286).

It is written like any class label, but as ``class_source: assist_propagated``,
unvalidated: never locked, never exported before review, never relabeled by the
automatic VLM paths, and never put back into the residual clustering pool.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, cast

import pytest

from src.db.queries.cluster_pool import residual_pool_where
from src.db.queries.item_filter.training_set import exportable_clause
from src.db.repos import vlm_work
from src.domain.fold_locks import is_locked_class
from src.domain.ingest_class_sources import PROPAGATED_CLASS_SOURCE, confident_class_sources
from src.services.curation.class_label import ItemLabel, class_label_fields
from src.services.curation.class_sources import (
    CLASS_SOURCE_ROLES,
    class_source_catalog,
    class_write_locked,
)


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


def test_a_propagated_item_stays_open_to_later_fixes() -> None:
    written = {**_vlm_item(), **class_label_fields(_label())}
    assert not is_locked_class(
        class_source=written['class_source'],
        class_validated=written['class_validated'],
        holdout=False,
    )
    assert not class_write_locked(written)


def test_it_counts_as_confident_so_the_normalizer_and_residual_pool_leave_it() -> None:
    assert PROPAGATED_CLASS_SOURCE in confident_class_sources()
    item = {**_vlm_item(), **class_label_fields(_label())}
    pool = residual_pool_where(exclude_holdout=False)
    bound = list(cast('list[str]', pool.params['pool_confident']))
    assert PROPAGATED_CLASS_SOURCE in bound
    assert item['class_source'] == PROPAGATED_CLASS_SOURCE
    assert 'unlabeled_proposal' not in bound


def test_it_is_not_exportable_until_a_human_validates_it() -> None:
    item = {**_vlm_item(), **class_label_fields(_label())}
    # The export selects ``class_validated`` items only (the SQL clause is tested on the database),
    # and the propagated write does not set it.
    assert 'class_validated' in exportable_clause()
    assert not item.get('class_validated')


def test_the_automatic_vlm_paths_do_not_relabel_it() -> None:
    """The sweep's rule leaves out the propagated source (the page statement is tested on the
    database); the worker's work list has the same rule (``test_vlm_work_selection_text``)."""
    now = datetime(2026, 11, 21, tzinfo=UTC)
    sweep = vlm_work.sweep_sql(
        classifier_sources=['det_model'], skip_conf=0.9, combined_cutoff=now, retry_cutoff=now
    )
    assert 's.class_source IS DISTINCT FROM :al_propagated' in sweep.where
    assert sweep.params['al_propagated'] == PROPAGATED_CLASS_SOURCE == 'assist_propagated'


def test_the_catalog_lists_it_with_its_own_role() -> None:
    by_id = {entry['id']: entry for entry in class_source_catalog()}
    assert by_id['assist_propagated']['role'] == 'propagated'
    assert 'propagated' in CLASS_SOURCE_ROLES


def test_a_non_propagated_machine_kind_is_not_confused_with_it() -> None:
    no_run: dict[str, Any] = {'class_id': 1, 'class_name': 'x', 'writer': 'w'}
    with pytest.raises(TypeError):
        ItemLabel.propagated(**no_run)


def test_a_propagated_write_is_an_opinion_row_tagged_with_its_operation() -> None:
    """The loop's rollback is the label-operation undo, which deletes the operation's opinion rows
    (so the fold ranks what was below them again); the write is never a claim."""
    import uuid

    from curation.seen_fakes import REGISTRY, SETTINGS, seen
    from src.services.curation.assist_loop.propagate import Refused, _propagation_builder

    op = '01a1b00f-8d37-77d2-a545-50e87fe15f52'
    refused = Refused()
    build = _propagation_builder(_label(), op, 9, refused, registry=REGISTRY, settings=SETTINGS)
    act = build(seen(class_id=7, class_name='gadget', class_source='primary_model'))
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
    assert refused == Refused()


@pytest.mark.parametrize(
    'owned',
    [{'class_validated': True}, {'holdout': True}, {'excluded': True}, {'class_source': 'human'}],
)
def test_a_propagated_write_leaves_a_member_a_person_owns_alone(owned: dict[str, Any]) -> None:
    from curation.seen_fakes import REGISTRY, SETTINGS, seen
    from src.services.curation.assist_loop.propagate import Refused, _propagation_builder

    refused = Refused()
    act = _propagation_builder(
        _label(),
        '01a1b00f-8d37-77d2-a545-50e87fe15f52',
        9,
        refused,
        registry=REGISTRY,
        settings=SETTINGS,
    )(seen(class_id=7, class_name='gadget', **owned))
    assert act.empty
    assert refused.locked == {seen(**owned).view.crop_id}
