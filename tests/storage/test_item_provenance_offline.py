"""``load_item_records`` reads the provenance a page's wire names once per page (lane FX-WR).

Offline: a scripted session answers each statement by what it reads, so the test sees the SQL sent
and the records built. The statements run in ``tests/db/test_item_provenance_reads.py``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import fields
from typing import TYPE_CHECKING, Any, cast

from sqlalchemy.dialects import postgresql
from storage.test_item_records_offline import _Row, _state_row

from src.db.repos.item_records import ItemRecord, OpinionRecord, load_item_records


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

NOW = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
PARTITION = uuid.UUID(int=4000)
CLUSTER = uuid.UUID(int=4001)
MOVED = uuid.UUID(int=4002)


class _Rows(list[_Row]):
    """What a statement answers: the rows, and the one row a primary-key read asks for."""

    def one_or_none(self) -> _Row | None:
        return self[0] if self else None


class _Session:
    """Answers the statement whose text holds a fragment with that fragment's rows."""

    def __init__(self, answers: dict[str, list[dict[str, Any]]]) -> None:
        self.statements: list[str] = []
        self._answers = answers

    async def execute(self, statement: Any, params: Any = None) -> _Rows:
        del params
        compiled = statement.compile(dialect=postgresql.dialect())
        text = ' '.join(str(compiled).split())
        self.statements.append(text)
        for fragment, rows in self._answers.items():
            if fragment in text:
                return _Rows(_Row(**r) for r in rows)
        return _Rows()

    def reads(self, fragment: str) -> list[str]:
        return [s for s in self.statements if fragment in s]


def _opinion(item_key: int, **over: Any) -> dict[str, Any]:
    base = {f.name: None for f in fields(OpinionRecord)} | {
        'item_key': item_key,
        'source': 'vlm',
        'analyser_id': 7,
        'outcome': 'matched',
        'created_at': NOW,
    }
    return base | over


def _run(session: _Session, keys: list[int]) -> list[ItemRecord]:
    return asyncio.run(asyncio.wait_for(load_item_records(cast('AsyncSession', session), keys), 10))


def _page() -> _Session:
    first = _state_row(1, 100) | {'class_claim_id': 55, 'needs_new_class': True}
    second = _state_row(2, 101) | {'audit_sample': True}
    third = _state_row(3, 102) | {'moved_partition_id': PARTITION, 'moved_cluster_uid': MOVED}
    return _Session(
        {
            'FROM item_state AS s': [first, second, third],
            'FROM class_opinions': [_opinion(1), _opinion(2)],
            'FROM analysers': [
                {
                    'analyser_id': 7,
                    'kind': 'vlm',
                    'name': 'qwen',
                    'version': '1',
                    'config_ref': {'prompt_pack': 'pack@3', 'vlm_endpoint': 'ep@2'},
                }
            ],
            'claims.claim_id = ANY': [
                {
                    'claim_id': 55,
                    'payload': {
                        'labeler': 'human',
                        'profile': {'detector': 'human_label', 'detector_version': '1'},
                    },
                }
            ],
            'claims.kind IN': [
                {
                    'subject_crop_id': uuid.UUID(int=1),
                    'kind': 'needs_new_class',
                    'at': NOW,
                    'payload': {'note': 'a gizmo'},
                },
                {
                    'subject_crop_id': uuid.UUID(int=2),
                    'kind': 'audit_sampled',
                    'at': NOW,
                    'payload': {'batch_id': 'audit-1', 'label_name': 'car', 'label_source': 'vlm'},
                },
            ],
            'cluster_memberships': [
                {
                    'item_key': 2,
                    'partition_id': PARTITION,
                    'moved_uid': None,
                    'cluster_uid': CLUSTER,
                    'state': 'assigned',
                    'score': 0.8,
                    'margin': 0.1,
                    'display_no': 4,
                },
                {
                    'item_key': 3,
                    'partition_id': PARTITION,
                    'moved_uid': MOVED,
                    'cluster_uid': None,
                    'state': None,
                    'score': None,
                    'margin': None,
                    'display_no': 9,
                },
            ],
        }
    )


def test_a_page_reads_each_provenance_family_once_by_set() -> None:
    session = _page()
    _run(session, [1, 2, 3])
    for fragment in ('FROM analysers', 'claims.claim_id = ANY', 'claims.kind IN', 'unnest('):
        assert len(session.reads(fragment)) == 1, fragment
    assert 'analyser_id = ANY' in session.reads('FROM analysers')[0]
    # the page's reads, then the project's item spaces: the page has no import and no space
    assert len(session.statements) == 21


def test_the_records_carry_their_analysers_claim_note_draw_and_placement() -> None:
    first, second, third = _run(_page(), [1, 2, 3])
    assert first.provenance.analysers[7].config_ref['vlm_endpoint'] == 'ep@2'
    assert first.provenance.class_claim is not None
    assert first.provenance.class_claim.labeler == 'human'
    assert first.provenance.class_claim.detector == 'human_label'
    assert first.provenance.new_class_note == 'a gizmo'
    assert first.provenance.audit_draw is None
    assert second.provenance.new_class_note is None
    assert second.provenance.audit_draw is not None
    assert (second.provenance.audit_draw.batch_id, second.provenance.audit_draw.label_name) == (
        'audit-1',
        'car',
    )
    placed = second.provenance.cluster
    assert placed is not None
    assert (placed.cluster_uid, placed.state, placed.score, placed.display_no, placed.moved) == (
        CLUSTER,
        'assigned',
        0.8,
        4,
        False,
    )
    moved = third.provenance.cluster
    assert moved is not None
    assert (moved.cluster_uid, moved.state, moved.display_no, moved.moved) == (
        MOVED,
        'assigned',
        9,
        True,
    )
    assert first.provenance.cluster is None


def test_a_note_or_draw_of_an_item_the_flag_no_longer_holds_is_not_served() -> None:
    session = _page()
    first = _run(session, [1, 2, 3])[0]
    # the flag was cleared in the folded state: the claim's note is history, not the item's
    session._answers['FROM item_state AS s'] = [_state_row(1, 100)]
    cleared = _run(session, [1])[0]
    assert first.provenance.new_class_note == 'a gizmo'
    assert cleared.provenance.new_class_note is None


IMPORT = uuid.UUID(int=4100)
SPACE = uuid.UUID(int=4200)


def _imported_page() -> _Session:
    first = _state_row(1, 100) | {'import_ids': [IMPORT]}
    second = _state_row(2, 101) | {'import_ids': [IMPORT]}
    third = _state_row(3, 102)
    return _Session(
        {
            'FROM item_state AS s': [first, second, third],
            'FROM dataset_imports': [{'id': IMPORT, 'created_at': NOW}],
            'AND claims.kind =': [{'subject_crop_id': uuid.UUID(int=2)}],
            'embedding_spaces.space_key': [
                {'id': SPACE, 'space_key': 'pe_core', 'vector_table': 'vec.v1_i_pe_core'}
            ],
            'vector_gaps': [
                {'item_key': 1, 'space_key': 'pe_core', 'state': 'embedded'},
                {'item_key': 2, 'space_key': 'pe_core', 'state': 'deferred'},
                {'item_key': 3, 'space_key': 'pe_core', 'state': 'failed'},
            ],
        }
    )


def test_the_imports_and_the_vector_states_of_a_page_are_each_one_statement() -> None:
    session = _imported_page()
    first, second, third = _run(session, [1, 2, 3])
    for fragment in ('FROM dataset_imports', 'embedding_spaces.space_key', 'vector_gaps'):
        assert len(session.reads(fragment)) == 1, fragment
    assert len(session.reads('AND claims.kind =')) == 1
    assert (first.provenance.imported_at, third.provenance.imported_at) == (NOW, None)
    assert (first.provenance.standalone_region, second.provenance.standalone_region) == (
        False,
        True,
    )
    assert [r.provenance.embedding_states for r in (first, second, third)] == [
        {'pe_core': 'embedded'},
        {'pe_core': 'deferred'},
        {'pe_core': 'failed'},
    ]


def test_an_item_space_still_pending_has_no_table_and_is_not_probed() -> None:
    session = _imported_page()
    session._answers['embedding_spaces.space_key'] = []
    records = _run(session, [1, 2, 3])
    assert session.reads('vector_gaps') == []
    assert all(r.provenance.embedding_states == {} for r in records)
