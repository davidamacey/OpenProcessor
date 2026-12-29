"""``load_item_records`` reads each family by set and returns the records in page order (15b P2).

Offline: a scripted session answers each statement, so the test reads the SQL sent and the records
built, not a database's answer. The statements run in the database tests.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import fields
from typing import TYPE_CHECKING, Any, cast

from sqlalchemy.dialects import postgresql

from src.db.models.item_state import ItemStateRow
from src.db.repos.item_records import ItemStateRecord, load_item_records
from src.db.repos.near_dup import PhotoGroup


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

NOW = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
PROJECT = uuid.UUID(int=77)
ADDED_BY_0011 = {
    'detector_class_name',
    'detector_confidence',
    'detector_analyser_id',
    'vlm_confidence',
    'vlm_class_empty',
}


class _Row:
    def __init__(self, **values: Any) -> None:
        self._mapping = values

    def __getattr__(self, name: str) -> Any:
        try:
            return self._mapping[name]
        except KeyError:
            raise AttributeError(name) from None


class _Rows(list[_Row]):
    """What a statement answers: the rows, and the one row a primary-key read asks for."""

    def one_or_none(self) -> _Row | None:
        return self[0] if self else None


class _Session:
    """Answers the statements in the order the loader sends them (state first, then each family)."""

    def __init__(self, *answers: list[dict[str, Any]]) -> None:
        self.statements: list[str] = []
        self._answers = list(answers)

    async def execute(self, statement: Any, params: Any = None) -> _Rows:
        compiled = statement.compile(dialect=postgresql.dialect())
        self.statements.append(' '.join(str(compiled).split()))
        rows = self._answers.pop(0) if self._answers else []
        return _Rows(_Row(**r) for r in rows)


def _state_row(item_key: int, photo_key: int = 100) -> dict[str, Any]:
    zeros = {f.name: None for f in fields(ItemStateRecord) if f.name not in {'crop_id'}}
    flags = dict.fromkeys(('class_validated', 'class_unresolved', 'vlm_suggestion_dismissed', 'needs_new_class', 'excluded', 'holdout', 'audit_sample', 'combine_conflict', 'region_validated', 'geometry_pinned', 'vlm_class_empty'), False)  # fmt: skip
    numbers = {
        'area': 0.1, 'rank': 1, 'geometry_revision': 0, 'region_count': 0,
        'region_rejected_count': 0, 'region_revision': 0, 'region_seen_seq': 0,
        'bbox': [0.1, 0.1, 0.2, 0.2], 'geometry_source': 'detector',
        'created_at': NOW, 'updated_at': NOW,
    }  # fmt: skip
    return {
        **zeros,
        **flags,
        **numbers,
        'item_key': item_key,
        'project_id': PROJECT,
        'item_crop_id': uuid.UUID(int=item_key),
        'image_id': uuid.UUID(int=photo_key),
        'photo_source': 'camera',
        'content_sha256': bytes(range(32)),
        'imohash': bytes(16),
        'class_name': 'car',
        'photo_key': photo_key,
    }


def _run(session: _Session, keys: list[int], **kw: Any):
    return asyncio.run(
        asyncio.wait_for(load_item_records(cast('AsyncSession', session), keys, **kw), 10)
    )


def test_the_state_record_holds_every_column_of_the_0011_state_table() -> None:
    stored = set(ItemStateRow.__table__.columns.keys()) - {'item_key', 'project_id'}
    assert {f.name for f in fields(ItemStateRecord)} == stored | ADDED_BY_0011


def test_records_come_back_in_page_order_and_a_missing_key_is_left_out() -> None:
    session = _Session([_state_row(5), _state_row(2)])
    records = _run(session, [2, 9, 5])
    assert [r.item_key for r in records] == [2, 5]
    first = records[0]
    assert first.crop_id == uuid.UUID(int=2)
    assert first.image_id == uuid.UUID(int=100)
    assert first.class_name == 'car'
    assert first.state.crop_id == first.crop_id
    assert first.detections == ()
    assert first.boxes == ()
    assert first.capture is None


def test_no_keys_means_no_statement() -> None:
    session = _Session()
    assert _run(session, []) == []
    assert session.statements == []


def test_every_family_is_one_statement_by_set_never_one_per_item() -> None:
    session = _Session([_state_row(1), _state_row(2), _state_row(3)])
    _run(session, [1, 2, 3])
    # state, 11 families, the near-dup groups, the photos' provenance and combine claims, the
    # serving placements and the project's item spaces, and the project's text policy (one row by
    # its key); no analyser, class-claim, draw, import or vector statement for a page that names none
    assert len(session.statements) == 18
    for statement in session.statements:
        assert (
            '= ANY' in statement
            or 'unnest(' in statement
            or 'FROM embedding_spaces' in statement
            or 'FROM privacy_policies' in statement
        )
    assert sum('FROM photo_provenance' in s for s in session.statements) == 1
    assert sum('FROM claims' in s for s in session.statements) == 1
    assert 'FROM item_state AS s JOIN photos AS p' in session.statements[0]
    assert 'LEFT OUTER JOIN project_classes AS c' in session.statements[0]


def test_an_items_split_and_negative_frame_come_from_its_photos_provenance_rows() -> None:
    provenance = [
        _prov(100, None, 'labeled'),
        _prov(100, 'val', 'negative'),
        _prov(100, 'train', None),
        _prov(101, 'test', 'labeled'),
    ]
    empty: list[dict[str, Any]] = []
    session = _Session(
        [_state_row(1, 100), _state_row(2, 101), _state_row(3, 102)],
        *[empty] * 12,
        provenance,
    )
    by_key = {r.item_key: r for r in _run(session, [1, 2, 3])}
    assert (by_key[1].dataset_split, by_key[1].on_negative_frame) == ('val', True)
    assert (by_key[2].dataset_split, by_key[2].on_negative_frame) == ('test', False)
    assert (by_key[3].dataset_split, by_key[3].on_negative_frame) == (None, False)
    assert all(r.origin is None for r in by_key.values())


def _prov(
    photo_key: int,
    split: str | None,
    label_state: str | None,
    *,
    kind: str = 'import',
    origin: tuple[str, uuid.UUID] | None = None,
    origin_t_s: float | None = None,
) -> dict[str, Any]:
    return {
        'photo_key': photo_key,
        'kind': kind,
        'origin_project_slug': origin[0] if origin else None,
        'origin_image_id': origin[1] if origin else None,
        'origin_t_s': origin_t_s,
        'dataset_split': split,
        'label_state': label_state,
    }


def test_an_items_origin_comes_from_its_photos_combine_rows_and_its_combine_claims() -> None:
    other = uuid.UUID(int=900)
    provenance = [
        _prov(100, 'train', None, kind='combine', origin=('cars-a', uuid.UUID(int=800))),
        _prov(100, 'val', None, kind='combine', origin=('cars-b', other), origin_t_s=12.5),
    ]
    payload = {'origins': ['cars-a:1', 'cars-b:2'], 'merged_origins': []}
    claims = [
        {
            'photo_key': 100,
            'subject_crop_id': uuid.UUID(int=1),
            'kind': 'class_set',
            'actor': 'combine:job:cars-b',
            'payload': None,
            'withdrawn': False,
        },
        {
            'photo_key': 100,
            'subject_crop_id': uuid.UUID(int=1),
            'kind': 'combine_conflict',
            'actor': 'combine:job',
            'payload': payload,
            'withdrawn': False,
        },
        {
            'photo_key': 100,
            'subject_crop_id': uuid.UUID(int=9),
            'kind': 'combine_conflict',
            'actor': 'combine:job',
            'payload': {'origins': ['not:this-item'], 'merged_origins': []},
            'withdrawn': False,
        },
    ]
    empty: list[dict[str, Any]] = []
    session = _Session([_state_row(1, 100), _state_row(2, 100)], *[empty] * 12, provenance, claims)
    by_key = {r.item_key: r for r in _run(session, [1, 2])}
    first, second = by_key[1].origin, by_key[2].origin
    assert first is not None
    assert (first.project, first.image_id, first.split) == ('cars-b', other, 'val')
    assert first.t_s == 12.5  # a copied still names where in its video it was taken
    assert first.conflict_origins == ('cars-a:1', 'cars-b:2')
    # item 2 has no combine claim of its own: the photo's first combine source, and none of item 1's
    assert second is not None
    assert (second.project, second.split) == ('cars-a', 'train')
    assert second.conflict_origins == ()


def test_the_near_dup_group_of_a_page_is_one_read_and_mapped_to_its_item() -> None:
    lineage = uuid.UUID(int=500)
    group_row = {'key': 2, 'lineage_id': lineage, 'member_count': 3, 'is_representative': False}
    session = _Session([_state_row(1), _state_row(2), _state_row(3)], *[[]] * 11, [group_row])
    records = _run(session, [1, 2, 3])
    reads = [s for s in session.statements if 'near_dup_members' in s]
    assert len(reads) == 1
    assert "r.level = 'item'" in reads[0]
    assert 'r.project_id = %(project)s' in reads[0]
    by_key = {r.item_key: r.near_dup for r in records}
    assert by_key[1] is None
    assert by_key[3] is None
    assert by_key[2] == PhotoGroup(lineage, 3, False)


def test_the_wire_keys_never_leave_through_the_record_ids() -> None:
    record = _run(_Session([_state_row(4)]), [4])[0]
    assert isinstance(record.crop_id, uuid.UUID)
    assert isinstance(record.image_id, uuid.UUID)


def test_masks_are_read_only_when_asked() -> None:
    plain = _Session([_state_row(1)])
    _run(plain, [1])
    assert 'detections.mask_polygon' not in plain.statements[1]
    assert 'detections.keypoints' not in plain.statements[1]
    assert 'detections.obb' not in plain.statements[1]
    wanted = _Session([_state_row(1)])
    _run(wanted, [1], with_masks=True)
    assert 'detections.mask_polygon' in wanted.statements[1]
    assert 'detections.keypoints' in wanted.statements[1]
    assert 'detections.obb' in wanted.statements[1]


def test_boxes_carry_their_readings_and_a_box_without_a_key_has_none() -> None:
    box = {
        'item_key': 1, 'box_id': 'b1', 'box_key': 70, 'bbox': [0, 0, 1, 1], 'state': 'accepted',
        'score': 0.9, 'detector': 'd', 'detector_version': '1', 'source': None, 'bbox_correct': None,
        'confidence': None, 'rejection_reason': None, 'text': 'ABC', 'text_source': 'vlm',
        'text_choice': None, 'text_disagreement': None, 'text_fold': 'abc', 'ordinal': 0,
        'detected_at': NOW, 'text_frame': 'abc', 'text_tier': 'partial',
        'text_reader': 'paddleocr_rec_trt_uint8', 'text_reader_version': '1',
        'text_conf_char_min': 0.8, 'text_frames': None, 'text_frames_agree': None,
        'text_vote_id': None,
    }  # fmt: skip
    claimed_only = {**box, 'box_id': 'b2', 'box_key': None, 'ordinal': 1}
    reading = {
        'box_key': 70, 'reader': 'ocr', 'analyser_id': 3, 'text': 'ABC', 'text_raw': 'abc',
        'text_frame': None, 'invalid': None, 'confidence': 0.9, 'conf_char_min': 0.8,
        'jurisdiction': None, 'jurisdiction_conf': None,
    }  # fmt: skip
    # state, detections, opinions, region result, box_state, box_texts, ...
    session = _Session([_state_row(1)], [], [], [], [box, claimed_only], [reading])
    record = _run(session, [1])[0]
    assert [b.box_id for b in record.boxes] == ['b1', 'b2']
    assert [t.reader for t in record.boxes[0].texts] == ['ocr']
    assert (record.boxes[0].text_tier, record.boxes[0].text_reader) == (
        'partial',
        'paddleocr_rec_trt_uint8',
    )
    assert record.boxes[1].texts == ()
