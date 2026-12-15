"""One photo's page, read from the record: its facts under the location policy, its items by
rank, the boxes it draws and the detector each box names."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from curation.crops_route_fakes import record
from src.db.repos.item_records import BoxRecord
from src.db.repos.near_dup import PhotoGroup
from src.db.repos.photo_reads import PhotoDetail
from src.services.curation import image_detail
from src.services.curation.image_boxes import detectors_of, record_box_views
from src.services.curation.image_facts import served_location
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.UUID(int=1)
IMAGE = uuid.UUID(int=77)
NOW = dt.datetime(2026, 8, 1, 10, 0, tzinfo=dt.UTC)


def _box(box_id: str, bbox: list[float], state: str = 'accepted', **over: Any) -> BoxRecord:
    base: dict[str, Any] = dict.fromkeys(BoxRecord.__dataclass_fields__)
    base |= {
        'box_id': box_id, 'bbox': bbox, 'state': state, 'ordinal': 1, 'texts': (), 'text': None,
    }  # fmt: skip
    return BoxRecord(**(base | over))


def _detail(**over: Any) -> PhotoDetail:
    base: dict[str, Any] = {
        'photo_key': 1, 'image_id': IMAGE.hex, 'cache_key': 'aaaaaaaaaaaa', 'source': 'disk', 'source_identifier': None,
        'storage_key': 'source/source_root/img-a.jpg', 'width': 1920, 'height': 1080,
        'created_at': NOW, 'taken_local': dt.datetime(2026, 8, 1, 10, 0, tzinfo=dt.UTC), 'taken_utc': None,
        'lat': 47.123456, 'lon': 8.654321, 'location_precision': None, 'dataset_split': 'val',
        'items': 2, 'labeled': 1, 'validated': 1, 'unlabeled': 1, 'in_holdout': 1,
        'item_keys': [1, 2], 'items_total': 2,
    }  # fmt: skip
    return PhotoDetail(**(base | over))


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The repository answers the page reads, recorded."""
    state: dict[str, Any] = {
        'detail': _detail(),
        'records': [
            record(1, class_id=3, class_validated=True, detector_analyser_id=10),
            record(2, holdout=True, detector_analyser_id=None),
        ],
        'names': {10: ('yolo11', '1')},
        'groups': {},
        'calls': [],
    }

    @asynccontextmanager
    async def tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        state['calls'].append('tx')
        yield

    async def photo_detail(_s: Any, _p: Any, image_id: uuid.UUID) -> PhotoDetail | None:
        state['calls'].append(('photo_detail', image_id))
        return state['detail']

    async def load(_s: Any, keys: Any, *, with_masks: bool = False) -> list[Any]:
        state['calls'].append(('load', list(keys), with_masks))
        return state['records']

    async def names(_s: Any, ids: Any) -> dict[int, tuple[str, str]]:
        state['calls'].append(('names', sorted(ids)))
        return state['names']

    async def groups(_s: Any, _p: Any, keys: Any) -> dict[int, dict[str, PhotoGroup]]:
        state['calls'].append(('groups', list(keys)))
        return state['groups']

    monkeypatch.setattr(image_detail.near_dup_repo, 'photo_groups', groups)
    monkeypatch.setattr(image_detail, 'project_tx', tx)
    monkeypatch.setattr(image_detail.photo_reads, 'photo_detail', photo_detail)
    monkeypatch.setattr(image_detail, 'load_item_records', load)
    monkeypatch.setattr(image_detail.photo_reads, 'analyser_names', names)
    return state


async def _page(policy: str = 'store') -> dict[str, Any] | None:
    return await image_detail.image_detail(fake_session(object()), PROJECT, IMAGE.hex, policy)


@pytest.mark.asyncio
async def test_the_page_serves_the_photo_its_counts_items_and_boxes(world: dict[str, Any]) -> None:
    body = await _page()
    assert body is not None
    assert set(body) == {'image', 'counts', 'items', 'boxes', 'detectors', 'items_truncated'}
    image = body['image']
    assert (image['width'], image['height'], image['file_name']) == (1920, 1080, 'img-a.jpg')
    assert image['taken_at'] == '2026-08-01T10:00:00+00:00'
    assert (image['dataset_split'], image['in_holdout']) == ('val', True)
    assert image['location'] == {'latitude': 47.123456, 'longitude': 8.654321, 'precision': None}
    assert body['counts'] == {
        'items': 2, 'labeled': 1, 'validated': 1, 'unlabeled': 1, 'in_holdout': 1,
    }  # fmt: skip
    assert [i['crop_id'] for i in body['items']] == [uuid.UUID(int=1).hex, uuid.UUID(int=2).hex]
    tones = {b['crop_id']: b['tone'] for b in body['boxes']}
    assert tones == {uuid.UUID(int=1).hex: 'validated', uuid.UUID(int=2).hex: 'holdout'}
    assert body['items_truncated'] is False


@pytest.mark.asyncio
async def test_the_page_reads_in_one_transaction_by_keys_with_outlines_and_one_names_statement(
    world: dict[str, Any],
) -> None:
    await _page()
    assert world['calls'] == [
        'tx',
        ('photo_detail', IMAGE),
        ('load', [1, 2], True),
        ('names', [10]),
        ('groups', [1]),
    ]


@pytest.mark.asyncio
async def test_the_page_serves_the_photos_near_duplicate_group(world: dict[str, Any]) -> None:
    lineage = uuid.UUID(int=5)
    world['groups'] = {1: {'dedup': PhotoGroup(lineage, 3, False)}}
    body = await _page()
    assert body is not None
    assert body['image']['near_dup'] == {
        'group_id': str(lineage), 'purpose': 'dedup', 'size': 3, 'is_representative': False,
    }  # fmt: skip


@pytest.mark.asyncio
async def test_a_photo_in_no_group_serves_no_near_duplicate_block(world: dict[str, Any]) -> None:
    body = await _page()
    assert body is not None
    assert body['image']['near_dup'] is None


@pytest.mark.asyncio
async def test_an_unknown_or_malformed_id_is_none(world: dict[str, Any]) -> None:
    world['detail'] = None
    assert await _page() is None
    assert await image_detail.image_detail(fake_session(object()), PROJECT, 'nope', 'store') is None


@pytest.mark.asyncio
async def test_more_items_than_the_page_holds_say_so(world: dict[str, Any]) -> None:
    world['detail'] = _detail(items_total=501)
    body = await _page()
    assert body is not None
    assert body['items_truncated'] is True


@pytest.mark.parametrize(
    ('policy', 'want'),
    [
        ('store', {'latitude': 47.123456, 'longitude': 8.654321, 'precision': None}),
        ('store_coarse', {'latitude': 47.12, 'longitude': 8.65, 'precision': 'coarse'}),
        ('drop', None),
    ],
)
def test_the_location_follows_the_policy(policy: str, want: dict[str, Any] | None) -> None:
    got = served_location(47.123456, 8.654321, None, policy)
    assert (None if got is None else got.model_dump()) == want


def test_each_box_names_the_analyser_of_its_item_state_and_a_moved_box_names_none() -> None:
    records = [
        record(1, detector_analyser_id=10),
        record(2, detector_analyser_id=11),
        record(3, detector_analyser_id=None),
    ]
    names = {10: ('yolo11', '1'), 11: ('plates', '3')}
    boxes = record_box_views(records, names)
    assert [(b.detector, b.detector_version) for b in boxes] == [
        ('yolo11', '1'),
        ('plates', '3'),
        (None, None),
    ]
    assert [(d.id, d.n_boxes) for d in detectors_of(boxes)] == [('yolo11@1', 1), ('plates@3', 1)]


def test_the_class_decision_does_not_move_a_box_to_another_detector() -> None:
    rec = record(1, detector_analyser_id=10, class_id=3, label_source='human')
    (box,) = record_box_views([rec], {10: ('yolo11', '1')})
    assert (box.detector, box.detector_version) == ('yolo11', '1')


def test_a_region_box_names_no_detector_and_an_unlabeled_item_is_named_so() -> None:
    rec = record(1, detector_analyser_id=10)
    rec = type(rec)(
        **{
            **rec.__dict__,
            'boxes': (
                _box('r1', [0.2, 0.2, 0.3, 0.3]),
                _box('r2', [0.6, 0.6, 0.7, 0.7], 'rejected'),
            ),
        }
    )
    boxes = record_box_views([rec], {10: ('yolo11', '1')})
    item, r1, r2 = boxes
    assert (item.label, item.label_kind, item.tone) == ('unlabeled', 'none', 'unlabeled')
    assert (r1.kind, r1.box_id, r1.detector) == ('region', 'r1', None)
    assert r2.tone == 'rejected'
    assert [d.n_boxes for d in detectors_of(boxes)] == [1]


@pytest.mark.asyncio
async def test_the_documented_detail_model_matches_what_is_served(world: dict[str, Any]) -> None:
    from src.routers.curation._image_view_models import ImageDetail

    body = await _page()
    assert body is not None
    assert set(body) == set(ImageDetail.model_fields)
    ImageDetail.model_validate(body)


def test_an_uploaded_photo_shows_the_users_file_name_not_its_content_hash() -> None:
    from src.services.curation.image_facts import stored_file_name

    assert stored_file_name('trip/IMG_0042.JPG', 'store/projects/1/originals/e0/e0ae09c3') == (
        'IMG_0042.JPG'
    )
    assert stored_file_name(None, 'source/source_root/a/b.jpg') == 'b.jpg'


def test_objects_of_one_class_are_numbered_in_the_row_names_and_a_lone_one_is_not() -> None:
    records = [
        record(1, class_id=3),
        record(2),
        record(3, class_id=3),
        record(4, class_id=3),
    ]
    for rec, name in zip(records, ['person', None, 'person', 'person'], strict=True):
        object.__setattr__(rec, 'class_name', name)
    boxes = record_box_views(records, {})
    assert [b.label for b in boxes] == ['person', 'unlabeled', 'person', 'person']
    assert [b.row_name for b in boxes] == ['person 1', 'unlabeled', 'person 2', 'person 3']
