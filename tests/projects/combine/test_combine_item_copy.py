"""A source item and photo as the rows a combine writes: the found object, the renamed machine
results, the cleared import ids, the capture row under the target's policy, the ledger filter."""

from __future__ import annotations

import datetime as dt
import uuid

import pytest

from src.db.repos.analysers import LedgerEntry
from src.domain.results import RegistryClass, RegistrySnapshot
from src.services.curation.dataset_import.mapping import MapTarget
from src.services.projects.combine import item_copy
from src.services.projects.combine.item_copy import (
    capture_of,
    chosen_detection,
    derivatives_of,
    found_object,
    item_results,
    ledger_of,
    map_negative_for,
    notes_of,
    renamer,
)

from .source_fakes import crop, item


OP = uuid.UUID(int=7)
IMPORT = uuid.UUID(int=9)
PER_SOURCE = {
    'car': MapTarget('item', None, 'Car'),
    'wheel': MapTarget('region', None, 'wheel'),
    'bus': MapTarget('skip'),
}
IDS = {'Car': 3}
SOURCE = RegistrySnapshot(
    (RegistryClass(1, 'car'), RegistryClass(2, 'wheel'), RegistryClass(3, 'bus'))
)
TAKEN = dt.datetime.fromisoformat('2024-03-05T14:22:11')  # a wall-clock time, no zone


def _detection(key: int, bbox: tuple[float, ...], **extra: object) -> dict[str, object]:
    return {
        'detection_key': key,
        'photo_key': 1,
        'item_key': 1,
        'analyser_id': 5,
        'bbox': list(bbox),
        'class_name': 'car',
        'class_id': 2,
        'confidence': 0.9,
        'import_id': None,
        **extra,
    }


def test_the_renamer_turns_a_name_into_the_targets_and_drops_other_kinds() -> None:
    rename = renamer(PER_SOURCE, IDS, SOURCE)
    assert rename('car', None) == ('Car', 3)
    assert rename('wheel', None) is None  # a region class is not a target item class
    assert rename('bus', None) is None
    assert rename('ghost', None) is None


def test_the_chosen_detection_is_the_one_at_the_items_box_else_the_first() -> None:
    other, mine = _detection(1, (0, 0, 1, 1)), _detection(2, (0.1, 0.1, 0.5, 0.5))
    assert chosen_detection(item(1, results={'detections': [other, mine]})) is mine
    moved = item(1, bbox=(0.3, 0.3, 0.4, 0.4), results={'detections': [mine, other]})
    assert chosen_detection(moved) is other  # lowest key
    assert chosen_detection(item(1)) is None


def test_a_detection_item_is_a_found_object_with_its_machine_rows_renamed() -> None:
    first, second = (
        _detection(1, (0.1, 0.1, 0.5, 0.5), import_id=IMPORT),
        _detection(2, (0.2, 0.2, 0.6, 0.6), analyser_id=6),
    )
    boxes = [{'box_key': 70, 'item_key': 1, 'box_id': 'b1', 'analyser_id': 5, 'region_seq': 1,
              'bbox': [0, 0, 1, 1], 'state': 'proposed', 'import_id': IMPORT}]  # fmt: skip
    opinion = {'item_key': 1, 'source': 'vlm', 'analyser_id': 5, 'class_name': 'car',
               'class_id_hint': 11, 'outcome': 'matched', 'op_id': OP, 'import_id': IMPORT}  # fmt: skip
    wheel = {**opinion, 'source': 'classifier', 'class_name': 'wheel', 'class_id_hint': 12}
    texts = [{'box_key': 70, 'reader': 'ocr', 'analyser_id': 5, 'text': 'abc'}]
    entry = item(
        1,
        cls='car',
        results={
            'detections': [first, second],
            'class_opinions': [opinion, wheel],
            'region_boxes': boxes,
            'box_texts': texts,
            'probe_predictions': [{'item_key': 1, 'class_name': 'car', 'class_id_hint': 11}],
        },
    )
    found = found_object(entry, renamer(PER_SOURCE, IDS, SOURCE), OP, texts=True, freeze=False)
    assert found is not None
    assert (found.crop_id, found.bbox) == (crop(1), (0.1, 0.1, 0.5, 0.5))
    assert 'detection_key' not in found.detection
    assert found.detection['import_id'] is None
    assert found.detection['class_name'] == 'car'  # the detector's own class, not renamed
    assert [r['analyser_id'] for r in found.results['detections']] == [6]
    opinions = found.results['class_opinions']
    assert [
        (r['class_name'], r['class_id_hint'], r['import_id'], r['op_id']) for r in opinions
    ] == [
        ('Car', 3, None, None),
        (None, None, None, None),  # a class the mapping drops
    ]
    assert found.results['probe_predictions'][0]['class_name'] == 'Car'
    [box] = found.results['region_boxes']
    assert 'box_key' not in box
    assert box['import_id'] is None
    assert found.results['box_texts'] == [
        {'reader': 'ocr', 'analyser_id': 5, 'text': 'abc', 'box_id': 'b1'}
    ]


def test_an_opinion_whose_source_needs_an_operation_names_the_combines() -> None:
    row = {'item_key': 1, 'source': 'assist_propagated', 'analyser_id': 5, 'class_name': 'car',
           'class_id_hint': None, 'outcome': 'matched', 'op_id': uuid.UUID(int=1)}  # fmt: skip
    keep = {**row, 'source': 'vlm', 'op_id': uuid.UUID(int=1)}
    entry = item(1, results={'class_opinions': [row, keep]})
    rows = item_results(
        entry, renamer(PER_SOURCE, IDS, SOURCE), OP, chosen=None, texts=True, freeze=False
    )['class_opinions']
    assert [r['op_id'] for r in rows] == [OP, None]


def test_no_reading_is_copied_when_the_target_may_not_store_text() -> None:
    boxes = [{'box_key': 70, 'item_key': 1, 'box_id': 'b1', 'analyser_id': 5, 'region_seq': 1,
              'bbox': [0, 0, 1, 1], 'state': 'proposed', 'import_id': None}]  # fmt: skip
    texts = [{'box_key': 70, 'reader': 'ocr', 'analyser_id': 5, 'text': 'ZZ99QQ88'}]
    entry = item(1, results={'region_boxes': boxes, 'box_texts': texts})
    rename = renamer(PER_SOURCE, IDS, SOURCE)
    kept = item_results(entry, rename, OP, chosen=None, texts=True, freeze=False)
    held = item_results(entry, rename, OP, chosen=None, texts=False, freeze=False)
    assert [r['text'] for r in kept['box_texts']] == ['ZZ99QQ88']
    assert 'box_texts' not in held
    assert [r['box_id'] for r in held['region_boxes']] == ['b1']  # the box itself is copied


def test_an_item_no_detector_found_is_not_a_found_object_but_keeps_its_rows() -> None:
    drawn = item(1, results={'item_scores': [{'item_key': 1, 'kind': 'uniqueness', 'score': 0.5}]})
    rename = renamer(PER_SOURCE, IDS, SOURCE)
    assert found_object(drawn, rename, OP, texts=True, freeze=False) is None
    assert item_results(drawn, rename, OP, chosen=None, texts=True, freeze=False) == {
        'item_scores': [{'kind': 'uniqueness', 'score': 0.5}]
    }


def test_notes_lose_their_import() -> None:
    rows = [
        {'note_key': 3, 'kind': 'proposal', 'analyser_id': 5, 'import_id': IMPORT, 'body': {'n': 1}}
    ]
    assert notes_of(item(1, results={'item_notes': rows})) == [
        item_copy.NoteDraft('proposal', 5, {'n': 1})
    ]


_V2_COLUMNS = (
    'camera_serial', 'software', 'title', 'caption', 'keywords_read', 'gps_speed_mps',
    'gps_direction_ref', 'gps_datum',
)  # fmt: skip


def _capture(**extra: object) -> dict[str, object]:
    return {
        'photo_key': 1, 'analyser_id': 8, 'taken_local': TAKEN,
        'taken_utc': dt.datetime.fromisoformat('2024-03-05T19:22:11'), 'offset_minutes': -300,
        'time_source': 'exif_original', 'offset_source': 'exif_offset', 'time_precision': 'second',
        'camera_make': 'M', 'camera_model': 'X', 'lens_model': None, 'focal_length_mm': 4.0,
        'focal_length_35mm': None, 'orientation': 1, 'exif_status': 'ok', 'has_location': True,
        'lat': 40.12345, 'lon': -75.98765, 'altitude_m': 12.0, 'location_accuracy_m': 5.0,
        'heading_deg': 90.0, 'location_precision': 'exact', 'burst_id': None,
        'camera_serial': 'SN-0042', 'software': 'Editor 2', 'title': 'A title',
        'caption': 'Two\nlines', 'keywords_read': ['cat', 'dog'], 'gps_speed_mps': 3.5,
        'gps_direction_ref': 'M', 'gps_datum': 'WGS-84', 'projection': None, 'content_identifier': None, **extra,
    }  # fmt: skip


def test_a_capture_row_is_rebuilt_under_the_targets_policy() -> None:
    kept = capture_of(_capture(), 'store', photo_key=44)
    assert (kept['photo_key'], kept['analyser_id'], kept['lat'], kept['lon']) == (
        44,
        8,
        40.12345,
        -75.98765,
    )
    assert kept['taken_local'] == TAKEN
    coarse = capture_of(_capture(), 'store_coarse', photo_key=44)
    assert (coarse['lat'], coarse['lon'], coarse['altitude_m']) == (40.12, -75.99, None)
    assert coarse['has_location'] is True
    dropped = capture_of(_capture(), 'drop', photo_key=44)
    assert (dropped['lat'], dropped['lon']) == (None, None)
    assert dropped['has_location'] is True  # the file had a fix; the policy keeps none of it


def test_a_stored_row_with_every_version_two_field_is_rebuilt_with_every_field() -> None:
    kept = capture_of(_capture(), 'store', photo_key=44)
    assert {k: kept[k] for k in _V2_COLUMNS} == {k: _capture()[k] for k in _V2_COLUMNS}
    dropped = capture_of(_capture(), 'drop', photo_key=44)
    assert (dropped['gps_speed_mps'], dropped['gps_direction_ref'], dropped['gps_datum']) == (
        None,
    ) * 3
    assert dropped['camera_serial'] == 'SN-0042'
    assert dropped['keywords_read'] == ['cat', 'dog']


def test_a_360_photos_projection_is_copied_with_its_capture_row() -> None:
    kept = capture_of(_capture(projection='equirectangular'), 'drop', photo_key=44)
    assert kept['projection'] == 'equirectangular'
    assert capture_of(_capture(), 'store', photo_key=44)['projection'] is None


def test_a_live_photos_content_identifier_is_copied_with_its_capture_row() -> None:
    kept = capture_of(_capture(content_identifier='A-1'), 'drop', photo_key=44)
    assert kept['content_identifier'] == 'A-1'
    assert capture_of(_capture(), 'store', photo_key=44)['content_identifier'] is None


def test_a_capture_row_without_a_position_has_none() -> None:
    row = capture_of(
        _capture(lat=None, lon=None, has_location=False, location_precision=None),
        'store',
        photo_key=1,
    )
    assert (row['lat'], row['has_location']) == (None, False)


def test_derivatives_are_a_result_write_on_the_target_photo() -> None:
    write = derivatives_of(
        {'photo_key': 1, 'project_id': 'x', 'analyser_id': 4, 'thumbhash': b't', 'aspect': 1.3,
         'grid_key': 'g'},
        photo_key=9,
    )  # fmt: skip
    assert write.table == 'photo_derivatives'
    assert write.rows == [
        {'analyser_id': 4, 'thumbhash': b't', 'aspect': 1.3, 'grid_key': 'g', 'photo_key': 9}
    ]


def test_the_ledger_keeps_the_kinds_whose_results_are_copied() -> None:
    rows = [
        {'kind': 'detector', 'analyser_id': 1, 'state': 'done', 'reason': None},
        {'kind': 'capture_parser', 'analyser_id': 2, 'state': 'failed', 'reason': 'unavailable'},
        {'kind': 'face_detector', 'analyser_id': 3, 'state': 'done', 'reason': None},
        {'kind': 'encoder:mobileclip', 'analyser_id': 4, 'state': 'done', 'reason': None},
        {'kind': 'encoder:other', 'analyser_id': 5, 'state': 'done', 'reason': None},
    ]
    entries = ledger_of(rows, photo_key=9, copied_spaces={'mobileclip'})
    assert entries == [
        LedgerEntry(9, 'detector', 1, 'done', None),
        LedgerEntry(9, 'capture_parser', 2, 'failed', 'unavailable'),
        LedgerEntry(9, 'encoder:mobileclip', 4, 'done', None),
    ]


def test_every_ledger_kind_the_code_writes_is_copied() -> None:
    assert {'detector', 'renditions', 'capture_parser'} <= item_copy.LEDGER_KINDS


@pytest.mark.parametrize(
    ('names', 'expected'),
    [
        (['car', 'bus', 'wheel'], ['Car']),  # skip and region classes do not carry
        (['truck'], ['Truck']),  # no row names it: kept when the target has the class
        (['ghost'], []),
        (['car', 'car'], ['Car']),
    ],
)
def test_a_negatives_class_names_become_target_names(names: list[str], expected: list[str]) -> None:
    assert map_negative_for(names, PER_SOURCE, ['Car', 'Truck'], SOURCE) == expected


@pytest.mark.parametrize(
    ('classes', 'expected'),
    [
        # renamed in the source: the stored name follows its class, mapped by its new name
        ([RegistryClass(1, 'auto', former_keys=('car',))], ['Sedan']),
        # renamed, then the name taken again: which one is meant cannot be told
        ([RegistryClass(1, 'auto', former_keys=('car',)), RegistryClass(2, 'car')], []),
    ],
    ids=['renamed', 'name-reused'],
)
def test_a_negative_follows_the_source_class_that_was_renamed(
    classes: list[RegistryClass], expected: list[str]
) -> None:
    per_source = {'auto': MapTarget('item', None, 'Sedan'), 'car': MapTarget('item', None, 'Car')}
    source = RegistrySnapshot(tuple(classes))
    assert map_negative_for(['car'], per_source, ['Car', 'Sedan'], source) == expected


def test_a_machine_row_of_a_renamed_source_class_takes_the_mapped_class() -> None:
    source = RegistrySnapshot((RegistryClass(1, 'auto', former_keys=('car',)),))
    rename = renamer({'auto': MapTarget('item', None, 'Sedan')}, {'Sedan': 4}, source)
    assert rename('car', 1) == ('Sedan', 4)
    assert rename('car', None) == ('Sedan', 4)
    assert rename('ghost', None) is None
