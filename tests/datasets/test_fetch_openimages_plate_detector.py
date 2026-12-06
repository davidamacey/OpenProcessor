"""Tests for scripts/datasets/fetch_openimages_plate_detector.py (L18-D0).

Small fixture CSV rows in Open Images' real column shapes; no network.
"""

from __future__ import annotations

import csv
import io

import pytest

from scripts.datasets import fetch_openimages_plate_detector as d


PLATE = '/m/01jfm_'
CAR = '/m/0k4j'
TRUCK = '/m/07r04'
VEHICLES = {'Car': CAR, 'Truck': TRUCK}
CC_BY = 'https://creativecommons.org/licenses/by/2.0/'
CC_NC = 'https://creativecommons.org/licenses/by-nc/2.0/'

CLASS_DESC = (
    'LabelName,DisplayName\n'
    f'{CAR},Car\n{TRUCK},Truck\n/m/01bjv,Bus\n/m/04_sv,Motorcycle\n{PLATE},Vehicle registration plate\n'
)
LABEL_HEADER = 'ImageID,Source,LabelName,Confidence\n'
BBOX_HEADER = 'ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n'
IMAGES_HEADER = (
    'ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,'
    'Author,Title,OriginalSize,OriginalMD5,Thumbnail300KURL,Rotation\n'
)


def rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def box(label, x0, x1, y0, y1, image='a', group='0'):
    return {
        'ImageID': image, 'LabelName': label, 'XMin': str(x0), 'XMax': str(x1),
        'YMin': str(y0), 'YMax': str(y1), 'IsGroupOf': group,
    }  # fmt: skip


def test_resolve_mids_by_display_name():
    got = d.resolve_vehicle_mids(CLASS_DESC)
    assert got == {'Car': CAR, 'Truck': TRUCK, 'Bus': '/m/01bjv', 'Motorcycle': '/m/04_sv'}


def test_resolve_mids_missing_class_is_refused():
    with pytest.raises(d.FetchError):
        d.resolve_vehicle_mids('LabelName,DisplayName\n/m/0k4j,Car\n')


def test_verified_filter_keeps_only_confidence_one_for_the_plate():
    text = (
        LABEL_HEADER
        + f'a,verification,{PLATE},1\n'
        + f'b,verification,{PLATE},0\n'  # human-verified absent
        + f'c,machine,{PLATE},0.7\n'  # machine guess
        + f'e,verification,{CAR},1\n'  # other class
        + f'f,crowdsource-verification,{PLATE},1\n'
    )
    assert d.verified_image_ids(rows(text), PLATE) == {'a', 'f'}


def test_licence_filter_is_exactly_cc_by_2():
    text = (
        IMAGES_HEADER
        + f'a,train,http://u/a.jpg,http://l,{CC_BY},http://p,Ann,t,1,m,th,\n'
        + f'b,train,http://u/b.jpg,http://l,{CC_NC},http://p,Bob,t,1,m,th,\n'
        + f'c,train,http://u/c.jpg,http://l,{CC_BY}x,http://p,Cy,t,1,m,th,\n'
        + f'z,train,http://u/z.jpg,http://l,{CC_BY},http://p,Zed,t,1,m,th,\n'
    )
    got = d.licensed_images(rows(text), {'a', 'b', 'c'})
    assert set(got) == {'a'}
    assert got['a'] == {'author': 'Ann', 'original_url': 'http://u/a.jpg', 'license': CC_BY}


def test_collect_boxes_drops_group_of_and_unwanted_images_and_flags_group_images():
    text = (
        BBOX_HEADER
        + '\n'.join(
            f'{i},xclick,{lab},1,{x0},{x1},{y0},{y1},0,0,{g},0,0'
            for i, lab, x0, x1, y0, y1, g in [
                ('a', PLATE, 0.4, 0.5, 0.4, 0.45, 0),
                ('a', PLATE, 0.1, 0.2, 0.1, 0.15, 1),
                ('a', CAR, 0.3, 0.7, 0.3, 0.7, 0),
                ('a', '/m/other', 0.0, 1.0, 0.0, 1.0, 0),
                ('x', PLATE, 0.4, 0.5, 0.4, 0.45, 0),  # image not in the keep set
            ]
        )
        + '\n'
    )
    got = d.collect_boxes(rows(text), {'a'}, PLATE, {CAR, TRUCK})
    assert [b['x_min'] for b in got.plates['a']] == [0.4]
    assert len(got.vehicles['a']) == 1
    assert got.group_plate_images == {'a'}
    assert 'x' not in got.plates


def test_grow_box_is_ten_percent_per_side_and_clipped():
    g = d.grow_box({'x_min': 0.2, 'x_max': 0.4, 'y_min': 0.2, 'y_max': 0.6})
    assert g == pytest.approx({'x_min': 0.18, 'x_max': 0.42, 'y_min': 0.16, 'y_max': 0.64})
    edge = d.grow_box({'x_min': 0.0, 'x_max': 0.5, 'y_min': 0.5, 'y_max': 1.0})
    assert edge['x_min'] == 0.0
    assert edge['y_max'] == 1.0


def _b(x0, x1, y0, y1):
    return {'x_min': x0, 'x_max': x1, 'y_min': y0, 'y_max': y1}


def test_cut_only_for_vehicle_that_contains_a_plate():
    plates = [_b(0.4, 0.5, 0.5, 0.55)]
    vehicles = [_b(0.3, 0.7, 0.3, 0.7), _b(0.0, 0.2, 0.0, 0.2)]
    cuts = d.build_cuts(plates, vehicles)
    assert len(cuts) == 1
    assert cuts[0]['crop'] == pytest.approx(d.grow_box(vehicles[0]))
    (lab,) = cuts[0]['boxes']
    # plate re-expressed in the cut's own normalised frame
    c = cuts[0]['crop']
    w, h = c['x_max'] - c['x_min'], c['y_max'] - c['y_min']
    assert lab['x_min'] == pytest.approx((0.4 - c['x_min']) / w)
    assert lab['y_max'] == pytest.approx((0.55 - c['y_min']) / h)


def test_cut_is_dropped_when_a_plate_straddles_its_edge():
    plates = [
        _b(0.4, 0.5, 0.5, 0.55),
        _b(0.66, 0.9, 0.5, 0.55),
    ]  # second spills out of the grown cut
    vehicles = [_b(0.3, 0.7, 0.3, 0.7)]
    assert d.build_cuts(plates, vehicles) == []


def test_cut_keeps_every_plate_fully_inside_it():
    plates = [_b(0.4, 0.5, 0.5, 0.55), _b(0.55, 0.65, 0.5, 0.55)]
    cuts = d.build_cuts(plates, [_b(0.3, 0.7, 0.3, 0.7)])
    assert len(cuts[0]['boxes']) == 2


def test_cut_and_frame_always_share_the_split():
    plates = {'a': [_b(0.4, 0.5, 0.5, 0.55)], 'b': [_b(0.4, 0.5, 0.5, 0.55)]}
    vehicles = {'a': [_b(0.3, 0.7, 0.3, 0.7)], 'b': [_b(0.3, 0.7, 0.3, 0.7)]}
    meta = {
        'a': {'author': '', 'original_url': '', 'license': CC_BY},
        'b': {'author': '', 'original_url': '', 'license': CC_BY},
    }
    split_of = {'a': 'train', 'b': 'test'}
    recs = d.build_records(plates, vehicles, meta, split_of)
    by_id = {r['id']: r for r in recs}
    assert by_id['a']['split'] == 'train'
    assert by_id['b']['split'] == 'test'
    cuts = [r for r in recs if r['kind'] == 'cut']
    assert {c['id']: c['split'] for c in cuts} == {'a_c0': 'train', 'b_c0': 'test'}
    assert all(c['split'] == by_id[c['parent']]['split'] for c in cuts)


def test_an_image_id_in_two_splits_is_refused():
    with pytest.raises(d.FetchError):
        d.merge_split_of({'train': {'a'}, 'test': {'a'}})


def test_counts_per_split():
    plates = {'a': [_b(0.4, 0.5, 0.5, 0.55)], 'b': [_b(0.1, 0.2, 0.1, 0.2), _b(0.5, 0.6, 0.5, 0.6)]}
    vehicles = {'a': [_b(0.3, 0.7, 0.3, 0.7)]}
    meta = {k: {'author': '', 'original_url': '', 'license': CC_BY} for k in plates}
    recs = d.build_records(plates, vehicles, meta, {'a': 'train', 'b': 'train'})
    c = d.count_records(recs)
    assert c['train'] == {'frames': 2, 'frame_boxes': 3, 'cuts': 1, 'cut_boxes': 1}


def test_manifest_written_then_drift_refused(tmp_path):
    path = tmp_path / 'm.json'
    d.verify_or_write_manifest(path, {'a': 1})
    d.verify_or_write_manifest(path, {'a': 1})
    with pytest.raises(d.FetchError):
        d.verify_or_write_manifest(path, {'a': 2})


def test_crop_image_cuts_the_normalised_box(tmp_path):
    from PIL import Image

    src = tmp_path / 's.jpg'
    Image.new('RGB', (100, 50), 'white').save(src)
    dest = tmp_path / 'o' / 'c.jpg'
    d.crop_image(src, _b(0.2, 0.6, 0.0, 1.0), dest)
    with Image.open(dest) as im:
        assert im.size == (40, 50)
