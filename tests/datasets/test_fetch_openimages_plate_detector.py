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


# ---- the train split (L18-R-DET) ---------------------------------------------------------------------


def test_original_md5_is_read_for_the_wanted_images_only():
    text = (
        IMAGES_HEADER
        + f'a,train,http://u/a.jpg,http://l,{CC_BY},http://p,Ann,t,1,md5a,th,\n'
        + f'b,train,http://u/b.jpg,http://l,{CC_BY},http://p,Bob,t,1,md5b,th,\n'
    )
    assert d.original_md5s(rows(text), {'a'}) == {'a': 'md5a'}


def test_a_train_image_whose_file_is_also_in_validation_or_test_is_dropped_from_train():
    split_ids = {'train': {'t1', 't2', 't3'}, 'validation': {'v1'}, 'test': {'e1'}}
    md5 = {
        't1': 'same_as_val',
        't2': 'same_as_test',
        't3': 'own',
        'v1': 'same_as_val',
        'e1': 'same_as_test',
    }
    kept, dropped = d.drop_cross_split_duplicates(split_ids, md5)
    assert kept['train'] == {'t3'}
    assert dropped == {'t1', 't2'}
    assert kept['validation'] == {'v1'}
    assert kept['test'] == {'e1'}


def test_validation_and_test_are_never_trimmed_even_when_they_share_a_file():
    split_ids = {'train': set(), 'validation': {'v1'}, 'test': {'e1'}}
    kept, dropped = d.drop_cross_split_duplicates(split_ids, {'v1': 'm', 'e1': 'm'})
    assert kept == split_ids
    assert dropped == set()


def _manifest(splits, counts, ids_sha, sources):
    return {
        'splits': list(splits), 'complete': set(splits) == set(d.SPLITS),
        'pending_splits': [s for s in d.SPLITS if s not in splits], 'counts': counts,
        'ids_sha256': ids_sha, 'sources': sources,
    }  # fmt: skip


def _recs(split, ids):
    return [
        {'id': i, 'kind': 'frame', 'parent': i, 'split': split, 'boxes': [1], 'crop': None}
        for i in ids
    ]


def test_adding_train_extends_an_incomplete_pin_and_keeps_validation_and_test_exactly():
    old_recs = _recs('validation', ['v1']) + _recs('test', ['e1'])
    old = _manifest(
        ('validation', 'test'), d.count_records(old_recs), d.ids_digest(old_recs), {'val': 1}
    )
    new_recs = old_recs + _recs('train', ['t1'])
    new = _manifest(
        d.SPLITS, d.count_records(new_recs), d.ids_digest(new_recs), {'val': 1, 'train': 2}
    )
    assert d.extends_pin(old, new, new_recs)


def test_an_extension_that_changes_validation_or_test_is_refused():
    old_recs = _recs('validation', ['v1']) + _recs('test', ['e1'])
    old = _manifest(
        ('validation', 'test'), d.count_records(old_recs), d.ids_digest(old_recs), {'val': 1}
    )
    changed = _recs('validation', ['v1', 'v2']) + _recs('test', ['e1']) + _recs('train', ['t1'])
    new = _manifest(d.SPLITS, d.count_records(changed), d.ids_digest(changed), {'val': 1})
    assert not d.extends_pin(old, new, changed)


def test_an_extension_with_changed_source_files_is_refused():
    old_recs = _recs('validation', ['v1'])
    old = _manifest(('validation',), d.count_records(old_recs), d.ids_digest(old_recs), {'val': 1})
    new_recs = old_recs + _recs('train', ['t1'])
    new = _manifest(
        ('validation', 'train'), d.count_records(new_recs), d.ids_digest(new_recs), {'val': 2}
    )
    assert not d.extends_pin(old, new, new_recs)


def test_a_complete_pin_is_never_extended():
    recs = _recs('train', ['t1'])
    m = _manifest(d.SPLITS, d.count_records(recs), d.ids_digest(recs), {})
    assert not d.extends_pin(m, {**m, 'ids_sha256': 'x'}, recs)


def test_pin_manifest_rewrites_an_incomplete_pin_but_refuses_other_drift(tmp_path):
    path = tmp_path / 'm.json'
    old_recs = _recs('validation', ['v1'])
    old = _manifest(('validation',), d.count_records(old_recs), d.ids_digest(old_recs), {'a': 1})
    d.pin_manifest(path, old, old_recs)
    new_recs = old_recs + _recs('train', ['t1'])
    new = _manifest(
        ('validation', 'train'), d.count_records(new_recs), d.ids_digest(new_recs), {'a': 1}
    )
    d.pin_manifest(path, new, new_recs)
    d.pin_manifest(path, new, new_recs)  # identical: fine
    drift = {**new, 'ids_sha256': 'other'}
    with pytest.raises(d.FetchError):
        d.pin_manifest(path, drift, new_recs)


def test_materialise_leaves_out_an_image_the_server_no_longer_has(tmp_path):
    from PIL import Image

    recs = d.build_records(
        {'a': [_b(0.4, 0.5, 0.5, 0.55)], 'gone': [_b(0.4, 0.5, 0.5, 0.55)]},
        {'a': [_b(0.3, 0.7, 0.3, 0.7)]},
        {k: {'author': '', 'original_url': '', 'license': CC_BY} for k in ('a', 'gone')},
        {'a': 'train', 'gone': 'train'},
    )

    def fetch(url, dest):
        if url.endswith('/gone.jpg'):
            raise d.MissingUpstreamError('404')
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (100, 50), 'white').save(dest)

    missing = d.materialise(recs, tmp_path / 'out', fetch=fetch)
    assert missing == ['gone']
    out = tmp_path / 'out'
    assert (out / 'images/train/a.jpg').is_file()
    assert (out / 'images/train/a_c0.jpg').is_file()
    assert not (out / 'labels/train/gone.txt').exists()
    attribution = (out / 'ATTRIBUTION.csv').read_text()
    assert 'a,' in attribution
    assert 'gone' not in attribution
