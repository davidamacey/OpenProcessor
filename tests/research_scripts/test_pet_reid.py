"""Pet re-identification run (scripts/research/pet_reid): expected values worked out by hand.

Only tiny synthetic arrays and tiny temporary folders: they prove the plumbing (metrics, split, cut fit,
stranger count, set reading), never a model's quality.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from scripts.research.pet_reid import crops, embed, score


if TYPE_CHECKING:
    from pathlib import Path


def unit(*degrees: float) -> np.ndarray:
    a = np.radians(np.array(degrees))
    return np.stack([np.cos(a), np.sin(a)], axis=1).astype(np.float32)


# ------------------------------------------------------------------ the metric


def test_pairwise_counts_precision_and_recall_on_a_hand_made_grouping():
    truth = np.array(['a', 'a', 'a', 'b', 'b', 'b'])
    labels = np.array([0, 0, 1, 1, 1, 2])
    # same group: (0,1), (2,3), (2,4), (3,4) = 4 pairs; right ones: (0,1), (3,4) = 2
    # same animal: 3 pairs of a, 3 pairs of b = 6
    c = score.pair_counts(truth, labels)
    assert (c.tp, c.same_group, c.same_animal) == (2, 4, 6)
    precision, recall = score.precision_recall(c)
    assert precision == 0.5
    assert recall == pytest.approx(1 / 3)


def test_pairwise_counts_agree_with_a_brute_force_count_on_random_labels():
    rng = np.random.default_rng(1)
    truth, labels = rng.integers(0, 6, 80), rng.integers(0, 9, 80)
    tp = sg = sa = 0
    for i in range(80):
        for j in range(i + 1, 80):
            same_g, same_a = labels[i] == labels[j], truth[i] == truth[j]
            tp += same_g and same_a
            sg += same_g
            sa += same_a
    c = score.pair_counts(truth, labels)
    assert (c.tp, c.same_group, c.same_animal) == (tp, sg, sa)


def test_precision_is_none_when_nothing_is_grouped():
    c = score.pair_counts(np.array(['a', 'b']), np.array([0, 1]))
    assert score.precision_recall(c) == (None, None)


def test_retrieval_top1_and_average_precision_on_a_hand_made_gallery():
    x = unit(0, 5, 90, 95, 40)
    identity = np.array(['a', 'a', 'b', 'b', 'a'])
    top1, ap = score.retrieval_scores(x, identity)
    assert top1.tolist() == [1, 1, 1, 1, 1]
    assert ap[0] == pytest.approx(1.0)  # query 0: the other a photos (5 and 40 degrees) rank first


def test_a_wrong_first_neighbour_costs_the_hit_and_half_the_average_precision():
    # query 0 (a): nearest is the b photo (5 deg), then the other a photo (10 deg): rank 2, AP = 1/2
    x = unit(0, 10, 5)
    top1, ap = score.retrieval_scores(x, np.array(['a', 'a', 'b']))
    assert top1.tolist() == [0, 0]
    assert ap.tolist() == pytest.approx([0.5, 0.5])


def test_a_photo_alone_in_its_identity_is_not_a_query():
    x = unit(0, 10, 90)
    top1, ap = score.retrieval_scores(x, np.array(['a', 'a', 'b']))
    assert len(top1) == len(ap) == 2


# ------------------------------------------------------------------ the split


def test_an_identity_never_falls_in_both_halves():
    names = [f'p{i % 40}' for i in range(400)]
    for seed in range(5):
        tune, held = score.split_identities(names, seed)
        assert not tune & held
        assert tune | held == set(names)
        assert len(tune) == len(held) == 20


def test_every_arm_gets_the_same_test_identities():
    names = np.array([f'p{i // 4}' for i in range(120)])  # 30 identities, 4 photos each
    rng = np.random.default_rng(0)
    vectors = {
        'arm_one': rng.normal(size=(120, 8)).astype(np.float32),
        'arm_two': rng.normal(size=(120, 16)).astype(np.float32),
    }
    out = score.evaluate_arms(names, vectors, seed=3)
    assert out['arm_one']['test_identities'] == out['arm_two']['test_identities']
    assert out['arm_one']['test_crops'] == out['arm_two']['test_crops']
    tune, held = score.split_identities(names.tolist(), 3)
    assert set(out['arm_one']['test_identities']) == held
    assert out['arm_one']['test_crops'] == int(np.isin(names, list(held)).sum())
    assert not set(out['arm_one']['test_identities']) & tune


def test_the_split_is_made_from_names_so_dropped_photos_do_not_move_identities():
    names = [f'p{i}' for i in range(20)]
    assert score.split_identities(names, 0) == score.split_identities(names + names, 0)


# ------------------------------------------------------------------ the cut


def clustered(n_ids: int, per: int, spread: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_ids, 12))
    x = np.concatenate([c + spread * rng.normal(size=(per, 12)) for c in centres])
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    return x, np.repeat([f'p{i}' for i in range(n_ids)], per)


def test_the_cut_is_the_highest_floor_that_keeps_the_recall():
    x, identity = clustered(10, 6, 0.15)
    cut = score.fit_cut(x, identity, recall_target=0.70)
    assert cut is not None
    # every grid floor above the cut loses recall below the target on the same half
    tree = score.tree_for(x)
    for floor in score.GRID:
        labels = score.cut_at(tree, floor)
        _, recall = score.precision_recall(score.pair_counts(identity, labels))
        if floor > cut:
            assert recall is None or recall < 0.70
        if floor == cut:
            assert recall is not None
            assert recall >= 0.70


def test_no_cut_when_no_floor_reaches_the_recall():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(60, 12)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    identity = np.repeat(
        [f'p{i}' for i in range(10)], 6
    )  # random vectors: identities are not close
    assert score.fit_cut(x, identity, recall_target=0.70) is None


def test_the_held_out_score_uses_the_cut_fitted_on_the_tune_half_only():
    x, identity = clustered(30, 5, 0.15)
    out = score.evaluate_arms(identity, {'a': x}, seed=0)['a']
    assert out['cut'] is not None
    tune_mask = np.isin(identity, list(score.split_identities(identity.tolist(), 0)[0]))
    assert out['cut'] == score.fit_cut(x[tune_mask], identity[tune_mask])
    assert out['test_precision'] >= 0.95  # tight clusters: the bar's shape is reachable


# ------------------------------------------------------------------ the stranger test


def test_the_stranger_count_on_a_hand_made_pool():
    # pet 'p' has 4 crops; the stranger s1 sits in its group, s2 and s3 apart
    identity = np.array(['p', 'p', 'p', 'p', 's1', 's2', 's3'])
    groups = np.array([0, 0, 0, 0, 0, 1, 2])  # s1 joined the pet's group
    got = score.stranger_count(identity, groups, pets=['p'])
    assert got == {'pet_photos': 4, 'strangers_joined': 1, 'group_photos': 5}


def test_the_pets_group_is_the_group_holding_most_of_its_photos():
    identity = np.array(['p', 'p', 'p', 's', 's'])
    groups = np.array([0, 0, 1, 1, 1])
    got = score.stranger_count(identity, groups, pets=['p'])
    assert got == {
        'pet_photos': 3,
        'strangers_joined': 0,
        'group_photos': 2,
    }  # group 0: 2 of 3 photos only
    assert got['pet_photos'] == 3


def test_a_stranger_draw_has_five_pets_with_all_their_photos_and_one_to_three_strangers_each():
    _, identity = clustered(80, 5, 0.3)
    counts = np.array([1 + (i % 3) for i in range(80)])
    keep = np.concatenate([np.arange(i * 5, i * 5 + counts[i]) for i in range(40, 80)])
    keep = np.concatenate([np.arange(0, 200), keep])  # 40 identities with 5 photos, 40 with 1 to 3
    draw = score.stranger_pool(identity[keep], np.random.default_rng(0), n_pets=5, n_strangers=30)
    assert len(draw.pets) == 5
    for pet in draw.pets:
        assert (identity[keep][draw.rows] == pet).sum() == (identity[keep] == pet).sum()
    others = [n for n in set(identity[keep][draw.rows]) if n not in draw.pets]
    assert len(others) == 30
    assert all(1 <= (identity[keep][draw.rows] == n).sum() <= 3 for n in others)


# ------------------------------------------------------------------ arm C's training identities


def test_no_training_split_is_found_in_the_card_files_read_on_the_run_date():
    files = ['.gitattributes', 'README.md', 'metrics.json', 'recognition/model.onnx']
    assert score.find_training_split(files) is None


def test_a_split_file_in_the_repository_is_found():
    files = ['README.md', 'recognition/model.onnx', 'splits/train_identities.json']
    assert score.find_training_split(files) == 'splits/train_identities.json'


# ------------------------------------------------------------------ the sets and the dry run


def make_jpeg(path: Path, size: tuple[int, int] = (16, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', size, (120, 90, 60)).save(path)


def test_a_missing_set_is_reported_never_faked(tmp_path: Path):
    status = crops.load_set('cats', tmp_path / 'nowhere')
    assert status.state == 'missing'
    assert status.items == []
    assert 'Kaggle' in status.reason


def test_dogfacenet_identity_is_the_folder_and_the_set_is_aligned_faces(tmp_path: Path):
    for ident, n in (('0', 3), ('1', 2)):
        for k in range(n):
            make_jpeg(tmp_path / 'images' / 'after_4_bis' / ident / f'{ident}.{k}.jpg')
    status = crops.load_set('dogfacenet', tmp_path)
    assert status.state == 'present'
    assert len(status.items) == 5
    assert {i['identity'] for i in status.items} == {'dogfacenet:0', 'dogfacenet:1'}
    assert all(i['species'] == 'dog' and i['kind'] == 'face' for i in status.items)


def test_cat_identity_is_the_directory_of_the_picture(tmp_path: Path):
    for cat in ('tom', 'kit'):
        for k in range(2):
            make_jpeg(tmp_path / cat / f'{k}.jpg')
    status = crops.load_set('cats', tmp_path)
    assert status.state == 'present'
    assert {i['identity'] for i in status.items} == {'cats:tom', 'cats:kit'}
    assert all(i['kind'] == 'whole_animal' for i in status.items)


def test_dogs_world_without_labels_is_reported_as_needing_a_reader(tmp_path: Path):
    make_jpeg(tmp_path / 'a.jpg')
    status = crops.load_set('dogs_world', tmp_path)
    assert status.state == 'needs_labels'
    assert status.items == []


def test_dogs_world_labels_file_is_read(tmp_path: Path):
    make_jpeg(tmp_path / 'a.jpg')
    make_jpeg(tmp_path / 'b.jpg')
    (tmp_path / 'labels.jsonl').write_text(
        '\n'.join(
            json.dumps({'identity': i, 'path': p}) for i, p in (('d1', 'a.jpg'), ('d1', 'b.jpg'))
        )
    )
    status = crops.load_set('dogs_world', tmp_path)
    assert status.state == 'present'
    assert [i['identity'] for i in status.items] == ['dogs_world:d1', 'dogs_world:d1']


def test_the_dry_run_prints_counts_per_set_and_the_split_per_seed(tmp_path: Path):
    root = tmp_path / 'dfn'
    for ident in range(6):
        for k in range(3):
            make_jpeg(root / 'images' / 'after_4_bis' / str(ident) / f'{ident}.{k}.jpg')
    report = crops.plan({'dogfacenet': root, 'cats': tmp_path / 'none'}, seeds=(0, 1))
    dfn = report['sets']['dogfacenet']
    assert (dfn['photos'], dfn['identities'], dfn['queries']) == (18, 6, 18)
    assert dfn['split'] == {'0': {'tune': 3, 'held_out': 3}, '1': {'tune': 3, 'held_out': 3}}
    assert report['sets']['cats']['state'] == 'missing'


# ------------------------------------------------------------------ detector boxes and crops


def test_the_largest_box_of_the_species_is_kept_and_other_classes_ignored():
    boxes = [[0, 0, 10, 10], [0, 0, 50, 40], [5, 5, 100, 100]]
    classes = [16, 16, 15]  # dog, dog, cat
    confs = [0.9, 0.6, 0.95]
    got = crops.pick_box(boxes, classes, confs, 'dog')
    assert got is not None
    assert got[:4] == [0, 0, 50, 40]
    cat = crops.pick_box(boxes, classes, confs, 'cat')
    assert cat is not None
    assert cat[:4] == [5, 5, 100, 100]
    assert crops.pick_box(boxes, [2, 2, 2], confs, 'dog') is None


def test_a_box_below_the_confidence_floor_is_dropped():
    assert crops.pick_box([[0, 0, 50, 40]], [16], [0.2], 'dog') is None


def test_the_crop_is_cut_at_the_integer_rectangle_and_the_letterbox_pads_with_128():
    img = Image.new('RGB', (100, 60), (10, 20, 30))
    crop = crops.cut_crop(img, [10.4, 5.2, 60.6, 25.0])
    assert crop.size == (51, 20)  # round(10.4)=10 .. round(60.6)=61, round(5.2)=5 .. 25
    sq = crops.letterbox_square(crop, 64)
    assert sq.shape == (64, 64, 3)
    assert tuple(sq[0, 0]) == (128, 128, 128)  # the pad
    assert tuple(sq[32, 32]) == (10, 20, 30)  # the picture


def test_a_photo_without_a_box_is_dropped_and_counted_in_the_crop_table():
    items = [
        {'id': 'a', 'species': 'dog', 'kind': 'whole_animal'},
        {'id': 'b', 'species': 'dog', 'kind': 'whole_animal'},
        {'id': 'f', 'species': 'dog', 'kind': 'face'},
    ]
    boxes = {'a': [0, 0, 5, 5, 16, 0.9], 'b': None}
    kept, dropped = crops.apply_boxes(items, boxes)
    assert [k['id'] for k in kept] == ['a', 'f']  # a face set is embedded whole
    assert kept[1]['box'] is None
    assert dropped == {'dog:whole_animal': 1}


# ------------------------------------------------------------------ the arms


def test_every_arm_cites_its_page_licence_and_input_rule():
    for name, arm in embed.ARMS.items():
        assert arm.page.startswith('https://') or arm.page.startswith('examples/'), name
        assert arm.licence, name
        assert arm.size > 0, name
        assert 'letterbox' in arm.variants or name.startswith('A_'), name


def test_the_card_rules_resize_each_model_the_way_its_page_does():
    img = Image.new('RGB', (400, 200), (200, 100, 50))
    assert embed.card_input('B_dinov2_large', img).shape == (224, 224, 3)
    assert embed.card_input('C_pet_recognition_large', img).shape == (224, 224, 3)
    assert embed.card_input('D_megadescriptor_l384', img).shape == (384, 384, 3)
    # B crops the centre of the short-edge resize (the picture fills the square), C squashes the same picture
    assert tuple(embed.card_input('B_dinov2_large', img)[0, 0]) == (200, 100, 50)


def test_the_onnx_input_is_normalised_with_the_card_statistics():
    sq = np.full((1, 224, 224, 3), 255, dtype=np.uint8)
    out = embed.imagenet_chw(sq)
    assert out.shape == (1, 3, 224, 224)
    assert out.dtype == np.float32
    assert out[0, 0, 0, 0] == pytest.approx((1.0 - 0.485) / 0.229)
    assert out[0, 2, 0, 0] == pytest.approx((1.0 - 0.406) / 0.225)


# ------------------------------------------------------------------ the scoring run, end to end on a tiny folder


def test_the_run_flags_an_arm_that_trained_on_the_set_and_writes_results(tmp_path: Path):
    rng = np.random.default_rng(0)
    rows, vectors = [], []
    centres = rng.normal(size=(14, 12))
    for ident in range(14):
        for k in range(5):
            path = tmp_path / 'pics' / f'{ident}_{k}.jpg'
            make_jpeg(path)
            rows.append(
                {
                    'id': f'cats/{ident}_{k}',
                    'set': 'cats',
                    'species': 'cat',
                    'kind': 'whole_animal',
                    'identity': f'cats:{ident}',
                    'path': str(path),
                    'box': None,
                }
            )
            vectors.append(centres[ident] + 0.1 * rng.normal(size=12))
    x = np.asarray(vectors, dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    (tmp_path / 'crops.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    vec = tmp_path / 'vec'
    vec.mkdir()
    for arm in ('C_pet_recognition_large', 'B_dinov2_large'):
        np.save(vec / f'cats__{arm}__letterbox.npy', x)
    assert score.run(tmp_path / 'crops.jsonl', vec, tmp_path / 'out', (0, 1)) == 0
    arms = json.loads((tmp_path / 'out' / 'results.json').read_text())['sets']['cats']['arms']
    assert arms['C_pet_recognition_large__letterbox']['valid_test_of_arm'] is False
    assert arms['B_dinov2_large__letterbox']['valid_test_of_arm'] is True
    got = arms['B_dinov2_large__letterbox']
    assert got['pairwise']['precision'] == 1.0  # tight clusters
    assert got['bar_met'] is True
