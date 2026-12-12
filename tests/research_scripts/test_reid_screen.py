"""Metric, crop, pair and token-merging functions of scripts/research/video/reid_screen.py on synthetic data (no weights)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.research.video import reid_screen as rs


def _unit(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    v = rng.normal(size=(n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# --- crop geometry -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('w', 'h', 'target'), [(640, 480, 640), (100, 99, 224), (2, 1, 5), (1, 1, 32), (50, 400, 224)]
)
def test_box_rule_matches_the_engine_letterbox_arithmetic(w: int, h: int, target: int) -> None:
    # Mirrors engine/crates/frame_engine/src/geometry.rs `letterbox_geometry` (round-half-even, margin split below/right).
    g = rs.letterbox_rect(w, h, target, target)
    scale = min(target / h, target / w)
    assert (g.new_w, g.new_h) == (max(1, round(w * scale)), max(1, round(h * scale)))
    assert (g.left, g.top) == ((target - g.new_w) // 2, (target - g.new_h) // 2)


def test_the_engine_unit_test_values_are_reproduced() -> None:
    g = rs.letterbox_rect(640, 480, 640, 640)
    assert (g.new_w, g.new_h, g.left, g.top) == (640, 480, 0, 80)
    odd = rs.letterbox_rect(100, 99, 224, 224)
    assert (odd.new_w, odd.new_h, odd.left, odd.top) == (224, 222, 0, 1)
    wide = rs.letterbox_rect(1920, 1080, 640, 384)
    assert (wide.new_w, wide.new_h, wide.left, wide.top) == (640, 360, 0, 12)


def test_a_degenerate_box_is_refused() -> None:
    with pytest.raises(ValueError, match='degenerate'):
        rs.letterbox_rect(0, 5, 224, 224)


@pytest.mark.parametrize(('bw', 'bh'), [(60, 120), (200, 90), (37, 41), (500, 20)])
def test_a_rectangle_crop_keeps_the_box_aspect_within_one_pixel(bw: int, bh: int) -> None:
    g = rs.letterbox_rect(bw, bh, 192, 256)
    assert abs(g.new_w - g.new_h * bw / bh) <= 1 or abs(g.new_h - g.new_w * bh / bw) <= 1
    assert g.new_w <= 192
    assert g.new_h <= 256


def test_cut_crop_places_the_crop_on_the_fill_and_squash_fills_the_canvas() -> None:
    img = np.full((100, 200, 3), 10, np.uint8)
    img[20:60, 40:120] = 200
    box = (40, 20, 80, 40)  # x, y, w, h : a 2:1 crop, wholly 200
    boxed = rs.cut_crop(img, box, rs.Geometry('box_rule', 64, 64))
    assert boxed.shape == (64, 64, 3)
    assert (boxed[0] == rs.BOX_RULE_FILL).all()
    assert (boxed[32] == 200).all()
    squash = rs.cut_crop(img, box, rs.Geometry('squash', 64, 64))
    assert (squash == 200).all()


def test_a_box_outside_the_frame_is_clipped_or_refused() -> None:
    img = np.zeros((50, 50, 3), np.uint8)
    assert rs.cut_crop(img, (-10, -10, 30, 30), rs.Geometry('squash', 8, 8)).shape == (8, 8, 3)
    with pytest.raises(ValueError, match='outside'):
        rs.cut_crop(img, (80, 80, 10, 10), rs.Geometry('squash', 8, 8))


def test_an_unknown_geometry_is_refused() -> None:
    with pytest.raises(ValueError, match='geometry'):
        rs.parse_geometry('fisheye:224')
    assert rs.parse_geometry('rect:192x256') == rs.Geometry('rect', 192, 256)
    assert rs.parse_geometry('box_rule:224') == rs.Geometry('box_rule', 224, 224)


# --- metrics -------------------------------------------------------------------------------------------------------


def test_pair_roc_auc_equals_scikit_learn_on_hand_built_pairs() -> None:
    vecs = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.3, 0.7], [0.6, 0.4]], np.float32)
    pos = np.array([[0, 1], [2, 3], [0, 4]])
    neg = np.array([[0, 2], [1, 3], [3, 4], [1, 2]])
    got = rs.pairs_roc_auc(vecs, pos, neg)
    pairs = np.vstack([pos, neg])
    score = (vecs[pairs[:, 0]] * vecs[pairs[:, 1]]).sum(1)
    assert got == pytest.approx(roc_auc_score([1, 1, 1, 0, 0, 0, 0], score))


def test_map_and_rank1_equal_scikit_learn_per_query() -> None:
    rng = np.random.default_rng(3)
    vecs = _unit(rng, 24, 8)
    ids = np.repeat(np.arange(6), 4)
    scope = np.zeros(24, int)
    exclude = np.zeros((24, 24), bool)
    m = rs.retrieval_metrics(vecs, ids, scope, exclude)
    sim = vecs @ vecs.T
    aps, firsts = [], []
    for q in range(24):
        keep = np.arange(24) != q
        truth = (ids == ids[q])[keep]
        score = sim[q][keep]
        aps.append(average_precision_score(truth, score))
        firsts.append(truth[np.argmax(score)])
    assert m.mean_ap == pytest.approx(np.mean(aps))
    assert m.rank1 == pytest.approx(np.mean(firsts))
    assert m.queries == 24


def test_perfect_vectors_score_one_and_a_query_without_a_positive_is_skipped() -> None:
    vecs = np.eye(4, dtype=np.float32)[[0, 0, 1, 2]]
    ids = np.array([0, 0, 1, 2])
    m = rs.retrieval_metrics(vecs, ids, np.zeros(4, int), np.zeros((4, 4), bool))
    assert m.queries == 2
    assert m.mean_ap == 1.0
    assert m.rank1 == 1.0


def test_other_scopes_are_never_candidates() -> None:
    # Two sequences share an id; identical vectors across them must not count as positives or negatives.
    vecs = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], np.float32)
    ids = np.array([5, 5, 5, 6])
    scope = np.array([0, 0, 1, 0])
    m = rs.retrieval_metrics(vecs, ids, scope, np.zeros((4, 4), bool))
    assert (
        m.queries == 2
    )  # only the two crops of id 5 in scope 0 have a positive in their own scope
    assert m.rank1 == 1.0


def test_exclusions_remove_pairs_from_both_sides() -> None:
    vecs = np.array([[1, 0], [1, 0], [0, 1]], np.float32)
    ids = np.array([1, 1, 2])
    exclude = np.zeros((3, 3), bool)
    exclude[0, 1] = exclude[1, 0] = True
    m = rs.retrieval_metrics(vecs, ids, np.zeros(3, int), exclude)
    assert m.queries == 0


def test_the_same_track_gap_exclusion_keeps_neighbouring_frames_out() -> None:
    frames = np.array([1, 2, 40, 1])
    ids = np.array([7, 7, 7, 9])
    ex = rs.exclude_near_frames(frames, ids, min_gap=15)
    assert ex[0, 1]  # frames 1 and 2 of one track
    assert ex[1, 0]
    assert not ex[0, 2]  # 39 frames apart
    assert not ex[0, 3]  # a different track is never excluded


def test_the_camera_exclusion_drops_same_identity_same_camera() -> None:
    ex = rs.exclude_same_camera(np.array([1, 1, 1, 2]), np.array([10, 10, 11, 10]))
    assert ex[0, 1]
    assert not ex[0, 2]
    assert not ex[0, 3]


# --- pairs and crops come from the same sequence -------------------------------------------------------------------


def test_pairs_come_from_one_sequence_and_positives_share_a_track() -> None:
    seq = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    ids = np.array([1, 1, 2, 2, 1, 1, 3, 3])  # id 1 exists in both sequences
    pos, neg = rs.sample_pairs(ids, seq, np.zeros((8, 8), bool), n=50, seed=0)
    for i, j in np.vstack([pos, neg]):
        assert seq[i] == seq[j]
        assert i != j
    for i, j in pos:
        assert ids[i] == ids[j]
    for i, j in neg:
        assert ids[i] != ids[j]
    assert len(pos) > 0
    assert len(neg) > 0


def test_track_selection_is_spread_in_time_and_capped() -> None:
    rows = [
        rs.TruthRow(seq='s', frame=f, track=1, box=(0, 0, 40, 40), cls='1') for f in range(1, 101)
    ]
    rows += [
        rs.TruthRow(seq='s', frame=f, track=2, box=(0, 0, 40, 40), cls='1') for f in range(1, 4)
    ]
    picked = rs.select_rows(rows, per_track=5, min_side=16, min_track_crops=4)
    assert {r.track for r in picked} == {1}
    frames = [r.frame for r in picked]
    assert len(frames) == 5
    assert frames == sorted(frames)
    assert frames[0] < 10
    assert frames[-1] > 90


def test_tiny_boxes_are_dropped() -> None:
    rows = [rs.TruthRow('s', f, 1, (0, 0, 8, 40), '1') for f in range(1, 20)]
    assert rs.select_rows(rows, per_track=5, min_side=16, min_track_crops=1) == []


# --- truth readers -------------------------------------------------------------------------------------------------


def test_mot_truth_reader_keeps_flagged_rows_and_the_requested_classes(tmp_path) -> None:
    gt = tmp_path / 'gt.txt'
    gt.write_text(
        '1,5,10,20,30,40,1,1,0.9\n2,5,11,20,30,40,0,1,0.9\n3,6,10,20,30,40,1,2,1\n4,7,1,2,3,4,1,car\n'
    )
    rows = rs.read_mot_truth(gt, 'seq', classes={'1', 'car'})
    assert [(r.frame, r.track, r.cls) for r in rows] == [(1, 5, '1'), (4, 7, 'car')]
    assert rows[0].box == (10, 20, 30, 40)


def test_mot_truth_reader_refuses_a_short_row(tmp_path) -> None:
    gt = tmp_path / 'gt.txt'
    gt.write_text('1,5,10\n')
    with pytest.raises(ValueError, match='columns'):
        rs.read_mot_truth(gt, 'seq', classes=None)


def test_cityflow_label_reader(tmp_path) -> None:
    xml = tmp_path / 'train_label.xml'
    xml.write_text(
        '<?xml version="1.0" encoding="gb2312"?><TrainingImages><Items>'
        '<Item imageName="000001.jpg" vehicleID="0002" cameraID="c001"/>'
        '<Item imageName="000002.jpg" vehicleID="0002" cameraID="c002"/></Items></TrainingImages>'
    )
    items = rs.read_cityflow_labels(xml)
    assert items == [('000001.jpg', 2, 1), ('000002.jpg', 2, 2)]


# --- track vector rule ---------------------------------------------------------------------------------------------


def test_track_vector_rules() -> None:
    v = np.array([[1, 0], [0, 1], [1, 0]], np.float32)
    quality = np.array([0.1, 0.9, 0.2])
    mean = rs.track_vector(v, quality, 'mean')
    assert mean == pytest.approx(np.array([2, 1]) / np.sqrt(5))
    assert rs.track_vector(v, quality, 'best_box') == pytest.approx([0, 1])
    medoid = rs.track_vector(v, quality, 'medoid')
    assert medoid == pytest.approx([1, 0])
    with pytest.raises(ValueError, match='rule'):
        rs.track_vector(v, quality, 'newest')


def test_track_rule_screen_prefers_the_summary_when_the_best_box_is_an_outlier() -> None:
    rng = np.random.default_rng(0)
    d, n_tracks = 16, 6
    centres = _unit(rng, n_tracks, d)
    vecs, ids, frames, quality = [], [], [], []
    for t in range(n_tracks):
        for f in range(10):
            noise = rng.normal(scale=0.05, size=d)
            v = centres[t] + noise
            q = 0.5
            if f in (0, 5):  # the highest-quality crop of each half is an outlier
                v = _unit(rng, 1, d)[0]
                q = 0.99
            vecs.append(v / np.linalg.norm(v))
            ids.append(t)
            frames.append(f)
            quality.append(q)
    out = rs.screen_track_rules(
        np.array(vecs, np.float32), np.array(ids), np.array(frames), np.array(quality)
    )
    assert out['mean'].rank1 >= out['best_box'].rank1
    assert out['mean'].rank1 == 1.0


# --- parity, text recall -------------------------------------------------------------------------------------------


def test_parity_cosines_of_identical_and_orthogonal_rows() -> None:
    a = np.array([[1, 0], [0, 1]], np.float32)
    b = np.array([[1, 0], [1, 0]], np.float32)
    assert rs.parity_cosines(a, b).tolist() == [1.0, 0.0]
    with pytest.raises(ValueError, match='shape'):
        rs.parity_cosines(a, b[:1])


def test_text_to_crop_hit_at_k() -> None:
    text = np.array([[1, 0], [0, 1]], np.float32)
    crops = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.2, 0.9], [0.1, 0.1]], np.float32)
    labels = np.array([0, 0, 1, 1, 1])
    assert rs.text_to_crop_hit_at_k(text, crops, np.array([0, 1]), labels, k=2) == 1.0
    assert (
        rs.text_to_crop_hit_at_k(text, crops, np.array([0, 1]), np.array([1, 1, 0, 0, 0]), k=2)
        == 0.0
    )


# --- token merging (from the paper, no weights) -------------------------------------------------------------------


def test_merging_conserves_size_weighted_mass_and_keeps_the_class_token_first() -> None:
    torch = pytest.importorskip('torch')
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 17, 8, generator=g)
    size = torch.ones(2, 17, 1)
    pos = torch.arange(17).expand(2, -1).clone()
    out = rs.merge_tokens(x, x, size, pos, r=4)
    assert out.x.shape == (2, 13, 8)
    assert torch.allclose(out.size.sum(1), torch.full((2, 1), 17.0))
    assert torch.allclose((out.x * out.size).sum(1), (x * size).sum(1), atol=1e-4)
    assert torch.equal(out.pos[:, 0], torch.zeros(2, dtype=out.pos.dtype))
    assert torch.equal(out.x[:, 0], x[:, 0])
    assert sorted(out.pos[0].tolist()) == sorted(
        set(out.pos[0].tolist())
    )  # every kept token has its own position


def test_identical_tokens_merge_first() -> None:
    torch = pytest.importorskip('torch')
    x = torch.randn(1, 9, 4)
    x[0, 2] = x[0, 3]  # tokens 2 (a side) and 3 (b side) are the same vector
    size = torch.ones(1, 9, 1)
    pos = torch.arange(9)[None]
    out = rs.merge_tokens(x, x, size, pos, r=1)
    assert 2 not in out.pos[0].tolist()
    assert 3 in out.pos[0].tolist()
    assert out.size.max().item() == 2.0


def test_merge_count_is_clamped_and_never_removes_the_class_token() -> None:
    torch = pytest.importorskip('torch')
    x = torch.randn(1, 5, 4)
    out = rs.merge_tokens(x, x, torch.ones(1, 5, 1), torch.arange(5)[None], r=99)
    assert out.x.shape[1] == 3  # a side = 3 tokens, the class token among them, so at most 2 merge
    assert out.pos[0, 0].item() == 0


def test_tome_schedule_removes_r_per_block() -> None:
    assert rs.tome_schedule(blocks=24, r=8) == [8] * 24
    with pytest.raises(ValueError, match='r must'):
        rs.tome_schedule(blocks=24, r=-1)


# --- registry and configuration guards -----------------------------------------------------------------------------


def test_every_candidate_names_a_licence_and_a_published_config() -> None:
    for code, spec in rs.CANDIDATES.items():
        assert spec.licence, code
        assert spec.config, code
    assert {'E1', 'E3p', 'E4', 'E5', 'E6s', 'E6t', 'E7', 'E8'} <= set(rs.CANDIDATES)


def test_comparison_models_are_marked_evaluation_only() -> None:
    assert rs.COMPARISON
    assert all(spec.evaluation_only for spec in rs.COMPARISON.values())
    assert not any(spec.evaluation_only for spec in rs.CANDIDATES.values())


def test_unknown_candidate_is_refused_before_anything_loads() -> None:
    with pytest.raises(SystemExit, match='unknown candidate'):
        rs.resolve_candidates(['E1', 'E99'])


def test_report_is_json_and_names_the_non_commercial_terms() -> None:
    report = rs.build_report(
        config={'sources': ['people=mot:x']}, results=[], notes=rs.DATASET_TERMS
    )
    json.dumps(report)
    assert 'evaluation only' in json.dumps(report).lower()


def test_token_merging_patches_every_block_and_restores_them() -> None:
    torch = pytest.importorskip('torch')
    from torch import nn

    class Attn(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.in_proj_weight = nn.Parameter(torch.randn(3 * d, d))
            self.in_proj_bias = nn.Parameter(torch.zeros(3 * d))

    class Block(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.ln_1, self.ln_2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.attn = Attn(d)
            self.ls_1 = self.ls_2 = self.drop_path1 = self.drop_path2 = nn.Identity()
            self.mlp = nn.Linear(d, d)

        def _call_attn(self, h, attn_mask=None):
            return h * 0.5

        def forward(self, x, attn_mask=None):
            return x

    class Visual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rope = None
            self.blocks = nn.ModuleList(Block(8) for _ in range(3))
            self.transformer = SimpleNamespace(resblocks=self.blocks)

        def forward_features(self, x):
            for block in self.blocks:
                x = block.forward(x)
            return x

    visual = Visual()
    x = torch.randn(2, 17, 8)
    assert visual.forward_features(x).shape == (2, 17, 8)
    with rs.token_merging(visual, 2):
        assert visual.forward_features(x).shape == (2, 11, 8)
    assert visual.forward_features(x).shape == (2, 17, 8)
    assert torch.equal(visual.blocks[0].forward(x), x)


def test_two_head_readout_returns_the_pool_and_its_projection() -> None:
    torch = pytest.importorskip('torch')

    class Visual:
        proj = torch.randn(4, 3)

        def forward_features(self, x, norm=False):
            return x

        def _pool(self, x):
            return x.mean(dim=1)

    x = torch.randn(2, 5, 4)
    pooled, proj = rs.two_head_readout(Visual(), x)
    assert torch.allclose(proj, pooled @ Visual.proj)
    assert pooled.shape == (2, 4)
