"""Encoder screen for track appearance (plan docs/design/v080_rust/14_tracker_reid_plan.md, section 5.2 step 1).

Research script (card TK7c), ships no product code, runs in a research environment with the weights the coordinator
fetches (row R2). It cuts crops of tracked objects, embeds them with each candidate encoder in PyTorch and scores
retrieval; no tracker runs. Per candidate, per group and per crop geometry it reports ROC AUC of same-track pairs,
mAP and rank-1; for candidates that live in the library's search space it also reports in-space parity (cosine of
each crop's vector against E1's box-rule vector of the same crop) and text-to-crop hit rate on COCO val boxes; for
every candidate it screens the track-vector rule (mean of the crops, best box, medoid).

Sources (``--source GROUP=KIND:PATH[:CLASSES]``, repeatable):

* ``mot``: a directory of sequences in MOTChallenge layout (``<seq>/gt/gt.txt``, ``<seq>/img1/<frame>.jpg``); the
  columns are ``frame,id,x,y,w,h,flag,class[,visibility]``, a row with flag 0 is not truth, the class is the numeric
  MOTChallenge class or a class name (the layout ``mot_sets.py`` writes). Used for MOT17 train, DanceTrack val and
  UA-DETRAC converted to that layout. Positives are crops of one track at least ``--min-gap`` frames apart, negatives
  are crops of other tracks of the same sequence only.
* ``cityflow``: AIC21 track 2 ReID (``<root>/train_label.xml`` and ``<root>/image_train/``). The ReID convention:
  positives are the same vehicle on another camera, same-camera pairs of one vehicle are left out.

Candidates: ``--candidates E1,E4,...`` (see ``--list``); the comparison models (``--comparison NAME=WEIGHTS``) are
evaluation-only and are loaded from weights the coordinator exported (TorchScript or ONNX, or torchreid for OSNet).
Token merging (E4) is written here from the paper (Bolya et al., ICLR 2023, arXiv 2210.09461); the reference
repository is CC BY-NC 4.0 and its code is not read or copied.

Dataset and weight terms: see ``DATASET_TERMS`` (printed into every report). Nothing downloaded or exported by this
script is committed or shipped.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
import xml.etree.ElementTree as ET  # nosec B405  the label file is the dataset's own, read from disk
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import torch


BOX_RULE_FILL: Final = 128  # `crop_embed.fill` of the shipped pe_crop_encoder plan (contracts/json/frame_engine_plan_build_cases.json)
GEOMETRY_KINDS: Final = ('box_rule', 'letterbox_black', 'squash', 'center_crop', 'rect')
TRACK_RULES: Final = ('mean', 'best_box', 'medoid')
REFERENCE_GEOMETRY: Final = 'box_rule:224'
TEXT_TEMPLATE: Final = 'a photo of a {}'
DATASET_TERMS: Final = (
    'Crops and weights here are for evaluation only: MOT17 (CC BY-NC-SA 3.0), CityFlow / AIC21 (non-commercial '
    'research; the terms also cover models developed using it), UA-DETRAC (research use) and weights trained on '
    'Market-1501, MSMT17, VeRi-776 or CityFlow are never served, shipped, committed or used to fit a default '
    '(plan 14 section 2.3). The COCO annotations are CC BY 4.0, its images carry their Flickr terms.'
)


# --- crop geometry -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Letterbox:
    new_w: int
    new_h: int
    left: int
    top: int


def letterbox_rect(w: int, h: int, target_w: int, target_h: int) -> Letterbox:
    """`letterbox_rect` of engine/crates/frame_engine/src/geometry.rs: one scale, round half to even, margin split."""
    if w <= 0 or h <= 0:
        msg = f'degenerate size {w}x{h}'
        raise ValueError(msg)
    scale = min(target_h / h, target_w / w)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return Letterbox(new_w, new_h, (target_w - new_w) // 2, (target_h - new_h) // 2)


@dataclass(frozen=True)
class Geometry:
    kind: str
    width: int
    height: int

    @property
    def name(self) -> str:
        return (
            f'{self.kind}:{self.width}'
            if self.width == self.height
            else f'{self.kind}:{self.width}x{self.height}'
        )


def parse_geometry(text: str) -> Geometry:
    kind, _, size = text.partition(':')
    if kind not in GEOMETRY_KINDS:
        msg = f'unknown geometry {text!r}; kinds are {", ".join(GEOMETRY_KINDS)}'
        raise ValueError(msg)
    match = re.fullmatch(r'(\d+)x(\d+)', size) if kind == 'rect' else re.fullmatch(r'(\d+)', size)
    if match is None:
        msg = f'geometry {text!r}: expected {"rect:WxH" if kind == "rect" else kind + ":N"}'
        raise ValueError(msg)
    width = int(match.group(1))
    height = int(match.group(2)) if kind == 'rect' else width
    if width <= 0 or height <= 0:
        msg = f'geometry {text!r}: sizes must be positive'
        raise ValueError(msg)
    return Geometry(kind, width, height)


def cut_crop(
    image: np.ndarray, box: tuple[float, float, float, float], geometry: Geometry
) -> np.ndarray:
    """The crop of ``box`` (x, y, w, h in pixels, clipped to the frame) as ``geometry`` an HxWx3 uint8 canvas.

    PIL's resize is antialiased when it shrinks, as the engine's crop resample is; byte parity with the engine is
    row R2b's job, not this screen's.
    """
    from PIL import Image

    x, y, w, h = box
    frame_h, frame_w = image.shape[:2]
    x1, y1 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    x2, y2 = min(frame_w, int(np.ceil(x + w))), min(frame_h, int(np.ceil(y + h)))
    if x2 <= x1 or y2 <= y1:
        msg = f'box {box} is outside the {frame_w}x{frame_h} frame'
        raise ValueError(msg)
    crop = Image.fromarray(image[y1:y2, x1:x2])
    cw, ch = crop.size
    tw, th = geometry.width, geometry.height
    resample = Image.Resampling.BILINEAR
    if geometry.kind == 'squash':
        return np.asarray(crop.resize((tw, th), resample))
    if geometry.kind == 'center_crop':
        scale = tw / min(cw, ch)
        new_w, new_h = max(tw, round(cw * scale)), max(th, round(ch * scale))
        scaled = np.asarray(crop.resize((new_w, new_h), resample))
        left, top = (new_w - tw) // 2, (new_h - th) // 2
        return scaled[top : top + th, left : left + tw]
    fill = 0 if geometry.kind == 'letterbox_black' else BOX_RULE_FILL
    lb = letterbox_rect(cw, ch, tw, th)
    canvas = np.full((th, tw, 3), fill, np.uint8)
    canvas[lb.top : lb.top + lb.new_h, lb.left : lb.left + lb.new_w] = np.asarray(
        crop.resize((lb.new_w, lb.new_h), resample)
    )
    return canvas


# --- truth readers and crop selection ------------------------------------------------------------------------------


@dataclass(frozen=True)
class TruthRow:
    seq: str
    frame: int
    track: int
    box: tuple[float, float, float, float]
    cls: str


def read_mot_truth(path: Path, seq: str, classes: set[str] | None) -> list[TruthRow]:
    rows: list[TruthRow] = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        cols = line.split(',')
        if len(cols) < 7:
            msg = f'{path}:{number}: {len(cols)} columns, a MOTChallenge truth row has at least 7'
            raise ValueError(msg)
        if float(cols[6]) == 0:
            continue
        raw = cols[7].strip() if len(cols) > 7 else ''
        cls = str(int(float(raw))) if re.fullmatch(r'-?\d+(\.0+)?', raw) else raw
        if classes is not None and cls not in classes:
            continue
        x, y, w, h = (float(c) for c in cols[2:6])
        rows.append(TruthRow(seq, int(cols[0]), int(cols[1]), (x, y, w, h), cls))
    return rows


def select_rows(
    rows: Sequence[TruthRow], per_track: int, min_side: float, min_track_crops: int
) -> list[TruthRow]:
    """At most ``per_track`` crops per track, spread over its life; small boxes and short tracks are dropped."""
    tracks: dict[tuple[str, int], list[TruthRow]] = {}
    for row in sorted(rows, key=lambda r: (r.seq, r.track, r.frame)):
        if min(row.box[2], row.box[3]) >= min_side:
            tracks.setdefault((row.seq, row.track), []).append(row)
    picked: list[TruthRow] = []
    for track_rows in tracks.values():
        if len(track_rows) < min_track_crops:
            continue
        if len(track_rows) <= per_track:
            picked.extend(track_rows)
            continue
        at = np.unique(np.round(np.linspace(0, len(track_rows) - 1, per_track)).astype(int))
        picked.extend(track_rows[i] for i in at)
    return picked


def read_cityflow_labels(path: Path) -> list[tuple[str, int, int]]:
    """``(imageName, vehicleID, camera number)`` of AIC21 track 2's label file (declared gb2312, ASCII in practice)."""
    text = re.sub(r'^\s*<\?xml[^>]*\?>', '', path.read_bytes().decode('utf-8', errors='replace'))
    items = ET.fromstring(text).iter('Item')  # nosec B314  the dataset's own file
    return [
        (i.attrib['imageName'], int(i.attrib['vehicleID']), int(i.attrib['cameraID'].lstrip('cC')))
        for i in items
    ]


# --- retrieval metrics ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Retrieval:
    mean_ap: float
    rank1: float
    queries: int


def exclude_near_frames(frames: np.ndarray, ids: np.ndarray, min_gap: int) -> np.ndarray:
    """Pairs of one track closer than ``min_gap`` frames: neither positive nor negative, so a neighbour frame is not a hit."""
    near = (ids[:, None] == ids[None, :]) & (np.abs(frames[:, None] - frames[None, :]) < min_gap)
    np.fill_diagonal(near, False)
    return np.asarray(near)


def exclude_same_camera(ids: np.ndarray, cams: np.ndarray) -> np.ndarray:
    """The ReID convention: a same-identity pair from one camera is left out."""
    same = (ids[:, None] == ids[None, :]) & (cams[:, None] == cams[None, :])
    np.fill_diagonal(same, False)
    return np.asarray(same)


def retrieval_metrics(
    vecs: np.ndarray, ids: np.ndarray, scope: np.ndarray, exclude: np.ndarray
) -> Retrieval:
    """mAP and rank-1, every crop a query against the others of its scope (a sequence); ``exclude`` pairs are skipped.

    A query with no positive left is not counted. Average precision is scikit-learn's.
    """
    from sklearn.metrics import average_precision_score

    sim = vecs @ vecs.T
    aps: list[float] = []
    firsts: list[float] = []
    index = np.arange(len(ids))
    for q in range(len(ids)):
        cand = (scope == scope[q]) & ~exclude[q] & (index != q)
        truth = (ids == ids[q])[cand]
        if not truth.any():
            continue
        score = sim[q][cand]
        aps.append(float(average_precision_score(truth, score)))
        firsts.append(float(truth[int(np.argmax(score))]))
    if not aps:
        return Retrieval(float('nan'), float('nan'), 0)
    return Retrieval(float(np.mean(aps)), float(np.mean(firsts)), len(aps))


def sample_pairs(
    ids: np.ndarray, scope: np.ndarray, exclude: np.ndarray, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """``n`` positive (same track) and ``n`` negative (other track) index pairs, both ends in one scope."""
    rng = np.random.default_rng(seed)
    count = len(ids)
    groups: dict[tuple[int, int], list[int]] = {}
    by_scope: dict[int, list[int]] = {}
    for i in range(count):
        groups.setdefault((int(scope[i]), int(ids[i])), []).append(i)
        by_scope.setdefault(int(scope[i]), []).append(i)
    multi = [g for g in groups.values() if len(g) > 1]
    pos: list[tuple[int, int]] = []
    neg: list[tuple[int, int]] = []
    for _ in range(n * 50):
        if len(pos) >= n and len(neg) >= n:
            break
        if multi and len(pos) < n:
            group = multi[int(rng.integers(len(multi)))]
            i, j = (int(v) for v in rng.choice(group, 2, replace=False))
            if not exclude[i, j]:
                pos.append((i, j))
        if len(neg) < n:
            i = int(rng.integers(count))
            pool = by_scope[int(scope[i])]
            j = int(pool[int(rng.integers(len(pool)))])
            if ids[i] != ids[j] and not exclude[i, j]:
                neg.append((i, j))
    return np.array(pos, dtype=int).reshape(-1, 2), np.array(neg, dtype=int).reshape(-1, 2)


def pairs_roc_auc(vecs: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    pairs = np.vstack([pos, neg])
    score = np.einsum('ij,ij->i', vecs[pairs[:, 0]], vecs[pairs[:, 1]])
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], score))


# --- the track-vector rule -----------------------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float32)


def track_vector(vecs: np.ndarray, quality: np.ndarray, rule: str) -> np.ndarray:
    """One vector for a track's crops: ``mean`` (the gallery summary), ``best_box`` (highest quality), ``medoid``."""
    if rule == 'mean':
        return _unit(vecs.sum(axis=0))
    if rule == 'best_box':
        return _unit(vecs[int(np.argmax(quality))])
    if rule == 'medoid':
        unit = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        return _unit(vecs[int(np.argmax((unit @ unit.T).mean(axis=1)))])
    msg = f'unknown track-vector rule {rule!r}; rules are {", ".join(TRACK_RULES)}'
    raise ValueError(msg)


def screen_track_rules(
    vecs: np.ndarray, ids: np.ndarray, frames: np.ndarray, quality: np.ndarray
) -> dict[str, Retrieval]:
    """Each track's earlier half summarised by a rule is the query, its later half the gallery entry; ranked over tracks."""
    result: dict[str, Retrieval] = {}
    for rule in TRACK_RULES:
        queries, gallery, track_ids = [], [], []
        for t in np.unique(ids):
            at = np.where(ids == t)[0]
            cut = np.median(frames[at])
            early, late = at[frames[at] <= cut], at[frames[at] > cut]
            if len(early) == 0 or len(late) == 0:
                continue
            queries.append(track_vector(vecs[early], quality[early], rule))
            gallery.append(track_vector(vecs[late], quality[late], rule))
            track_ids.append(t)
        n = len(track_ids)
        if n < 2:
            result[rule] = Retrieval(float('nan'), float('nan'), 0)
            continue
        side = np.r_[np.zeros(n, int), np.ones(n, int)]
        exclude = side[:, None] == side[None, :]
        result[rule] = retrieval_metrics(
            np.vstack([queries, gallery]),
            np.r_[track_ids, track_ids],
            np.zeros(2 * n, int),
            exclude,
        )
    return result


# --- in-space parity and text-to-crop ------------------------------------------------------------------------------


def parity_cosines(vecs: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if vecs.shape != reference.shape:
        msg = f'shape {vecs.shape} against {reference.shape}'
        raise ValueError(msg)
    num = np.einsum('ij,ij->i', vecs, reference)
    norms = np.linalg.norm(vecs, axis=1) * np.linalg.norm(reference, axis=1)
    return np.asarray(num / np.maximum(norms, 1e-12))


def text_to_crop_hit_at_k(
    text: np.ndarray, crops: np.ndarray, text_labels: np.ndarray, crop_labels: np.ndarray, k: int
) -> float:
    """Mean over class texts of the share of the ``k`` best crops that carry that class (1.0: all k are right)."""
    top = np.argsort(-(text @ crops.T), axis=1)[:, :k]
    return float(
        np.mean([(crop_labels[top[t]] == label).mean() for t, label in enumerate(text_labels)])
    )


# --- token merging, from the paper ---------------------------------------------------------------------------------


@dataclass
class Merged:
    x: torch.Tensor
    size: torch.Tensor
    pos: torch.Tensor


def tome_schedule(blocks: int, r: int) -> list[int]:
    if r < 0:
        msg = f'r must not be negative, got {r}'
        raise ValueError(msg)
    return [r] * blocks


def merge_tokens(
    metric: torch.Tensor, x: torch.Tensor, size: torch.Tensor, pos: torch.Tensor, r: int
) -> Merged:
    """Bipartite soft matching (Bolya et al. 2022, Algorithm 1): ``r`` tokens of the even side merge into their most
    similar odd-side token by size-weighted average; token 0 (the class token) never merges.

    ``x`` holds size-weighted averages, ``size`` how many original tokens each stands for, ``pos`` the original grid
    index each kept token keeps (the odd-side partner's), which the rotary embedding reads.
    """
    import torch as t

    count, channels = x.shape[1], x.shape[2]
    a_count = (count + 1) // 2
    r = min(r, a_count - 1)
    if r <= 0:
        return Merged(x, size, pos)
    unit = metric / metric.norm(dim=-1, keepdim=True)
    sim = unit[:, 0::2] @ unit[:, 1::2].transpose(1, 2)
    sim[:, 0, :] = -t.inf
    node_max, node_idx = sim.max(dim=-1)
    order = node_max.argsort(dim=-1, descending=True)
    merged_src, kept_src = order[:, :r], order[:, r:].sort(dim=-1).values
    dst = node_idx.gather(1, merged_src)

    xa, xb, sa, sb = x[:, 0::2], x[:, 1::2], size[:, 0::2], size[:, 1::2]
    wide = (-1, -1, channels)
    moved_x = (xa * sa).gather(1, merged_src[..., None].expand(wide))
    moved_s = sa.gather(1, merged_src[..., None])
    sb_new = sb.scatter_add(1, dst[..., None], moved_s)
    xb_new = (xb * sb).scatter_add(1, dst[..., None].expand(wide), moved_x) / sb_new
    return Merged(
        t.cat([xa.gather(1, kept_src[..., None].expand(wide)), xb_new], dim=1),
        t.cat([sa.gather(1, kept_src[..., None]), sb_new], dim=1),
        t.cat([pos[:, 0::2].gather(1, kept_src), pos[:, 1::2]], dim=1),
    )


@contextlib.contextmanager
def token_merging(visual: Any, r: int) -> Iterator[None]:
    """Merge ``r`` tokens between the attention and the MLP of every block of a perception_models ``VisionTransformer``.

    The block follows ``ResidualAttentionBlock`` of facebookresearch/perception_models ``core/vision_encoder/pe.py``
    and the rotary tables of ``rope.py`` (``Rope2D.freq``, one row per token) are gathered by the kept tokens'
    original positions. Proportional attention (a log-size bias on the keys) is not applied: PE's attention is a fused
    scaled-dot-product call without a bias input, so this is plain ToMe, and the screen reports it as such.
    """
    import torch.nn.functional as fn

    blocks = visual.transformer.resblocks
    schedule = tome_schedule(len(blocks), r)
    rope = visual.rope
    state: dict[str, Any] = {}
    saved_forward = visual.forward_features
    saved_blocks = [b.forward for b in blocks]

    def forward_features(*args: Any, **kwargs: Any) -> Any:
        state.clear()
        try:
            return saved_forward(*args, **kwargs)
        finally:
            if rope is not None and 'freq' in state:
                rope.freq = state['freq']

    def make(block: Any, drop: int) -> Any:
        def forward(x: torch.Tensor, attn_mask: Any = None) -> torch.Tensor:
            import torch as t

            if 'pos' not in state:
                state['pos'] = t.arange(x.shape[1], device=x.device).expand(x.shape[0], -1).clone()
                state['size'] = t.ones(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
                if rope is not None:
                    state['freq'] = rope.freq
            if rope is not None:
                rope.freq = state['freq'][0][state['pos']]
            h = block.ln_1(x)
            x = x + block.drop_path1(block.ls_1(block._call_attn(h, attn_mask=attn_mask)))
            width = h.shape[-1]
            keys = fn.linear(
                h,
                block.attn.in_proj_weight[width : 2 * width],
                block.attn.in_proj_bias[width : 2 * width],
            )
            out = merge_tokens(keys, x, state['size'], state['pos'], drop)
            state['size'], state['pos'] = out.size, out.pos
            x = out.x
            mixed: torch.Tensor = x + block.drop_path2(block.ls_2(block.mlp(block.ln_2(x))))
            return mixed

        return forward

    visual.forward_features = forward_features
    for block, drop in zip(blocks, schedule, strict=True):
        block.forward = make(block, drop)
    try:
        yield
    finally:
        visual.forward_features = saved_forward
        for block, original in zip(blocks, saved_blocks, strict=True):
            block.forward = original


def two_head_readout(visual: Any, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E7: the pooled feature before the final projection (the ReID vector) and the projected output (the search vector),
    from one forward (``VisionTransformer.forward`` of perception_models is ``_pool`` then ``@ proj``)."""
    pooled = visual._pool(visual.forward_features(images, norm=True))
    return pooled, pooled @ visual.proj


# --- candidates ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    kind: str  # pe | pe_tome | pe_two_head | pe_int8_proxy | open_clip | external
    config: str
    licence: str
    heads: tuple[str, ...] = ('out',)
    box_space: tuple[str, ...] = ()  # heads whose vectors live in the library's search space
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    pretrained: str = ''
    fixed_geometry: Geometry | None = None
    evaluation_only: bool = False
    note: str = ''


_APACHE_PE = (
    'Apache-2.0 (facebookresearch/perception_models LICENSE; weights under LICENSE.PE, Apache-2.0)'
)

CANDIDATES: Final[dict[str, Candidate]] = {
    'E1': Candidate(
        'pe',
        'PE-Core-L14-336',
        _APACHE_PE,
        box_space=('out',),
        note='the shipped crop encoder; E2 is E1 at a smaller canvas',
    ),
    'E3p': Candidate(
        'pe_int8_proxy',
        'PE-Core-L14-336',
        _APACHE_PE,
        box_space=('out',),
        note='torch dynamic INT8 Linear on CPU: a proxy for the ModelOpt/TensorRT recipe, not that recipe',
    ),
    'E4': Candidate(
        'pe_tome',
        'PE-Core-L14-336',
        _APACHE_PE,
        box_space=('out',),
        note='ToMe from the paper, no proportional attention',
    ),
    'E5': Candidate('pe', 'PE-Core-B16-224', _APACHE_PE),
    'E6s': Candidate('pe', 'PE-Core-S16-384', _APACHE_PE),
    'E6t': Candidate('pe', 'PE-Core-T16-384', _APACHE_PE),
    'E7': Candidate(
        'pe_two_head', 'PE-Core-L14-336', _APACHE_PE, heads=('pooled', 'proj'), box_space=('proj',)
    ),
    'E8': Candidate(
        'open_clip',
        'MobileCLIP2-S2',
        'apple-amlr (as already shipped)',
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        pretrained='dfndr2b',
        note='recipe is the centred square: use center_crop geometry',
    ),
}

COMPARISON: Final[dict[str, Candidate]] = {
    'osnet_x1_0': Candidate(
        'external',
        'torchreid osnet_x1_0 (MSMT17 weights)',
        'code MIT; weights trained on non-commercial data',
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        fixed_geometry=Geometry('rect', 128, 256),
        evaluation_only=True,
    ),
    'clipreid_b16': Candidate(
        'external',
        'CLIP-ReID ViT-B/16 (TorchScript export)',
        'code MIT; weights trained on non-commercial data',
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
        fixed_geometry=Geometry('rect', 128, 256),
        evaluation_only=True,
    ),
    'fastreid_sbs_r50': Candidate(
        'external',
        'FastReID SBS-R50 (TorchScript export)',
        'code Apache-2.0; weights trained on non-commercial data',
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        fixed_geometry=Geometry('rect', 128, 256),
        evaluation_only=True,
    ),
    'reidentificationnet': Candidate(
        'external',
        'NVIDIA TAO ReIdentificationNet (ONNX)',
        'NVIDIA model terms (NGC card)',
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        fixed_geometry=Geometry('rect', 128, 256),
        evaluation_only=True,
    ),
}


def resolve_candidates(codes: Sequence[str]) -> list[str]:
    unknown = [c for c in codes if c not in CANDIDATES and c not in COMPARISON]
    if unknown:
        msg = f'unknown candidate {", ".join(unknown)}; known: {", ".join([*CANDIDATES, *COMPARISON])}'
        raise SystemExit(msg)
    return list(codes)


class Embedder:
    """Loads one candidate and turns uint8 crops into L2-normalised vectors, one array per head."""

    def __init__(
        self, code: str, spec: Candidate, device: str, weights: Path | None, tome_r: int
    ) -> None:
        import torch as t

        self.code, self.spec, self.device, self.tome_r = code, spec, device, tome_r
        self.model: Any = None
        self.tokenizer: Any = None
        self._load(weights)
        self.mean = t.tensor(spec.mean, device=device).view(1, 3, 1, 1)
        self.std = t.tensor(spec.std, device=device).view(1, 3, 1, 1)

    def _load(self, weights: Path | None) -> None:
        spec = self.spec
        if spec.kind.startswith('pe'):
            from core.vision_encoder import pe, transforms

            self.model = (
                pe.CLIP.from_config(spec.config, pretrained=True).to(self.device).train(False)
            )
            self.tokenizer = transforms.get_text_tokenizer(self.model.context_length)
            if spec.kind == 'pe_int8_proxy':
                import torch as t

                self.model = t.ao.quantization.quantize_dynamic(
                    self.model.cpu(), {t.nn.Linear}, dtype=t.qint8
                )
                self.device = 'cpu'
        elif spec.kind == 'open_clip':
            import open_clip

            self.model, _, _ = open_clip.create_model_and_transforms(
                spec.config, pretrained=spec.pretrained
            )
            self.model = self.model.to(self.device).train(False)
            self.tokenizer = open_clip.get_tokenizer(spec.config)
        elif weights is None:
            msg = f'{self.code}: comparison models need --comparison {self.code}=<weights file>'
            raise SystemExit(msg)
        else:
            self._load_external(weights)

    def _load_external(self, weights: Path) -> None:
        import torch as t

        if weights.suffix == '.onnx':
            import onnxruntime as ort

            self.model = ort.InferenceSession(
                str(weights), providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
        elif self.code == 'osnet_x1_0':
            import torchreid

            net = torchreid.models.build_model('osnet_x1_0', num_classes=1, pretrained=False)
            torchreid.utils.load_pretrained_weights(net, str(weights))
            self.model = net.to(self.device).train(False)
        else:
            self.model = t.jit.load(str(weights), map_location=self.device).train(False)

    def preprocess(self, crops: np.ndarray) -> torch.Tensor:
        import torch as t

        x = t.from_numpy(crops).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        return (x - self.mean) / self.std

    def encode(self, crops: np.ndarray, batch: int = 64) -> dict[str, np.ndarray]:
        import torch as t

        out: dict[str, list[np.ndarray]] = {h: [] for h in self.spec.heads}
        with t.inference_mode():
            for start in range(0, len(crops), batch):
                x = self.preprocess(crops[start : start + batch])
                for head, vec in self._forward(x).items():
                    out[head].append(vec)
        return {h: _normalise(np.concatenate(v)) for h, v in out.items()}

    def _forward(self, x: torch.Tensor) -> dict[str, np.ndarray]:
        kind = self.spec.kind
        if kind == 'pe_two_head':
            pooled, proj = two_head_readout(self.model.visual, x)
            return {'pooled': pooled.float().cpu().numpy(), 'proj': proj.float().cpu().numpy()}
        if kind == 'pe_tome':
            with token_merging(self.model.visual, self.tome_r):
                return {'out': self.model.encode_image(x).float().cpu().numpy()}
        if kind in ('pe', 'pe_int8_proxy', 'open_clip'):
            return {'out': self.model.encode_image(x).float().cpu().numpy()}
        if hasattr(self.model, 'run'):
            name = self.model.get_inputs()[0].name
            return {'out': np.asarray(self.model.run(None, {name: x.cpu().numpy()})[0])}
        return {'out': self.model(x).float().cpu().numpy()}

    def encode_text(self, texts: list[str]) -> np.ndarray | None:
        import torch as t

        if self.tokenizer is None:
            return None
        with t.inference_mode():
            tokens = self.tokenizer(texts).to(self.device)
            return _normalise(self.model.encode_text(tokens).float().cpu().numpy())


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(len(v), -1)
    return np.asarray(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))


# --- sources and the run -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    group: str
    kind: str
    path: Path
    classes: frozenset[str] | None


def parse_source(text: str) -> Source:
    group, _, rest = text.partition('=')
    kind, _, rest = rest.partition(':')
    path, _, classes = rest.partition(':')
    if not group or kind not in ('mot', 'cityflow') or not path:
        msg = f'--source {text!r}: expected GROUP=mot|cityflow:PATH[:CLASS,CLASS]'
        raise SystemExit(msg)
    return Source(group, kind, Path(path), frozenset(classes.split(',')) if classes else None)


@dataclass
class CropSet:
    """The crops of one group: where each is cut from and the labels the metrics need."""

    paths: list[Path]
    boxes: list[tuple[float, float, float, float] | None]
    ids: np.ndarray
    scope: np.ndarray
    frames: np.ndarray
    cams: np.ndarray
    quality: np.ndarray
    exclude: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.exclude = np.zeros((len(self.ids), len(self.ids)), bool)


def load_mot_group(source: Source, args: argparse.Namespace) -> CropSet:
    rows: list[TruthRow] = []
    images: dict[tuple[str, int], Path] = {}
    seqs = sorted(
        p for p in source.path.glob(args.sequence_glob) if (p / 'gt' / 'gt.txt').is_file()
    )
    for seq_dir in seqs[: args.max_sequences]:
        found = read_mot_truth(
            seq_dir / 'gt' / 'gt.txt', seq_dir.name, set(source.classes) if source.classes else None
        )
        rows.extend(found)
        for img in (seq_dir / 'img1').iterdir():
            if img.stem.isdigit():
                images[(seq_dir.name, int(img.stem))] = img
    picked = [
        r
        for r in select_rows(rows, args.per_track, args.min_side, args.min_track_crops)
        if (r.seq, r.frame) in images
    ]
    seq_index = {s: i for i, s in enumerate(sorted({r.seq for r in picked}))}
    crops = _cap(
        CropSet(
            [images[(r.seq, r.frame)] for r in picked],
            [r.box for r in picked],
            np.array([r.track for r in picked]),
            np.array([seq_index[r.seq] for r in picked]),
            np.array([r.frame for r in picked]),
            np.zeros(len(picked), int),
            np.array([r.box[2] * r.box[3] for r in picked], float),
        ),
        args.max_crops,
    )
    crops.exclude = exclude_near_frames(crops.frames, crops.ids, args.min_gap)
    return crops


def load_cityflow_group(source: Source, args: argparse.Namespace) -> CropSet:
    labels = read_cityflow_labels(source.path / 'train_label.xml')
    per_id: dict[int, list[tuple[str, int]]] = {}
    for name, vehicle, cam in labels:
        per_id.setdefault(vehicle, []).append((name, cam))
    kept = [
        (n, v, c)
        for v, items in sorted(per_id.items())
        if len(items) >= args.min_track_crops
        for n, c in items[: args.per_track]
    ]
    crops = _cap(
        CropSet(
            [source.path / 'image_train' / n for n, _, _ in kept],
            [None] * len(kept),
            np.array([v for _, v, _ in kept]),
            np.zeros(len(kept), int),
            np.arange(len(kept)),
            np.array([c for _, _, c in kept]),
            np.ones(len(kept)),
        ),
        args.max_crops,
    )
    crops.exclude = exclude_same_camera(crops.ids, crops.cams)
    return crops


def _cap(crops: CropSet, limit: int) -> CropSet:
    if len(crops.ids) <= limit:
        return crops
    keep = np.sort(np.random.default_rng(0).choice(len(crops.ids), limit, replace=False))
    return CropSet(
        [crops.paths[i] for i in keep],
        [crops.boxes[i] for i in keep],
        crops.ids[keep],
        crops.scope[keep],
        crops.frames[keep],
        crops.cams[keep],
        crops.quality[keep],
    )


def cut_all(crops: CropSet, geometry: Geometry) -> np.ndarray:
    from PIL import Image

    out = np.empty((len(crops.paths), geometry.height, geometry.width, 3), np.uint8)
    cache: tuple[Path, np.ndarray] | None = None
    for i, (path, box) in enumerate(zip(crops.paths, crops.boxes, strict=True)):
        if cache is None or cache[0] != path:
            cache = (path, np.asarray(Image.open(path).convert('RGB')))
        image = cache[1]
        out[i] = cut_crop(
            image, box if box is not None else (0, 0, image.shape[1], image.shape[0]), geometry
        )
    return out


def score_group(vecs: np.ndarray, crops: CropSet, seed: int, pairs: int) -> dict[str, Any]:
    pos, neg = sample_pairs(crops.ids, crops.scope, crops.exclude, pairs, seed)
    ret = retrieval_metrics(vecs, crops.ids, crops.scope, crops.exclude)
    rules = (
        screen_track_rules(vecs, crops.ids, crops.frames, crops.quality)
        if crops.cams.max() == 0
        else {}
    )
    return {
        'auc': pairs_roc_auc(vecs, pos, neg),
        'map': ret.mean_ap,
        'rank1': ret.rank1,
        'queries': ret.queries,
        'pos_pairs': len(pos),
        'neg_pairs': len(neg),
        'track_rule': {
            k: {'map': v.mean_ap, 'rank1': v.rank1, 'queries': v.queries} for k, v in rules.items()
        },
    }


def coco_crops(
    instances: Path, images: Path, per_class: int
) -> tuple[CropSet, np.ndarray, list[str]]:
    data = json.loads(instances.read_text())
    names = {c['id']: c['name'] for c in data['categories']}
    files = {i['id']: images / i['file_name'] for i in data['images']}
    taken: dict[int, int] = {}
    paths: list[Path] = []
    boxes: list[tuple[float, float, float, float] | None] = []
    labels: list[int] = []
    for ann in sorted(data['annotations'], key=lambda a: a['id']):
        cat = ann['category_id']
        if ann.get('iscrowd') or min(ann['bbox'][2:]) < 32 or taken.get(cat, 0) >= per_class:
            continue
        taken[cat] = taken.get(cat, 0) + 1
        paths.append(files[ann['image_id']])
        x, y, w, h = ann['bbox']
        boxes.append((x, y, w, h))
        labels.append(cat)
    n = len(paths)
    crops = CropSet(
        paths, boxes, np.array(labels), np.zeros(n, int), np.arange(n), np.zeros(n, int), np.ones(n)
    )
    classes = sorted(set(labels))
    return crops, np.array(labels), [names[c] for c in classes]


def build_report(
    config: dict[str, Any], results: list[dict[str, Any]], notes: str
) -> dict[str, Any]:
    versions: dict[str, str] = {'python': sys.version.split()[0], 'numpy': np.__version__}
    for module in ('torch', 'sklearn', 'PIL'):
        with contextlib.suppress(ImportError):
            versions[module] = __import__(module).__version__
    return {'notes': notes, 'config': config, 'versions': versions, 'results': results}


def run(args: argparse.Namespace) -> dict[str, Any]:
    codes = resolve_candidates(args.candidates)
    weights = dict(item.split('=', 1) for item in args.comparison)
    geometries = [parse_geometry(g) for g in args.geometries]
    reference_geometry = parse_geometry(REFERENCE_GEOMETRY)
    embedders = {
        c: Embedder(
            c,
            CANDIDATES.get(c) or COMPARISON[c],
            args.device,
            Path(weights[c]) if c in weights else None,
            args.tome_r,
        )
        for c in dict.fromkeys(['E1', *codes])
    }
    results: list[dict[str, Any]] = []
    loaders = {'mot': load_mot_group, 'cityflow': load_cityflow_group}
    work: list[tuple[str, CropSet, np.ndarray | None, list[str]]] = []
    sources = [parse_source(s) for s in args.source]
    work.extend((src.group, loaders[src.kind](src, args), None, []) for src in sources)
    if args.coco_instances:
        coco_set, coco_labels, coco_names = coco_crops(
            Path(args.coco_instances), Path(args.coco_images), args.coco_per_class
        )
        work.append(('coco_text', coco_set, coco_labels, coco_names))
    for group, crops, labels, class_names in work:
        reference = embedders['E1'].encode(cut_all(crops, reference_geometry))['out']
        for geometry in geometries:
            cuts = cut_all(crops, geometry)
            for code in codes:
                emb = embedders[code]
                geo = emb.spec.fixed_geometry
                if geo is not None and geo != geometry:
                    cuts_used, used = cut_all(crops, geo), geo
                else:
                    cuts_used, used = cuts, geometry
                for head, vecs in emb.encode(cuts_used).items():
                    row: dict[str, Any] = {
                        'group': group,
                        'candidate': code,
                        'head': head,
                        'geometry': used.name,
                        'crops': len(vecs),
                        'evaluation_only': emb.spec.evaluation_only,
                        'config': emb.spec.config,
                    }
                    if labels is None:
                        row.update(score_group(vecs, crops, args.seed, args.pairs))
                    if head in emb.spec.box_space:
                        cos = parity_cosines(vecs, reference)
                        row['parity'] = {
                            'mean': float(cos.mean()),
                            'p05': float(np.percentile(cos, 5)),
                            'min': float(cos.min()),
                        }
                        text = (
                            emb.encode_text([TEXT_TEMPLATE.format(n) for n in class_names])
                            if labels is not None
                            else None
                        )
                        ref_text = embedders['E1'].encode_text(
                            [TEXT_TEMPLATE.format(n) for n in class_names]
                        )
                        if text is not None and ref_text is not None and labels is not None:
                            ids = np.array(sorted(set(labels.tolist())))
                            row['text_hit_at_10'] = text_to_crop_hit_at_k(
                                text, vecs, ids, labels, 10
                            )
                            row['text_hit_at_10_E1'] = text_to_crop_hit_at_k(
                                ref_text, reference, ids, labels, 10
                            )
                    results.append(row)
    return build_report(
        {k: v for k, v in vars(args).items() if k != 'func'}, results, DATASET_TERMS
    )


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        '--list',
        action='store_true',
        help='print the candidates and the comparison models, then exit',
    )
    p.add_argument('--source', action='append', default=[], metavar='GROUP=KIND:PATH[:CLASSES]')
    p.add_argument('--candidates', type=lambda s: s.split(','), default=['E1'])
    p.add_argument('--comparison', action='append', default=[], metavar='NAME=WEIGHTS')
    p.add_argument('--geometries', type=lambda s: s.split(','), default=[REFERENCE_GEOMETRY])
    p.add_argument('--coco-instances')
    p.add_argument('--coco-images')
    p.add_argument('--coco-per-class', type=int, default=50)
    p.add_argument('--sequence-glob', default='*')
    p.add_argument('--max-sequences', type=int, default=1000)
    p.add_argument('--per-track', type=int, default=8)
    p.add_argument('--min-track-crops', type=int, default=4)
    p.add_argument('--min-side', type=float, default=32.0)
    p.add_argument(
        '--min-gap',
        type=int,
        default=15,
        help='frames between two crops of one track to count as a pair',
    )
    p.add_argument('--max-crops', type=int, default=6000)
    p.add_argument('--pairs', type=int, default=20000)
    p.add_argument('--tome-r', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', type=Path)
    args = p.parse_args(argv)
    if args.list:
        for code, spec in {**CANDIDATES, **COMPARISON}.items():
            print(
                f'{code}\t{spec.config}\t{spec.licence}\t{"evaluation-only" if spec.evaluation_only else "shippable"}'
            )
        return 0
    if bool(args.coco_instances) != bool(args.coco_images):
        p.error('--coco-instances and --coco-images go together')
    if not args.source and not args.coco_instances:
        p.error('give at least one --source or --coco-instances')
    report = run(args)
    text = json.dumps(report, indent=2, default=float)
    if args.out:
        args.out.write_text(text + '\n')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
