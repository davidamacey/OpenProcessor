"""A NumPy FP32 forward of an Ultralytics detection graph, built only from ``model.json``'s ``spec`` and the
safetensors tensors (plan section 6.6).

This is the converter's check that the file alone reproduces the source framework: nothing here imports torch,
Ultralytics or reads a pickle. It interprets the descriptor tree that ``yolo_spec`` wrote (``type``, ``attrs``,
``children`` per module) and so also answers ``expected_shapes``: the tensor names and shapes the descriptor
requires, computed from the descriptor and not from the file, which is what the structural verifier holds the
file to. The Rust ``reference/`` module mirrors these functions op by op.

Sources: Ultralytics 8.4.220 ``nn/modules/{conv,block,head}.py`` (``Conv``, ``C3k2``, ``C3k``, ``Bottleneck``,
``SPPF``, ``C2PSA``, ``PSABlock``, ``Attention``, ``Detect``, ``DFL``), ``utils/tal.py`` (``make_anchors``,
``dist2bbox``), ``engine/exporter.py`` (``NMSModel``). Ties follow ONNX ``TopK`` (the lower index wins), which
``tests/export/test_yolo_converter.py`` measures against ONNX Runtime.

The oriented-box head follows ``OBB.forward_head`` / ``OBB26.forward_head`` and ``utils/tal.py`` ``dist2rbox``; its NMS is
``utils/nms.py`` ``non_max_suppression(rotated=True)`` with ``TorchNMS.fast_nms`` over ``utils/metrics.py``
``batch_probiou``: a box is dropped when ANY earlier (higher scored) box overlaps it above the threshold, whether or
not that earlier box was itself dropped, and the sort is ``torch.argsort(descending=True)``, which is not stable
(the engine breaks equal scores toward the lower index; ``tests/export/test_yolo_converter.py`` pins the source
line and measures torch). The classify head follows ``Classify.forward``: ``Conv``, mean over the map, ``Linear``,
``softmax(1)``. ``regularize_rboxes`` of ``utils/ops.py`` has no caller in 8.4.220 and is not applied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from weights.common import ConversionError


Spec = Mapping[str, Any]
Tensors = Mapping[str, np.ndarray]
_F32 = np.float32


# ----------------------------------------------------------------------------------------------- shapes


def expected_shapes(spec: Spec) -> dict[str, tuple[int, ...]]:
    """Every tensor the descriptor tree needs, with its shape (nothing else is expected in the file)."""
    shapes: dict[str, tuple[int, ...]] = {}
    for layer in spec['layers']:
        _shapes(layer, f'model.{layer["index"]}', shapes)
    return shapes


def _shapes(desc: Spec, path: str, out: dict[str, tuple[int, ...]]) -> None:
    kind, a = desc['type'], desc['attrs']
    if kind in ('Conv', 'DWConv', 'Conv2d'):
        base = f'{path}.conv' if kind != 'Conv2d' else path
        out[f'{base}.weight'] = (a['c2'], a['c1'] // a['g'], *a['k'])
        out[f'{base}.bias'] = (a['c2'],)
    elif kind == 'Linear':
        out[f'{path}.weight'] = (a['out_features'], a['in_features'])
        out[f'{path}.bias'] = (a['out_features'],)
    for name, child in desc.get('children', {}).items():
        _shapes(child, f'{path}.{name}', out)


# ----------------------------------------------------------------------------------------------- ops


def silu(x: np.ndarray) -> np.ndarray:
    with np.errstate(over='ignore'):
        return (x / (1.0 + np.exp(-x))).astype(_F32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    with np.errstate(over='ignore'):
        return (1.0 / (1.0 + np.exp(-x))).astype(_F32)


def softmax(x: np.ndarray, axis: int) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return np.asarray(e / e.sum(axis=axis, keepdims=True), dtype=_F32)


def conv2d(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    stride: tuple[int, int],
    pad: tuple[int, int],
    groups: int,
) -> np.ndarray:
    """NCHW cross-correlation with bias; zero padding ``pad``; dilation 1."""
    n, c, _, _ = x.shape
    o, cg, kh, kw = w.shape
    if c != cg * groups or o % groups:
        raise ConversionError(f'conv: {c} input channels, weight {w.shape}, groups {groups}')
    xp = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1])), mode='constant')
    sh, sw = stride
    ho = (xp.shape[2] - kh) // sh + 1
    wo = (xp.shape[3] - kw) // sw + 1
    out = np.empty((n, o, ho, wo), dtype=_F32)
    og = o // groups
    for g in range(groups):
        xs = xp[:, g * cg : (g + 1) * cg]
        ws = w[g * og : (g + 1) * og]
        if cg == 1 and groups == c:  # depthwise: one tap at a time, no im2col
            acc = np.zeros((n, og, ho, wo), dtype=_F32)
            for i in range(kh):
                for j in range(kw):
                    tap = xs[:, :, i : i + sh * ho : sh, j : j + sw * wo : sw]
                    acc += tap * ws[:, 0, i, j].reshape(1, -1, 1, 1)
            out[:, g * og : (g + 1) * og] = acc
            continue
        for k in range(n):
            win = np.lib.stride_tricks.sliding_window_view(xs[k], (kh, kw), axis=(1, 2))
            win = win[:, ::sh, ::sw]  # (cg, ho, wo, kh, kw)
            cols = win.transpose(1, 2, 0, 3, 4).reshape(ho * wo, cg * kh * kw)
            res = cols @ ws.reshape(og, -1).T  # (ho*wo, og)
            out[k, g * og : (g + 1) * og] = res.T.reshape(og, ho, wo)
    return out + b.reshape(1, -1, 1, 1).astype(_F32)


def max_pool(x: np.ndarray, k: int) -> np.ndarray:
    """``MaxPool2d(k, stride=1, padding=k // 2)``: padding counts as minus infinity."""
    p = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode='constant', constant_values=-np.inf)
    win = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(2, 3))
    return win.max(axis=(4, 5)).astype(_F32)


_HEADS = ('Detect', 'OBB', 'OBB26', 'Classify')

# ------------------------------------------------------------------------------------------- the graph


class YoloNumpy:
    """The interpreter: ``run(image)`` returns every layer output, the raw head and the final rows."""

    def __init__(self, spec: Spec, tensors: Tensors) -> None:
        self.spec = spec
        self.tensors = tensors
        self.layers = list(spec['layers'])
        head = self.layers[-1]
        if head['type'] not in _HEADS or head['index'] != len(self.layers) - 1:
            raise ConversionError(f'the last layer must be one of the heads {sorted(_HEADS)}')
        self._dispatch: dict[str, Callable[[Spec, str, Any], Any]] = {
            'Conv': self._conv,
            'DWConv': self._conv,
            'Conv2d': self._conv,
            'Linear': self._linear,
            'Sequential': self._sequential,
            'Bottleneck': self._bottleneck,
            'C3k': self._c3k,
            'C3k2': self._c3k2,
            'SPPF': self._sppf,
            'C2PSA': self._c2psa,
            'PSABlock': self._psa_block,
            'Attention': self._attention,
            'Upsample': self._upsample,
            'Concat': self._concat,
        }

    def run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """``image``: float32 ``[B, 3, H, W]`` in 0..1. Keys: ``model.<i>`` per layer before the head,
        ``head.boxes`` and ``head.scores`` (raw), ``output`` (the served ``[B, max_det, 6]`` rows)."""
        outs: dict[int, Any] = {}
        record: dict[str, np.ndarray] = {}
        x = image.astype(_F32)
        for layer in self.layers[:-1]:
            i, src = layer['index'], layer['from']
            inp = (
                [x if f == -1 else outs[f] for f in src]
                if isinstance(src, list)
                else (x if src == -1 else outs[src])
            )
            x = self._module(layer, f'model.{i}', inp)
            outs[i] = record[f'model.{i}'] = x
        head = self.layers[-1]
        sources = head['from'] if isinstance(head['from'], list) else [head['from']]
        feats = [outs[f] if f != -1 else x for f in sources]
        if head['type'] == 'Classify':
            logits = self._classify_logits(head, f'model.{head["index"]}', feats)
            record['head.logits'], record['output'] = logits, softmax(logits, axis=1)
            return record
        boxes, scores = self._head_raw(head, feats)
        record['head.boxes'], record['head.scores'] = boxes, scores
        if head['type'] == 'Detect':
            record['output'] = self._postprocess(head, feats, boxes, scores, image.shape[2:])
        else:
            angle = self._angle_raw(head, feats)
            record['head.angle'] = angle
            record['output'] = self._obb_postprocess(head, feats, (boxes, scores, angle))
        return record

    # -- modules

    def _module(self, desc: Spec, path: str, x: Any) -> Any:
        kind = desc['type']
        method = self._dispatch.get(kind)
        if method is None:
            raise ConversionError(f'{path}: no NumPy forward for module type {kind!r}')
        return method(desc, path, x)

    def _child(self, desc: Spec, name: str, path: str, x: Any) -> Any:
        return self._module(desc['children'][name], f'{path}.{name}', x)

    def _sequential(self, desc: Spec, path: str, x: Any) -> Any:
        for name in sorted(desc.get('children', {}), key=int):
            x = self._child(desc, name, path, x)
        return x

    def _bottleneck(self, desc: Spec, path: str, x: np.ndarray) -> Any:
        y = self._child(desc, 'cv2', path, self._child(desc, 'cv1', path, x))
        return x + y if desc['attrs']['add'] else y

    def _c3k(self, desc: Spec, path: str, x: np.ndarray) -> Any:
        m = self._child(desc, 'm', path, self._child(desc, 'cv1', path, x))
        return self._child(
            desc, 'cv3', path, np.concatenate([m, self._child(desc, 'cv2', path, x)], 1)
        )

    def _c3k2(self, desc: Spec, path: str, x: np.ndarray) -> Any:
        y = list(np.split(self._child(desc, 'cv1', path, x), 2, axis=1))
        blocks = desc['children']['m']['children']
        for name in sorted(blocks, key=int):
            y.append(self._module(blocks[name], f'{path}.m.{name}', y[-1]))
        return self._child(desc, 'cv2', path, np.concatenate(y, axis=1))

    def _sppf(self, desc: Spec, path: str, x: np.ndarray) -> Any:
        a = desc['attrs']
        y = [self._child(desc, 'cv1', path, x)]
        for _ in range(a['n']):
            y.append(max_pool(y[-1], a['k']))
        out = self._child(desc, 'cv2', path, np.concatenate(y, axis=1))
        return out + x if a['add'] else out

    def _c2psa(self, desc: Spec, path: str, x: np.ndarray) -> Any:
        c = desc['attrs']['c']
        ab = self._child(desc, 'cv1', path, x)
        b = self._child(desc, 'm', path, ab[:, c:])
        return self._child(desc, 'cv2', path, np.concatenate([ab[:, :c], b], axis=1))

    def _psa_block(self, desc: Spec, path: str, x: np.ndarray) -> Any:
        attn = self._child(desc, 'attn', path, x)
        x = x + attn if desc['attrs']['add'] else attn
        ffn = self._child(desc, 'ffn', path, x)
        return x + ffn if desc['attrs']['add'] else ffn

    def _upsample(self, desc: Spec, _path: str, x: np.ndarray) -> Any:
        f = int(desc['attrs']['scale_factor'])
        return np.repeat(np.repeat(x, f, axis=2), f, axis=3)

    def _concat(self, desc: Spec, _path: str, x: list[np.ndarray]) -> Any:
        return np.concatenate(x, axis=desc['attrs']['d'])

    def _conv(self, desc: Spec, path: str, x: np.ndarray) -> Any:
        a = desc['attrs']
        base = f'{path}.conv' if desc['type'] != 'Conv2d' else path
        y = conv2d(
            x,
            self.tensors[f'{base}.weight'],
            self.tensors[f'{base}.bias'],
            tuple(a['s']),
            tuple(a['p']),
            a['g'],
        )
        return silu(y) if a.get('act') == 'silu' else y

    def _attention(self, desc: Spec, path: str, x: np.ndarray) -> Any:
        a, kids = desc['attrs'], desc['children']
        b, c, h, w = x.shape
        n = h * w
        heads, kd, hd = a['num_heads'], a['key_dim'], a['head_dim']
        qkv = self._module(kids['qkv'], f'{path}.qkv', x).reshape(b, heads, 2 * kd + hd, n)
        q, k, v = qkv[:, :, :kd], qkv[:, :, kd : 2 * kd], qkv[:, :, 2 * kd :]
        attn = softmax((q * _F32(a['scale'])).transpose(0, 1, 3, 2) @ k, axis=-1)
        mixed = (v @ attn.transpose(0, 1, 3, 2)).reshape(b, c, h, w)
        pe = self._module(kids['pe'], f'{path}.pe', v.reshape(b, c, h, w))
        return self._module(kids['proj'], f'{path}.proj', mixed + pe)

    # -- head

    def _head_raw(self, head: Spec, feats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        a, kids = head['attrs'], head['children']
        prefix = f'model.{head["index"]}'
        box_seq, cls_seq = kids[a['box_branch']], kids[a['cls_branch']]
        boxes, scores = [], []
        for i, f in enumerate(feats):
            b = self._module(box_seq['children'][str(i)], f'{prefix}.{a["box_branch"]}.{i}', f)
            s = self._module(cls_seq['children'][str(i)], f'{prefix}.{a["cls_branch"]}.{i}', f)
            boxes.append(b.reshape(b.shape[0], b.shape[1], -1))
            scores.append(s.reshape(s.shape[0], s.shape[1], -1))
        return np.concatenate(boxes, axis=2), np.concatenate(scores, axis=2)

    def _linear(self, _desc: Spec, path: str, x: np.ndarray) -> Any:
        weight, bias = self.tensors[f'{path}.weight'], self.tensors[f'{path}.bias']
        return (x @ weight.T + bias).astype(_F32)

    def _classify_logits(self, head: Spec, path: str, feats: list[np.ndarray]) -> np.ndarray:
        """``Classify.forward`` without the softmax: ``Conv``, mean over the map, ``Linear``."""
        x = feats[0] if len(feats) == 1 else np.concatenate(feats, axis=1)
        pooled = self._child(head, 'conv', path, x).mean(axis=(2, 3), dtype=_F32)
        return self._child(head, 'linear', path, pooled)  # type: ignore[no-any-return]

    def _angle_raw(self, head: Spec, feats: list[np.ndarray]) -> np.ndarray:
        """``[B, 1, A]`` angles: ``OBB.forward_head`` shifts a sigmoid, ``OBB26.forward_head`` keeps the raw value."""
        a, kids = head['attrs'], head['children']
        prefix = f'model.{head["index"]}'
        seq = kids[a['angle_branch']]
        parts = []
        for i, f in enumerate(feats):
            y = self._module(seq['children'][str(i)], f'{prefix}.{a["angle_branch"]}.{i}', f)
            parts.append(y.reshape(y.shape[0], y.shape[1], -1))
        raw = np.concatenate(parts, axis=2)
        if a['angle'] == 'raw':
            return raw
        if a['angle'] != 'sigmoid_shifted':
            raise ConversionError(f'unknown angle form {a["angle"]!r}')
        return ((sigmoid(raw) - _F32(0.25)) * _F32(np.pi)).astype(_F32)

    def _obb_postprocess(
        self,
        head: Spec,
        feats: list[np.ndarray],
        raw: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> np.ndarray:
        """The served ``[B, max_det, 7]`` rows ``[x, y, w, h, score, class, angle]``, boxes in input pixels."""
        raw_boxes, raw_scores, angle = raw
        dist = self._distances(head, raw_boxes)
        points, strides = self._anchors(head, feats)
        boxes = (dist2rbox(dist, angle, points) * strides).transpose(0, 2, 1)  # (B, A, 4)
        scores = sigmoid(raw_scores).transpose(0, 2, 1)
        post = self.spec['postprocess']
        theta = angle.transpose(0, 2, 1)
        if post['kind'] == 'topk':
            return topk_rows(boxes, scores, post['max_det'], extra=theta)
        if post['kind'] == 'nms':
            return obb_nms_rows(boxes, scores, theta, post)
        raise ConversionError(f'unknown postprocess {post["kind"]!r}')

    def _distances(self, head: Spec, raw_boxes: np.ndarray) -> np.ndarray:
        """``[B, 4, A]`` side distances: the DFL expectation, or the raw values when ``reg_max`` is 1."""
        reg_max = head['attrs']['reg_max']
        b, _, anchors = raw_boxes.shape
        if reg_max == 1:
            return raw_boxes
        bins = softmax(raw_boxes.reshape(b, 4, reg_max, anchors), axis=2)
        return np.tensordot(bins, np.arange(reg_max, dtype=_F32), axes=([2], [0])).astype(_F32)

    def _anchors(self, head: Spec, feats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Cell centres ``[1, 2, A]`` and strides ``[1, 1, A]`` (``make_anchors`` with offset 0.5)."""
        points, strides = [], []
        for f, stride in zip(feats, head['attrs']['strides'], strict=True):
            h, w = f.shape[2:]
            sx, sy = np.meshgrid(np.arange(w, dtype=_F32) + 0.5, np.arange(h, dtype=_F32) + 0.5)
            points.append(np.stack([sx, sy], axis=-1).reshape(-1, 2))
            strides.append(np.full((h * w, 1), stride, dtype=_F32))
        return np.concatenate(points).T[None], np.concatenate(strides).T[None]

    def _decode(self, head: Spec, feats: list[np.ndarray], raw_boxes: np.ndarray) -> np.ndarray:
        """``[B, 4, A]`` xyxy boxes in input pixels (``Detect._get_decode_boxes`` with ``xywh=False``)."""
        dist = self._distances(head, raw_boxes)
        pts, st = self._anchors(head, feats)
        x1y1 = pts - dist[:, :2]
        x2y2 = pts + dist[:, 2:]
        return np.asarray(np.concatenate([x1y1, x2y2], axis=1) * st, dtype=_F32)

    def _postprocess(
        self,
        head: Spec,
        feats: list[np.ndarray],
        raw_boxes: np.ndarray,
        raw_scores: np.ndarray,
        size: tuple[int, ...],
    ) -> np.ndarray:
        boxes = self._decode(head, feats, raw_boxes).transpose(0, 2, 1)  # (B, A, 4)
        scores = sigmoid(raw_scores).transpose(0, 2, 1)  # (B, A, nc)
        post = self.spec['postprocess']
        if post['kind'] == 'topk':
            return topk_rows(boxes, scores, post['max_det'])
        if post['kind'] == 'nms':
            return nms_rows(boxes, scores, post, max(size))
        raise ConversionError(f'unknown postprocess {post["kind"]!r}')


# ------------------------------------------------------------------------------------ post-processing


def _topk_lower_index(values: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top ``k`` of a 1-D array, equal values in index order (ONNX ``TopK``)."""
    order = np.argsort(-values, kind='stable')[:k]
    return values[order], order


def topk_rows(
    boxes: np.ndarray, scores: np.ndarray, max_det: int, extra: np.ndarray | None = None
) -> np.ndarray:
    """``Detect.postprocess`` / ``get_topk_index`` with ``agnostic_nms`` false: the NMS-free head's rows.

    The best ``k`` anchors by their top class, then the best ``k`` (anchor, class) pairs among those anchors'
    class scores; one anchor can contribute several classes. ``extra`` (``[B, A, e]``, the angle of an
    oriented box) is gathered with the box and appended as columns after the class.
    """
    b, anchors, nc = scores.shape
    k = min(max_det, anchors)
    width = 6 + (0 if extra is None else extra.shape[2])
    out = np.zeros((b, k, width), dtype=_F32)
    for i in range(b):
        _, anchor_idx = _topk_lower_index(scores[i].max(axis=1), k)
        flat = scores[i][anchor_idx].reshape(-1)
        top, pos = _topk_lower_index(flat, k)
        rows = anchor_idx[pos // nc]
        out[i, :, :4] = boxes[i][rows]
        out[i, :, 4] = top
        out[i, :, 5] = (pos % nc).astype(_F32)
        if extra is not None:
            out[i, :, 6:] = extra[i][rows]
    return out


def dist2rbox(dist: np.ndarray, angle: np.ndarray, points: np.ndarray) -> np.ndarray:
    """``utils/tal.py`` ``dist2rbox`` along dim 1: ``[B, 4, A]`` distances, ``[B, 1, A]`` angle, ``[1, 2, A]`` points to
    ``[B, 4, A]`` centre x, centre y, width, height."""
    lt, rb = dist[:, :2], dist[:, 2:]
    cos, sin = np.cos(angle).astype(_F32), np.sin(angle).astype(_F32)
    half = (rb - lt) / _F32(2)
    xf, yf = half[:, 0:1], half[:, 1:2]
    x, y = xf * cos - yf * sin, xf * sin + yf * cos
    xy = np.concatenate([x, y], axis=1) + points
    return np.asarray(np.concatenate([xy, lt + rb], axis=1), dtype=_F32)


def _covariance(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``utils/metrics.py`` ``_get_covariance_matrix``: ``(a, b, c)`` of ``[[a, c], [c, b]]``, each ``[N, 1]``."""
    a = boxes[:, 2:3] * boxes[:, 2:3] / _F32(12)
    b = boxes[:, 3:4] * boxes[:, 3:4] / _F32(12)
    theta = boxes[:, 4:5]
    cos, sin = np.cos(theta).astype(_F32), np.sin(theta).astype(_F32)
    cos2, sin2 = cos * cos, sin * sin
    return a * cos2 + b * sin2, a * sin2 + b * cos2, (a - b) * cos * sin


def batch_probiou(obb1: np.ndarray, obb2: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """``utils/metrics.py`` ``batch_probiou``: the probabilistic IoU of ``[N, 5]`` against ``[M, 5]`` xywhr boxes."""
    e = _F32(eps)
    x1, y1 = obb1[:, 0:1], obb1[:, 1:2]
    x2, y2 = obb2[:, 0][None], obb2[:, 1][None]
    a1, b1, c1 = _covariance(obb1)
    a2, b2, c2 = (v[:, 0][None] for v in _covariance(obb2))
    det = (a1 + a2) * (b1 + b2) - (c1 + c2) * (c1 + c2)
    t1 = (
        ((a1 + a2) * ((y1 - y2) * (y1 - y2)) + (b1 + b2) * ((x1 - x2) * (x1 - x2))) / (det + e)
    ) * _F32(0.25)
    t2 = (((c1 + c2) * (x2 - x1) * (y1 - y2)) / (det + e)) * _F32(0.5)
    own = np.clip(a1 * b1 - c1 * c1, 0, None) * np.clip(a2 * b2 - c2 * c2, 0, None)
    t3 = np.log(det / (_F32(4) * np.sqrt(own) + e) + e) * _F32(0.5)
    bd = np.clip(t1 + t2 + t3, e, _F32(100))
    hd = np.sqrt(_F32(1) - np.exp(-bd) + e)
    return np.asarray(_F32(1) - hd, dtype=_F32)


def fast_nms_rotated(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """``TorchNMS.fast_nms`` with ``batch_probiou``: indices kept, best score first.

    A box is kept when no EARLIER box (higher score) overlaps it above ``iou``, whether or not that earlier box was
    kept itself (Fast-NMS of YOLACT, upper-triangular matrix), unlike greedy NMS.
    """
    if boxes.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(
        -scores, kind='stable'
    )  # equal scores: lower index first (torch's argsort is unspecified)
    ious = np.triu(batch_probiou(boxes[order], boxes[order]), 1)
    return order[(ious > _F32(iou)).sum(axis=0) <= 0]


def obb_nms_rows(
    boxes: np.ndarray, scores: np.ndarray, theta: np.ndarray, post: Spec
) -> np.ndarray:
    """``non_max_suppression(rotated=True)`` of ``utils/nms.py`` as ``[B, max_det, 7]`` rows zero padded.

    ``boxes`` ``[B, A, 4]`` xywh, ``scores`` ``[B, A, nc]`` probabilities, ``theta`` ``[B, A, 1]``. Score filter
    ``> conf``; class-aware NMS adds ``class * 7680`` to the centre (``max_wh``) before the IoU, agnostic adds nothing.
    """
    b, _, _ = scores.shape
    max_det = post['max_det']
    out = np.zeros((b, max_det, 7), dtype=_F32)
    offset = _F32(0 if post['agnostic'] else 7680)
    for i in range(b):
        best = scores[i].max(axis=1)
        cls = scores[i].argmax(axis=1)
        sel = np.flatnonzero(best > _F32(post['conf']))
        box, conf, j, ang = boxes[i][sel], best[sel], cls[sel], theta[i][sel]
        shifted = np.concatenate(
            [box[:, :2] + j[:, None].astype(_F32) * offset, box[:, 2:4], ang], axis=1
        )
        keep = fast_nms_rotated(shifted, conf, post['iou'])[:max_det]
        rows = np.concatenate(
            [box[keep], conf[keep, None], j[keep, None].astype(_F32), ang[keep]], axis=1
        )
        out[i, : len(keep)] = rows
    return out


def _iou_vs(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    lt = np.maximum(box[:2], others[:, :2])
    rb = np.minimum(box[2:], others[:, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return np.asarray(inter / (area + areas - inter))


def nms_rows(boxes: np.ndarray, scores: np.ndarray, post: Spec, size: int) -> np.ndarray:
    """Ultralytics ``NMSModel`` as the export recipe sets it (class-agnostic): score filter, boxes scaled by
    ``1 / (max image side * classes)``, greedy IoU suppression, the first ``max_det`` kept, zero padded."""
    b, _, nc = scores.shape
    max_det = post['max_det']
    out = np.zeros((b, max_det, 6), dtype=_F32)
    for i in range(b):
        score = scores[i].max(axis=1)
        cls = scores[i].argmax(axis=1)
        sel = np.flatnonzero(score > _F32(post['conf']))
        box, score, cls = boxes[i][sel], score[sel], cls[sel]
        scaled = box * _F32(1.0 / max(nc, 1)) / _F32(size)
        order = np.argsort(-score, kind='stable')
        keep: list[int] = []
        alive = np.ones(len(order), dtype=bool)
        for pos in range(len(order)):
            if not alive[pos]:
                continue
            cur = order[pos]
            keep.append(int(cur))
            rest = order[pos + 1 :]
            alive[pos + 1 :] &= _iou_vs(scaled[cur], scaled[rest]) <= post['iou']
        keep = keep[:max_det]
        rows = np.concatenate(
            [box[keep], score[keep, None], cls[keep, None].astype(_F32)], axis=1
        ).astype(_F32)
        out[i, : len(keep)] = rows
    return out
