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


# ------------------------------------------------------------------------------------------- the graph


class YoloNumpy:
    """The interpreter: ``run(image)`` returns every layer output, the raw head and the final rows."""

    def __init__(self, spec: Spec, tensors: Tensors) -> None:
        self.spec = spec
        self.tensors = tensors
        self.layers = list(spec['layers'])
        head = self.layers[-1]
        if head['type'] != 'Detect' or head['index'] != len(self.layers) - 1:
            raise ConversionError('the last layer must be the Detect head')
        self._dispatch: dict[str, Callable[[Spec, str, Any], Any]] = {
            'Conv': self._conv,
            'DWConv': self._conv,
            'Conv2d': self._conv,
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
        feats = [outs[f] if f != -1 else x for f in head['from']]
        boxes, scores = self._head_raw(head, feats)
        record['head.boxes'], record['head.scores'] = boxes, scores
        record['output'] = self._postprocess(head, feats, boxes, scores, image.shape[2:])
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

    def _decode(self, head: Spec, feats: list[np.ndarray], raw_boxes: np.ndarray) -> np.ndarray:
        """``[B, 4, A]`` xyxy boxes in input pixels (``Detect._get_decode_boxes`` with ``xywh=False``)."""
        reg_max = head['attrs']['reg_max']
        b, _, anchors = raw_boxes.shape
        if reg_max > 1:
            bins = softmax(raw_boxes.reshape(b, 4, reg_max, anchors), axis=2)
            dist = np.tensordot(bins, np.arange(reg_max, dtype=_F32), axes=([2], [0])).astype(_F32)
        else:
            dist = raw_boxes
        points, strides = [], []
        for f, stride in zip(feats, head['attrs']['strides'], strict=True):
            h, w = f.shape[2:]
            sx, sy = np.meshgrid(np.arange(w, dtype=_F32) + 0.5, np.arange(h, dtype=_F32) + 0.5)
            points.append(np.stack([sx, sy], axis=-1).reshape(-1, 2))
            strides.append(np.full((h * w, 1), stride, dtype=_F32))
        pts = np.concatenate(points).T[None]  # (1, 2, A)
        st = np.concatenate(strides).T[None]  # (1, 1, A)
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


def topk_rows(boxes: np.ndarray, scores: np.ndarray, max_det: int) -> np.ndarray:
    """``Detect.postprocess`` / ``get_topk_index`` with ``agnostic_nms`` false: the NMS-free head's rows.

    The best ``k`` anchors by their top class, then the best ``k`` (anchor, class) pairs among those anchors'
    class scores; one anchor can contribute several classes.
    """
    b, anchors, nc = scores.shape
    k = min(max_det, anchors)
    out = np.zeros((b, k, 6), dtype=_F32)
    for i in range(b):
        _, anchor_idx = _topk_lower_index(scores[i].max(axis=1), k)
        flat = scores[i][anchor_idx].reshape(-1)
        top, pos = _topk_lower_index(flat, k)
        rows = anchor_idx[pos // nc]
        out[i, :, :4] = boxes[i][rows]
        out[i, :, 4] = top
        out[i, :, 5] = (pos % nc).astype(_F32)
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
