"""NumPy forward of a converted MediaPipe face model, built only from ``model.json`` and ``model.safetensors``.

``weights.face_landmarker`` writes each of the two models of the Face Landmarker bundle (FaceMesh V2 and
Blendshape V2) as a ``spec`` that is the TFLite graph itself: the operators in execution order, each with its
canonical options, its input and output references and its weights by name. This module runs that list in
float64 with the semantics of TFLite's builtin operators, so the converter can hold the written file to the
LiteRT interpreter tensor by tensor; the native engine reads the same list.

Layout is TFLite's: activations NHWC, a ``CONV_2D`` filter ``[out, kh, kw, in]``, a ``DEPTHWISE_CONV_2D`` filter
``[1, kh, kw, in * multiplier]``. A reference ``x<n>`` is an activation (``n`` is the source graph's tensor
index); ``w:<name>`` is a weight of the file. Integer operands (paddings, shapes, axes, permutations, slice
bounds) live in the options, never in the file.

Docs read: TFLite builtin operator semantics (``tensorflow/lite/kernels/conv.cc``, ``depthwise_conv.cc``,
``padding.h`` ``ComputePaddingHeightWidth``, ``strided_slice.cc``, ``reduce.cc``) and the schema
``tensorflow/compiler/mlir/lite/schema/schema.fbs`` (``Padding``, ``ActivationFunctionType``); NumPy 2.5
``lib.stride_tricks.sliding_window_view``, ``tensordot``, ``einsum``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from weights import common


WEIGHT = 'w:'
ACTIVATIONS = ('NONE', 'RELU')
PADDINGS = ('SAME', 'VALID')

_F64 = np.float64
Op = Mapping[str, Any]


def _activate(x: np.ndarray, name: str) -> np.ndarray:
    if name == 'NONE':
        return x
    if name == 'RELU':
        return np.asarray(np.maximum(x, 0.0))
    raise common.ConversionError(f'fused activation {name}: not one of {ACTIVATIONS}')


def _same_or_valid(
    size: int, k: int, stride: int, dilation: int, padding: str
) -> tuple[int, int, int]:
    """``(out, pad before, pad after)`` of one spatial axis, as TFLite's ``ComputePaddingHeightWidth``."""
    eff = (k - 1) * dilation + 1
    if padding == 'SAME':
        out = -(-size // stride)
        total = max((out - 1) * stride + eff - size, 0)
        return out, total // 2, total - total // 2
    if padding == 'VALID':
        return (size - eff) // stride + 1, 0, 0
    raise common.ConversionError(f'padding {padding}: not one of {PADDINGS}')


def _windows(x: np.ndarray, opts: Op, k: tuple[int, int], fill: float) -> np.ndarray:
    """``[n, out_h, out_w, c, kh, kw]`` views of ``x`` (NHWC) for a window of ``k`` with the op's stride,
    dilation and padding; padded cells hold ``fill``."""
    sh, sw = opts['stride']
    dh, dw = opts.get('dilation', (1, 1))
    oh, top, bottom = _same_or_valid(x.shape[1], k[0], sh, dh, opts['padding'])
    ow, left, right = _same_or_valid(x.shape[2], k[1], sw, dw, opts['padding'])
    xp = np.pad(x, ((0, 0), (top, bottom), (left, right), (0, 0)), constant_values=fill)
    eff = ((k[0] - 1) * dh + 1, (k[1] - 1) * dw + 1)
    win = sliding_window_view(xp, eff, axis=(1, 2))
    return win[:, : (oh - 1) * sh + 1 : sh, : (ow - 1) * sw + 1 : sw, :, ::dh, ::dw]


def _conv(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
    x, w, b = args
    win = _windows(x, opts, (w.shape[1], w.shape[2]), 0.0)
    out = np.tensordot(win, w.transpose(3, 1, 2, 0), axes=([3, 4, 5], [0, 1, 2]))
    return _activate(out + b, opts['activation'])


def _depthwise(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
    x, w, b = args
    m = int(opts['depth_multiplier'])
    c = x.shape[3]
    if w.shape[0] != 1 or w.shape[3] != c * m:
        raise common.ConversionError(f'depthwise filter {w.shape} for {c} channels x {m}')
    win = _windows(x, opts, (w.shape[1], w.shape[2]), 0.0)
    kern = w[0].reshape(w.shape[1], w.shape[2], c, m)
    out = np.einsum('nhwcij,ijcm->nhwcm', win, kern)
    return _activate(out.reshape(*out.shape[:3], c * m) + b, opts['activation'])


def _max_pool(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
    (x,) = args
    win = _windows(x, opts, tuple(opts['filter']), -np.inf)
    return _activate(win.max(axis=(4, 5)), opts['activation'])


def _prelu(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
    x, alpha = args
    return np.where(x >= 0.0, x, x * alpha)


def _binary(fn: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> Callable[..., np.ndarray]:
    def run(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
        x, y = args
        return _activate(fn(x, y), opts.get('activation', 'NONE'))

    return run


def _unary(fn: Callable[[np.ndarray], np.ndarray]) -> Callable[..., np.ndarray]:
    def run(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
        (x,) = args
        return fn(x)

    return run


def _reduce(fn: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    def run(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
        (x,) = args
        axes = tuple(sorted({a % x.ndim for a in opts['axes']}))
        return fn(x, axis=axes, keepdims=bool(opts['keep_dims']))

    return run


def _reshape(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
    (x,) = args
    return x.reshape(opts['shape'])


def _transpose(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
    (x,) = args
    return x.transpose(opts['perm'])


def _pad(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
    (x,) = args
    return np.pad(x, [tuple(p) for p in opts['paddings']], constant_values=0.0)


def _concat(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
    return _activate(np.concatenate(args, axis=int(opts['axis'])), opts['activation'])


def _strided_slice(args: Sequence[np.ndarray], opts: Op) -> np.ndarray:
    """TFLite ``STRIDED_SLICE`` with begin, end and shrink-axis masks (no ellipsis, no new axis)."""
    (x,) = args
    index: list[int | slice] = []
    for i, (b, e, s) in enumerate(zip(opts['begin'], opts['end'], opts['strides'], strict=True)):
        if opts['shrink_axis_mask'] >> i & 1:
            index.append(b + x.shape[i] if b < 0 else b)
            continue
        start = None if opts['begin_mask'] >> i & 1 else b
        stop = None if opts['end_mask'] >> i & 1 else e
        index.append(slice(start, stop, s))
    return x[tuple(index)]


def _logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


KERNELS: dict[str, Callable[[Sequence[np.ndarray], Op], np.ndarray]] = {
    'CONV_2D': _conv,
    'DEPTHWISE_CONV_2D': _depthwise,
    'MAX_POOL_2D': _max_pool,
    'PRELU': _prelu,
    'ADD': _binary(np.add),
    'SUB': _binary(np.subtract),
    'MUL': _binary(np.multiply),
    'DIV': _binary(np.divide),
    'SQUARED_DIFFERENCE': _binary(lambda x, y: np.square(x - y)),
    'NEG': _unary(np.negative),
    'SQRT': _unary(np.sqrt),
    'RSQRT': _unary(lambda x: 1.0 / np.sqrt(x)),
    'LOGISTIC': _unary(_logistic),
    'MEAN': _reduce(np.mean),
    'SUM': _reduce(np.sum),
    'RESHAPE': _reshape,
    'TRANSPOSE': _transpose,
    'PAD': _pad,
    'CONCATENATION': _concat,
    'STRIDED_SLICE': _strided_slice,
}


def weight_names(spec: Mapping[str, Any]) -> set[str]:
    """Every weight the graph reads."""
    return {
        ref[len(WEIGHT) :] for op in spec['ops'] for ref in op['inputs'] if ref.startswith(WEIGHT)
    }


class GraphNumpy:
    """The graph of ``spec`` over the weights of one file; refuses an operator it has no kernel for."""

    def __init__(self, spec: Mapping[str, Any], tensors: Mapping[str, np.ndarray]) -> None:
        unknown = sorted({op['op'] for op in spec['ops']} - set(KERNELS))
        if unknown:
            raise common.ConversionError(f'operators with no NumPy kernel: {unknown}')
        need = weight_names(spec)
        missing = sorted(need - set(tensors))
        extra = sorted(set(tensors) - need)
        if missing or extra:
            raise common.ConversionError(f'weights: missing {missing}, not read {extra}')
        self.spec = spec
        self.weights = {n: np.asarray(tensors[n], dtype=_F64) for n in need}

    def run(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Every activation (by reference) for one input, the graph's input included."""
        want = tuple(self.spec['input']['shape'][1:])
        if tuple(x.shape[1:]) != want:
            raise common.ConversionError(f'input {x.shape}, expected [n, {want}]')
        env: dict[str, np.ndarray] = {self.spec['input']['ref']: np.asarray(x, dtype=_F64)}
        for op in self.spec['ops']:
            args = [
                self.weights[r[len(WEIGHT) :]] if r.startswith(WEIGHT) else env[r]
                for r in op['inputs']
            ]
            (out,) = op['outputs']
            env[out] = KERNELS[op['op']](args, op['options'])
        return env

    def outputs(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """The graph's outputs by their names (``face_landmarks``, ``presence``, ...)."""
        env = self.run(x)
        return {o['name']: env[o['ref']] for o in self.spec['outputs']}
