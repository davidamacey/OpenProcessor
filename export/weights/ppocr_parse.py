"""PP-OCRv6 medium detector and recogniser, read from their ONNX graphs into canonical tensors.

``parse_det`` and ``parse_rec`` walk the graph (``ppocr_graph.Graph``) in the architecture's order and return
the converted tensors in PyTorch layouts, the family's ``spec`` and the ONNX tensors at the stages the
numeric check compares. Exact re-layouts made here: a convolution's bias ``Add`` and a batch norm are folded
into the convolution; the three parallel branches of the detector's neck (``k x k`` + ``k x 1`` + ``1 x k``
on one input, summed) are one ``k x k`` convolution; a dense layer's ``[in, out]`` matrix is written
``[out, in]``. The two 2 x 2 ``SAME_UPPER`` convolutions of the stem, the ``ConvTranspose`` weights and the
``(2, 1)`` stride are kept as they are: the engine's lowering handles them.

Tensor names (all FP32): ``stem.conv{0..3}``, ``pre``, ``blocks.{i}.{dw,se1,se2,pw1,pw2}`` for both models;
the detector's ``neck.in{t}`` (no bias), ``neck.lk{t}.{dw,pw}``, ``neck.down{t}`` (no bias),
``neck.refine{t}.{dw,pw}``, ``neck.asf{t}.{reduce,k7,k5,k3,expand}``, ``head.conv``, ``head.up1``,
``head.up2``; the recogniser's ``tail.{a,b,dw}``, ``layers.{l}.{ln1,qkv,proj,ln2,fc1,fc2}``, ``norm`` and
``head``. A name ends in ``.weight`` and ``.bias``; a layer norm's are ``.weight`` and ``.bias`` too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from weights import common
from weights.ppocr_graph import Conv, Graph, _fail, attrs


@dataclass
class Parsed:
    """What a graph reads as."""

    spec: dict[str, Any]
    tensors: dict[str, np.ndarray] = field(default_factory=dict)
    cuts: dict[str, str] = field(default_factory=dict)
    class_names: list[str] = field(default_factory=list)


def _put(out: Parsed, name: str, conv: Conv, *, bias: bool = True) -> None:
    out.tensors[f'{name}.weight'] = np.ascontiguousarray(conv.weight, dtype=np.float32)
    if bias:
        if conv.bias is None:
            raise _fail(f'{name}: the source convolution has no bias')
        out.tensors[f'{name}.bias'] = np.ascontiguousarray(conv.bias, dtype=np.float32)
    elif conv.bias is not None:
        raise _fail(f'{name}: the source convolution has a bias the model file would drop')


def _pads(conv: Conv, want: tuple[int, int, int, int], what: str) -> None:
    if conv.pads != want:
        raise _fail(f'{what}: pads {conv.pads}, expected {want}')


def _dense_1x1(g: Graph, t: str) -> Conv:
    c = g.conv(t, (1, 1))
    _pads(c, (0, 0, 0, 0), 'a 1 x 1 convolution')
    return c


# ---------------------------------------------------------------------------------------- shared body


def parse_stem_and_blocks(g: Graph, out: Parsed) -> tuple[str, list[str]]:
    """The stem, the first 1 x 1 convolution and the stack of depthwise blocks.

    Returns the last tensor and each block's output. Fills ``spec['stem']``, ``spec['pre']`` and
    ``spec['blocks']``.
    """
    c0 = g.conv(g.input, (3, 3), stride=(2, 2))
    _pads(c0, (1, 1, 1, 1), 'stem.conv0')
    a = g.relu(c0.out)
    c1 = g.conv(a, (2, 2), same_upper=True)
    r1 = g.relu(c1.out)
    c2 = g.conv(r1, (2, 2), same_upper=True)
    b = g.relu(c2.out)
    pooled = g.maxpool2_same_upper(a)
    joined = g.concat_of([pooled, b])
    c3 = g.conv(joined, (3, 3), stride=(2, 2))
    _pads(c3, (1, 1, 1, 1), 'stem.conv3')
    t = g.relu(c3.out)
    for i, c in enumerate((c0, c1, c2, c3)):
        _put(out, f'stem.conv{i}', c)
    out.spec['stem'] = [c.weight.shape[0] for c in (c0, c1, c2, c3)]
    out.cuts['stem'] = t
    pre = _dense_1x1(g, t)
    _put(out, 'pre', pre)
    t = g.relu(pre.out)
    out.spec['pre'] = pre.weight.shape[0]
    out.cuts['pre'] = t
    blocks: list[dict[str, Any]] = []
    outs: list[str] = []
    while g.has(t, 'Conv') and _has_depthwise(g, t):
        t, entry = _block(g, t, len(blocks), out)
        blocks.append(entry)
        outs.append(t)
        out.cuts[f'block{len(blocks) - 1}'] = t
    if not blocks:
        raise _fail('no depthwise block after the stem')
    out.spec['blocks'] = blocks
    return t, outs


def _has_depthwise(g: Graph, t: str) -> bool:
    for i in g.data_consumers(t, 'Conv'):
        a = attrs(g.nodes[i])
        if a.get('group', 1) > 1 and not g.used[i]:
            return True
    return False


def _block(g: Graph, t: str, index: int, out: Parsed) -> tuple[str, dict[str, Any]]:
    """``dw 3 x 3 -> [squeeze-excite] -> pw1 -> GELU -> pw2 [+ the stream]``."""
    name = f'blocks.{index}'
    dw = g.conv(t, (3, 3), stride=None, depthwise=True)
    _pads(dw, (1, 1, 1, 1), f'{name}.dw')
    _put(out, f'{name}.dw', dw)
    x = dw.out
    se_mid = 0
    if g.has(x, 'ReduceMean'):
        gap = g.global_mean(x)
        s1 = _dense_1x1(g, gap)
        mid = g.relu(s1.out)
        s2 = _dense_1x1(g, mid)
        gate = g.hard_sigmoid(s2.out)
        x = g.mul_of(x, gate)
        _put(out, f'{name}.se1', s1)
        _put(out, f'{name}.se2', s2)
        se_mid = s1.weight.shape[0]
    pw1 = _dense_1x1(g, x)
    h = g.gelu(pw1.out)
    pw2 = _dense_1x1(g, h)
    _put(out, f'{name}.pw1', pw1)
    _put(out, f'{name}.pw2', pw2)
    summed = g.try_binary('Add', x, pw2.out)
    entry = {
        'c_in': int(dw.weight.shape[0]),
        'hidden': int(pw1.weight.shape[0]),
        'c_out': int(pw2.weight.shape[0]),
        'stride': list(dw.stride),
        'se': int(se_mid),
        'residual': summed is not None,
    }
    return (summed if summed is not None else pw2.out), entry


# ------------------------------------------------------------------------------------------ detector


def _branch_sum(g: Graph, t: str, k: int, name: str, out: Parsed) -> str:
    """``k x k + k x 1 + 1 x k`` on ``t`` as one ``k x k`` convolution; returns the sum's tensor."""
    half = k // 2
    main = g.conv(t, (k, k))
    tall = g.conv(t, (k, 1))
    wide = g.conv(t, (1, k))
    _pads(main, (half,) * 4, f'{name} {k}x{k}')
    _pads(tall, (half, 0, half, 0), f'{name} {k}x1')
    _pads(wide, (0, half, 0, half), f'{name} 1x{k}')
    if main.bias is None or tall.bias is None or wide.bias is None:
        raise _fail(f'{name}: a branch without bias')
    parts = {main.out, tall.out, wide.out}
    first = None
    for a_t in parts:
        for b_t in parts - {a_t}:
            first = g.try_binary('Add', a_t, b_t)
            if first is not None:
                rest = (parts - {a_t, b_t}).pop()
                done = g.add_of(first, rest)
                weight = main.weight.copy()
                weight[:, :, :, half] += tall.weight[:, :, :, 0]
                weight[:, :, half, :] += wide.weight[:, :, 0, :]
                folded = Conv(
                    weight, main.bias + tall.bias + wide.bias, done, (k, k), (1, 1), main.pads, 1
                )
                _put(out, name, folded)
                return done
    raise _fail(f'{name}: the three branches are not summed')


def parse_det(g: Graph) -> Parsed:
    out = Parsed({'kind': 'det'})
    _, outs = parse_stem_and_blocks(g, out)
    blocks = out.spec['blocks']
    taps = [
        i
        for i, b in enumerate(blocks)
        if i + 1 == len(blocks) or tuple(blocks[i + 1]['stride']) != (1, 1)
    ]
    if len(taps) != 4:
        raise _fail(f'the detector has {len(taps)} feature levels, not 4')
    out.spec['taps'] = taps
    # Top-down: in-convolutions and the nearest-neighbour sum.
    ins = [_dense_1x1(g, outs[i]) for i in taps]
    for t, c in enumerate(ins):
        _put(out, f'neck.in{t}', c, bias=False)
    p = [ins[3].out]
    for t in (2, 1, 0):
        p.insert(0, g.add_of(ins[t].out, g.nearest_up(p[0], 2)))
        out.cuts[f'fpn{t}'] = p[0]
    inner = ins[0].weight.shape[0]
    # Large depthwise kernels to the output width.
    q = []
    for t in (0, 1, 2, 3):
        dw = g.conv(p[t], (9, 9), depthwise=True)
        _pads(dw, (4, 4, 4, 4), f'neck.lk{t}.dw')
        pw = _dense_1x1(g, dw.out)
        _put(out, f'neck.lk{t}.dw', dw)
        _put(out, f'neck.lk{t}.pw', pw)
        q.append(pw.out)
        out.cuts[f'lk{t}'] = pw.out
    width = int(out.tensors['neck.lk0.pw.weight'].shape[0])
    # Bottom-up with stride-2 convolutions.
    r = [q[0]]
    for t in (0, 1, 2):
        down = g.conv(r[t], (3, 3), stride=(2, 2))
        _pads(down, (1, 1, 1, 1), f'neck.down{t}')
        _put(out, f'neck.down{t}', down, bias=False)
        r.append(g.add_of(q[t + 1], down.out))
        out.cuts[f'bottom{t + 1}'] = r[-1]
    s = []
    for t in range(4):
        dw = g.conv(r[t], (9, 9), depthwise=True)
        _pads(dw, (4, 4, 4, 4), f'neck.refine{t}.dw')
        pw = _dense_1x1(g, dw.out)
        _put(out, f'neck.refine{t}.dw', dw)
        _put(out, f'neck.refine{t}.pw', pw)
        s.append(pw.out)
        out.cuts[f'refine{t}'] = pw.out
    # The branch stacks, each added back to its level.
    mid = 0
    a = []
    for t in range(4):
        reduce = _dense_1x1(g, s[t])
        _put(out, f'neck.asf{t}.reduce', reduce)
        mid = int(reduce.weight.shape[0])
        x = reduce.out
        for k in (7, 5, 3):
            x = _branch_sum(g, x, k, f'neck.asf{t}.k{k}', out)
        expand = _dense_1x1(g, x)
        _put(out, f'neck.asf{t}.expand', expand)
        a.append(g.add_of(s[t], g.relu(expand.out)))
        out.cuts[f'asf{t}'] = a[-1]
    out.spec['neck'] = {'inner': int(inner), 'width': width, 'mid': mid, 'lk': 9, 'ks': [7, 5, 3]}
    # The head: levels joined at the finest, then two transposed convolutions.
    joined = g.concat_of(
        [g.nearest_up(a[3], 8), g.nearest_up(a[2], 4), g.nearest_up(a[1], 2), a[0]]
    )
    out.cuts['joined'] = joined
    conv = g.conv(joined, (3, 3))
    _pads(conv, (1, 1, 1, 1), 'head.conv')
    _put(out, 'head.conv', conv)
    h = g.relu(conv.out)
    up1 = g.conv_transpose(h)
    _put(out, 'head.up1', up1)
    h = g.relu(up1.out)
    up2 = g.conv_transpose(h)
    _put(out, 'head.up2', up2)
    final = g.take(up2.out, 'Sigmoid')
    if g.out(final) != g.output:
        raise _fail('the detector does not end at its sigmoid')
    out.cuts['map'] = g.output
    if up2.weight.shape[1] != 1:
        raise _fail('the detector does not end at one channel')
    return out


# ---------------------------------------------------------------------------------------- recogniser


def _bn_conv(g: Graph, conv: Conv) -> Conv:
    """The batch norm after ``conv`` folded into it."""
    i = g.take(conv.out, 'BatchNormalization')
    gamma, beta, mean, var = (g.need(n) for n in g.inputs_of(i)[1:5])
    eps = float(attrs(g.nodes[i])['epsilon'])
    weight, bias = common.fold_batch_norm(conv.weight, conv.bias, gamma, beta, mean, var, eps)
    return Conv(weight, bias, g.out(i), conv.kernel, conv.stride, conv.pads, conv.group)


def _matmul(g: Graph, t: str, name: str, out: Parsed) -> str:
    """``x @ W + b`` with ``W`` stored ``[out, in]``."""
    mm = g.take(t, 'MatMul')
    a, b = g.inputs_of(mm)
    weight = g.const(b)
    if a != t or weight is None or weight.ndim != 2:
        raise _fail(f'{name}: not a product with a constant matrix')
    add = g.take(g.out(mm), 'Add')
    bias_name = next(n for n in g.inputs_of(add) if n != g.out(mm))
    bias = g.const(bias_name)
    if bias is None or bias.shape != (weight.shape[1],):
        raise _fail(f'{name}: the bias is not a constant vector')
    out.tensors[f'{name}.weight'] = np.ascontiguousarray(weight.T, dtype=np.float32)
    out.tensors[f'{name}.bias'] = np.ascontiguousarray(bias, dtype=np.float32)
    return g.out(add)


def _layer_norm(g: Graph, t: str, name: str, out: Parsed) -> tuple[str, float]:
    mean = g.take(t, 'ReduceMean')
    if list(attrs(g.nodes[mean]).get('axes', [])) != [-1]:
        raise _fail(f'{name}: a layer norm over other axes than the last')
    sub = g.take(t, 'Sub')
    if g.inputs_of(sub) != [t, g.out(mean)]:
        raise _fail(f'{name}: the centring does not subtract the mean')
    power = g.take(g.out(sub), 'Pow')
    g.const_input(power, 1, 2.0)
    var = g.take(g.out(power), 'ReduceMean')
    add = g.take(g.out(var), 'Add')
    eps = float(g.need(g.inputs_of(add)[1]).reshape(()))
    root = g.take(g.out(add), 'Sqrt')
    div = g.take(g.out(sub), 'Div')
    if g.inputs_of(div) != [g.out(sub), g.out(root)]:
        raise _fail(f'{name}: the division is not by the standard deviation')
    mul = g.take(g.out(div), 'Mul')
    shift = g.take(g.out(mul), 'Add')
    gain = g.const(g.inputs_of(mul)[1])
    base = g.const(g.inputs_of(shift)[1])
    if gain is None or base is None or gain.ndim != 1 or base.shape != gain.shape:
        raise _fail(f'{name}: the gain and bias are not constant vectors')
    out.tensors[f'{name}.weight'] = np.ascontiguousarray(gain, dtype=np.float32)
    out.tensors[f'{name}.bias'] = np.ascontiguousarray(base, dtype=np.float32)
    return g.out(shift), eps


def _slice(g: Graph, t: str, which: int) -> str:
    """The ``which``-th of three one-wide slices of axis 0, squeezed."""
    found = []
    for i in g.data_consumers(t, 'Slice'):
        if g.used[i]:
            continue
        starts, ends, axes = (g.need(n) for n in g.inputs_of(i)[1:4])
        if starts.tolist() == [which] and ends.tolist() == [which + 1]:
            if axes.tolist() != [0]:
                raise _fail('a slice of another axis than the stack of q, k and v')
            found.append(i)
    if len(found) != 1:
        raise _fail(f'expected one slice {which}, found {len(found)}')
    g.mark(found[0])
    sq = g.take(g.out(found[0]), 'Squeeze', axes=[0])
    return g.out(sq)


def _reshape_to(g: Graph, t: str, shape: list[int], name: str) -> str:
    i = g.take(t, 'Reshape')
    got = g.const(g.inputs_of(i)[1])
    if got is None or got.tolist() != shape:
        raise _fail(f'{name}: reshape to {got} not {shape}')
    return g.out(i)


def _attention(g: Graph, x: str, name: str, out: Parsed) -> str:
    ln, eps1 = _layer_norm(g, x, f'{name}.ln1', out)
    qkv = _matmul(g, ln, f'{name}.qkv', out)
    width = out.tensors[f'{name}.qkv.weight'].shape[0] // 3
    split = g.const(g.inputs_of(g.take_peek(qkv, 'Reshape'))[1])
    if split is None or split.shape != (5,) or split[:3].tolist() != [0, -1, 3]:
        raise _fail(f'{name}: the qkv reshape is {split}, not [0, -1, 3, heads, head width]')
    heads, dh = int(split[3]), int(split[4])
    if heads * dh != width:
        raise _fail(f'{name}: {heads} heads of {dh} are not {width} channels')
    if out.spec.setdefault('heads', heads) != heads:
        raise _fail(f'{name}: {heads} heads, the first layer has {out.spec["heads"]}')
    stacked_op = g.take(
        _reshape_to(g, qkv, [0, -1, 3, heads, dh], name), 'Transpose', perm=[2, 0, 3, 1, 4]
    )
    stacked = g.out(stacked_op)
    q, k, v = (_slice(g, stacked, n) for n in range(3))
    scaled = g.take(q, 'Mul')
    scale = float(g.need(g.inputs_of(scaled)[1]).reshape(()))
    if abs(scale - dh**-0.5) > 1e-6:
        raise _fail(f'{name}: the query scale {scale} is not 1/sqrt({dh})')
    q = g.out(g.take(g.out(scaled), 'Reshape'))
    kt = g.out(g.take(k, 'Transpose', perm=[0, 1, 3, 2]))
    scores = g.take(q, 'MatMul')
    if g.inputs_of(scores) != [q, kt]:
        raise _fail(f'{name}: the scores are not q times k transposed')
    soft = g.take(g.out(scores), 'Softmax', axis=3)
    ctx = g.take(g.out(soft), 'MatMul')
    if g.inputs_of(ctx) != [g.out(soft), v]:
        raise _fail(f'{name}: the context is not the attention times v')
    merged = g.out(g.take(g.out(ctx), 'Transpose', perm=[0, 2, 1, 3]))
    flat = _reshape_to(g, merged, [0, -1, heads * dh], name)
    proj = _matmul(g, flat, f'{name}.proj', out)
    out.spec.setdefault('layers', []).append({'eps': [eps1]})
    return g.add_of(x, proj)


def _mlp(g: Graph, x: str, name: str, out: Parsed) -> str:
    ln, eps2 = _layer_norm(g, x, f'{name}.ln2', out)
    h = g.swish(_matmul(g, ln, f'{name}.fc1', out))
    y = _matmul(g, h, f'{name}.fc2', out)
    out.spec['layers'][-1]['eps'].append(eps2)
    out.spec['layers'][-1]['hidden'] = int(out.tensors[f'{name}.fc1.weight'].shape[0])
    return g.add_of(x, y)


def parse_rec(g: Graph) -> Parsed:
    out = Parsed({'kind': 'rec'})
    t, _ = parse_stem_and_blocks(g, out)
    i = g.take(t, 'AveragePool', kernel_shape=[3, 2], strides=[3, 2], ceil_mode=0)
    a = g.nodes[i]
    if (
        list(attrs(a).get('pads', [0] * 4)) != [0, 0, 0, 0]
        or attrs(a).get('count_include_pad', 0) != 0
    ):
        raise _fail('the average pool of the recogniser is padded')
    pooled = g.out(i)
    conv_a = _bn_conv(g, g.conv(pooled, (1, 1), pick=0))
    conv_b = _bn_conv(g, g.conv(pooled, (1, 1), pick=1))
    s0 = g.swish(conv_a.out)
    s1 = g.swish(conv_b.out)
    dw = _bn_conv(g, g.conv(s1, (1, 7), depthwise=True))
    _pads(dw, (0, 3, 0, 3), 'tail.dw')
    s2 = g.swish(dw.out)
    _put(out, 'tail.a', conv_a)
    _put(out, 'tail.b', conv_b)
    _put(out, 'tail.dw', dw)
    out.cuts.update(tail_a=s0, tail_b=s1, tail_dw=s2)
    x = g.add_of(s1, s2)
    out.cuts['tail'] = x
    rs = g.take(x, 'Reshape')
    x = g.out(g.take(g.out(rs), 'Transpose', perm=[0, 2, 1]))
    out.cuts['tokens'] = x
    layers = 0
    while g.has(x, 'ReduceMean') and g.has(x, 'Sub'):
        # A layer norm starts a block; the last one is the output norm, which no MatMul follows.
        probe_ln = _peek_is_block(g, x)
        if not probe_ln:
            break
        x = _attention(g, x, f'layers.{layers}', out)
        x = _mlp(g, x, f'layers.{layers}', out)
        out.cuts[f'layer{layers}'] = x
        layers += 1
    norm, eps_out = _layer_norm(g, x, 'norm', out)
    out.spec['norm_eps'] = eps_out
    back = g.take(g.out(g.take(norm, 'Reshape')), 'Transpose', perm=[0, 3, 1, 2])
    y = g.add_of(g.out(back), s0)
    out.cuts['features'] = y
    sq = g.take(y, 'Squeeze', axes=[2])
    seq = g.out(g.take(g.out(sq), 'Transpose', perm=[0, 2, 1]))
    logits = _matmul(g, seq, 'head', out)
    out.cuts['logits'] = logits
    soft = g.take(logits, 'Softmax', axis=2)
    if g.out(soft) != g.output:
        raise _fail('the recogniser does not end at its softmax')
    out.cuts['probabilities'] = g.output
    out.spec['classes'] = int(out.tensors['head.weight'].shape[0])
    out.spec['width'] = int(out.tensors['head.weight'].shape[1])
    return out


def _peek_is_block(g: Graph, x: str) -> bool:
    """Whether the layer norm at ``x`` is followed by the fused ``qkv`` product (a block's, not the output's)."""
    for i in g.data_consumers(x, 'Sub'):
        for j in g.data_consumers(g.out(i), 'Div'):
            for k in g.data_consumers(g.out(j), 'Mul'):
                for m in g.data_consumers(g.out(k), 'Add'):
                    if g.data_consumers(g.out(m), 'MatMul'):
                        return True
    return False
