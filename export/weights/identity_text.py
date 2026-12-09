"""Convert the identity text line reader to verified FP32 safetensors plus ``model.json``.

    cd export && python -m weights.identity_text convert cct_s_v2_global.onnx \\
        --config cct_s_v2_global_plate_config.yaml --out models/identity_text_reader/1 \\
        --name identity_text_reader [--source-url URL]
    cd export && python -m weights.identity_text verify models/identity_text_reader/1 cct_s_v2_global.onnx \\
        --config cct_s_v2_global_plate_config.yaml

Run from ``export/`` with the repository root on ``PYTHONPATH`` (the export image sets it to ``/app``).

The reader is ``cct-s-v2-global-model`` of ``fast-plate-ocr`` 1.1.0, published as an ONNX graph
(``export_identity_text_reader.py`` pins and downloads it). Its weights are the graph's initialisers, read by
the names of the nodes that use them. The file keeps the layers' own values with three exact re-layouts: the
dense layers' ``[in, out]`` matrices are written ``[out, in]`` (``F.linear``'s layout, as ``pe`` does), the
query, key and value projections of a block are one fused ``qkv`` (rows concatenated), and the source's
constant one-hot unfolding of 2 x 2 patches followed by a dense layer is one 2 x 2 stride-2 convolution (the
one-hot is checked, then folded: a permutation of the dense weights). The ``region`` head, which the
shipped engine graph prunes (``export_identity_text_reader.wrap_graph``), is not converted. The ``spec`` of
the manifest records the architecture; the class names are the alphabet, a character each, so a class is
its character and never its index.

The written folder is verified: structure against the architecture the source defines, then a NumPy forward
built only from the safetensors (``identity_text_numpy``) against ONNX Runtime on the source graph at every
stage (stem, embedding, each block, the token reducer, each post-reduce block, the per-slot probabilities)
on synthetic plate crops, at 1e-4 relative, and the decoded text of every crop must be identical. Anything off
leaves ``verification.passed`` false and exits non-zero. Plan: ``docs/design/v080_rust/00_plan.md`` section 6.6.

Docs read: ONNX IR (initialisers, node names, ``Conv`` and ``MaxPool`` attributes), onnx 1.21 Python API;
ONNX Runtime 1.30 ``InferenceSession`` (extra graph outputs); safetensors 0.8.0; ``fast-plate-ocr`` 1.1.0 hub
and config; Pillow ``ImageDraw`` (the synthetic crops).
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import export_identity_text_reader as shipped
import numpy as np
import onnx
from onnx import numpy_helper
from safetensors import safe_open

from weights import common, identity_text_numpy, reference


_TOOLS = ('onnx', 'onnxruntime', 'numpy', 'safetensors', 'pillow')
_STEM_PREFIX = 'conv_stem_1/'
_ONE_HOT_PATCH = 'patch_extractor_1/convolution'
_SCALE_TOLERANCE = 1e-6
_ARCHITECTURE = 'cct'


@dataclass(frozen=True)
class Loaded:
    """One source, read: what to write and what to hold the written file to."""

    spec: dict[str, Any]
    tensors: dict[str, np.ndarray]
    source: common.SourceEntry
    onnx_path: Path
    alphabet: str
    cuts: dict[str, str]  # stage name -> the source graph's tensor that holds it


def tool_versions() -> dict[str, str]:
    out = {}
    for name in _TOOLS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


# ------------------------------------------------------------------------------------------ the graph


class _Graph:
    """The source graph by node name (the Keras export's own, ``CCT_OCR_1/`` stripped)."""

    def __init__(self, model: onnx.ModelProto) -> None:
        self.nodes = [(n.name.removeprefix('CCT_OCR_1/'), n) for n in model.graph.node]
        self.init = {
            t.name.removeprefix('CCT_OCR_1/'): numpy_helper.to_array(t)
            for t in model.graph.initializer
        }
        self.by_name = dict(self.nodes)
        self.used: set[str] = set()
        dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
        if len(dims) != 4 or dims[3] != 3 or min(dims[1:]) <= 0:
            raise common.ConversionError(f'the source input is not [N, H, W, 3]: {dims}')
        self.input_hw = (dims[1], dims[2])

    def tensor(self, name: str) -> np.ndarray:
        """The initialiser ``name`` (the node input's name, prefix stripped), marked as used."""
        key = name.removeprefix('CCT_OCR_1/')
        if key not in self.init:
            raise common.ConversionError(f'the source graph has no initialiser {name!r}')
        self.used.add(key)
        array = self.init[key]
        if array.dtype != np.float32:
            raise common.ConversionError(f'{name}: {array.dtype}, the converter reads FP32')
        return array

    def input_of(self, node_name: str, index: int) -> np.ndarray:
        """The initialiser that is input ``index`` of the node ``node_name``."""
        node = self.by_name.get(node_name)
        if node is None:
            raise common.ConversionError(f'the source graph has no node {node_name!r}')
        return self.tensor(node.input[index])

    def named(self, prefix: str, pattern: str) -> list[tuple[str, onnx.NodeProto]]:
        """The nodes whose name starts with ``prefix`` and matches ``pattern``, in graph order."""
        rx = re.compile(pattern)
        return [(n, node) for n, node in self.nodes if n.startswith(prefix) and rx.search(n)]

    def output_of(self, node_name: str) -> str:
        return self.by_name[node_name].output[0]


def _attrs(node: onnx.NodeProto) -> dict[str, Any]:
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def _expect(node: onnx.NodeProto, **want: Any) -> None:
    """Refuse a layer whose attributes are not the ones this converter builds."""
    got = _attrs(node)
    for key, value in want.items():
        have = got.get(key)
        if have is not None and not isinstance(have, int | float | str | bytes):
            have = list(have)
        if have != value and not (key == 'group' and have is None and value == 1):
            raise common.ConversionError(f'{node.name}: {key} is {have!r}, expected {value!r}')


def _linear(g: _Graph, matmul: str, bias: str) -> tuple[np.ndarray, np.ndarray]:
    """``(weight [out, in], bias [out])`` of the dense layer whose nodes are ``matmul`` and ``bias``."""
    w = g.input_of(matmul, 1)
    b = g.input_of(bias, 1).reshape(-1)
    if w.ndim != 2 or w.shape[1] != b.size:
        raise common.ConversionError(f'{matmul}: weight {w.shape} against bias {b.shape}')
    return np.ascontiguousarray(w.T), np.ascontiguousarray(b)


def _dyt(g: _Graph, prefix: str, out: dict[str, np.ndarray], name: str, nth: int) -> str:
    """The ``nth`` dynamic-tanh layer under ``prefix`` into ``out[name.*]``; returns its output tensor."""
    muls = g.named(prefix, r'/dy_t_[^/]+/Mul$')
    if len(muls) <= nth:
        raise common.ConversionError(f'{prefix}: no dynamic tanh number {nth}')
    base = muls[nth][0].removesuffix('Mul')
    out[f'{name}.alpha'] = g.input_of(muls[nth][0], 0).reshape(1)
    out[f'{name}.weight'] = g.input_of(f'{base}mul_1', 1)
    out[f'{name}.bias'] = g.input_of(f'{base}add', 1)
    return g.output_of(f'{base}add')


def _attention(
    g: _Graph, prefix: str, out: dict[str, np.ndarray], name: str, *, fuse_q: bool
) -> int:
    """The attention under ``prefix`` as ``name.qkv`` (or ``name.q`` and ``name.kv``) and ``name.out``;
    returns its head count. The head scale is checked to be ``head_dim ** -0.5``."""
    parts = {}
    heads = set()
    for which in ('query', 'key', 'value'):
        w, b = _linear(
            g, f'{prefix}{_one(g, prefix, which)}/MatMul', f'{prefix}{_one(g, prefix, which)}/Add'
        )
        parts[which] = (w, b)
        heads.add(g.input_of(f'{prefix}{_one(g, prefix, which)}/Add', 1).shape[0])
    if len(heads) != 1:
        raise common.ConversionError(f'{prefix}: heads differ between query, key and value')
    n_heads = heads.pop()
    width = parts['query'][0].shape[0]
    scale = g.input_of(_scale_node(g, prefix), 1)
    if abs(float(scale) - (width // n_heads) ** -0.5) > _SCALE_TOLERANCE:
        raise common.ConversionError(
            f'{prefix}: attention scale {float(scale)} is not head_dim ** -0.5'
        )

    def stack(keys: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.concatenate([parts[k][0] for k in keys]),
            np.concatenate([parts[k][1] for k in keys]),
        )

    if fuse_q:
        out[f'{name}.qkv.weight'], out[f'{name}.qkv.bias'] = stack(('query', 'key', 'value'))
    else:
        out[f'{name}.q.weight'], out[f'{name}.q.bias'] = parts['query']
        out[f'{name}.kv.weight'], out[f'{name}.kv.bias'] = stack(('key', 'value'))
    w, b = _linear(
        g,
        _one(g, prefix, 'attention_output', whole=True) + '/MatMul',
        _one(g, prefix, 'attention_output', whole=True) + '/BiasAdd',
    )
    out[f'{name}.out.weight'], out[f'{name}.out.bias'] = w, b
    return int(n_heads)


def _one(g: _Graph, prefix: str, which: str, *, whole: bool = False) -> str:
    """The attention sub-layer ``which`` under ``prefix``: its node name without the last component
    (``.../multi_head_attention_N_1/<which>_1`` for a projection, ``.../attention_output_1`` for the output)."""
    suffix = f'/{which}_1/MatMul'
    hits = [n for n, _ in g.named(prefix, re.escape(suffix) + '$')]
    if len(hits) != 1:
        raise common.ConversionError(f'{prefix}: {len(hits)} nodes named like {suffix}')
    full = hits[0].removesuffix('/MatMul')
    return full if whole else full.removeprefix(prefix)


def _scale_node(g: _Graph, prefix: str) -> str:
    hits = [
        n
        for n, node in g.named(prefix, r'/[^/]+/Mul$')
        if 'dy_t' not in n and node.op_type == 'Mul'
    ]
    if len(hits) != 1:
        raise common.ConversionError(f'{prefix}: {len(hits)} attention scale nodes')
    return hits[0]


def _mlp(g: _Graph, prefix: str, out: dict[str, np.ndarray], name: str) -> None:
    layers = g.named(prefix, r'/dense_\d+_1/MatMul$')
    if len(layers) != 2:
        raise common.ConversionError(f'{prefix}: {len(layers)} dense layers in the MLP, expected 2')
    for fc, (node_name, _) in zip(('fc1', 'fc2'), layers, strict=True):
        stem = node_name.removesuffix('/MatMul')
        out[f'{name}.mlp.{fc}.weight'], out[f'{name}.mlp.{fc}.bias'] = _linear(
            g, f'{stem}/MatMul', f'{stem}/BiasAdd'
        )


def _block(g: _Graph, prefix: str, out: dict[str, np.ndarray], name: str) -> tuple[int, str]:
    """One pre-norm block; returns its head count and the tensor holding its output."""
    _dyt(g, prefix, out, f'{name}.norm1', 0)
    heads = _attention(g, prefix, out, f'{name}.attn', fuse_q=True)
    _dyt(g, prefix, out, f'{name}.norm2', 1)
    _mlp(g, prefix, out, name)
    adds = [
        (int(m.group(1)), n)
        for n, _ in g.named(prefix, r'/add_\d+_1/Add$')
        if (m := re.search(r'/add_(\d+)_1/Add$', n))
    ]
    if len(adds) != 2:
        raise common.ConversionError(f'{prefix}: {len(adds)} residual additions, expected 2')
    return heads, g.output_of(max(adds)[1])


def read_graph(g: _Graph) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, str]]:
    """``(spec, tensors, cuts)`` of the source graph; ``g.used`` records the initialisers taken.

    Raises:
        ConversionError: a layer of another form than the one the engine builds, or a missing layer.
    """
    out: dict[str, np.ndarray] = {}
    cuts: dict[str, str] = {}
    # The stem: four 3 x 3 convolutions with SiLU, the max-blur pool after the first.
    convs = [
        (n, node)
        for n, node in g.named(_STEM_PREFIX, r'/BiasAdd$')
        if node.op_type == 'Conv' and 'max_blur' not in n
    ]
    if len(convs) != 4:
        raise common.ConversionError(f'{len(convs)} stem convolutions, expected 4')
    for i, (n, node) in enumerate(convs):
        _expect(node, kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], group=1)
        out[f'stem.{i}.weight'], out[f'stem.{i}.bias'] = g.input_of(n, 1), g.input_of(n, 2)
    cuts['stem'] = g.output_of(convs[-1][0].removesuffix('BiasAdd') + 'mul_1')
    pool = g.by_name[f'{_STEM_PREFIX}max_blur_pooling2d_1/MaxPool2d']
    _expect(pool, kernel_shape=[2, 2], strides=[1, 1], pads=[0, 0, 1, 1])
    blur_name = f'{_STEM_PREFIX}max_blur_pooling2d_1/depthwise'
    _expect(g.by_name[blur_name], kernel_shape=[3, 3], strides=[2, 2], pads=[0, 0, 1, 1])
    out['stem.blur.weight'] = g.input_of(blur_name, 1)
    # The patch embedding: a one-hot 2 x 2 unfolding, then a dense layer; folded into one convolution.
    channels = out['stem.3.weight'].shape[0]
    unfold = g.input_of(_ONE_HOT_PATCH, 1)
    _expect(g.by_name[_ONE_HOT_PATCH], kernel_shape=[2, 2], strides=[2, 2])
    dense_w, dense_b = _linear(g, 'mlp_1/dense_1/MatMul', 'mlp_1/dense_1/BiasAdd')
    out['embed.weight'], out['embed.bias'] = _fold_patches(unfold, dense_w, channels), dense_b
    out['pos_embed'] = g.tensor('pos_emb_1/Slice:0')
    cuts['embedded'] = g.output_of('Add')
    # Blocks over the patches, the token reducer, blocks over the reduced tokens.
    heads: set[int] = set()
    layers = 0
    while g.named(f'transformer_block_{layers + 1}_1/', r'/dy_t_'):
        h, cuts[f'block.{layers}'] = _block(
            g, f'transformer_block_{layers + 1}_1/', out, f'blocks.{layers}'
        )
        heads.add(h)
        layers += 1
    post = 0
    while g.named(f'post_reduce_transformer_block_{post + 1}_1/', r'/dy_t_'):
        h, cuts[f'post.{post}'] = _block(
            g, f'post_reduce_transformer_block_{post + 1}_1/', out, f'post.{post}'
        )
        heads.add(h)
        post += 1
    reducer = 'token_reducer_1/'
    out['reducer.query'] = g.tensor(f'{reducer}Tile/ReadVariableOp:0')[0]
    reducer_heads = _attention(g, reducer, out, 'reducer.attn', fuse_q=False)
    cuts['reduced'] = _dyt(g, reducer, out, 'reducer.norm', 0)
    out['head.weight'], out['head.bias'] = _linear(
        g, 'plate_1/dense_20_1/MatMul', 'plate_1/dense_20_1/BiasAdd'
    )
    cuts['plate'] = 'plate'
    if len(heads) != 1 or not layers or not post:
        raise common.ConversionError(f'blocks {layers}, post blocks {post}, heads {sorted(heads)}')
    spec = _spec(out, layers, post, (heads.pop(), reducer_heads), g.input_hw)
    return spec, out, cuts


def _fold_patches(unfold: np.ndarray, dense: np.ndarray, channels: int) -> np.ndarray:
    """``[out, channels, 2, 2]``: the dense layer ``dense`` ``[out, 4 * channels]`` applied to the patches
    the one-hot convolution ``unfold`` ``[4 * channels, channels, 2, 2]`` cuts, whose output ``(ky * 2 + kx) *
    channels + c`` is input ``(c, ky, kx)``. Raises when ``unfold`` is anything else."""
    want = np.zeros_like(unfold)
    for ky in range(2):
        for kx in range(2):
            for c in range(channels):
                want[(ky * 2 + kx) * channels + c, c, ky, kx] = 1.0
    if unfold.shape != want.shape or not np.array_equal(unfold, want):
        raise common.ConversionError(
            'the patch extractor is not the one-hot unfolding of 2 x 2 patches'
        )
    out = np.zeros((dense.shape[0], channels, 2, 2), dtype=np.float32)
    for ky in range(2):
        for kx in range(2):
            out[:, :, ky, kx] = dense[:, (ky * 2 + kx) * channels : (ky * 2 + kx + 1) * channels]
    return out


def _spec(
    tensors: dict[str, np.ndarray],
    layers: int,
    post: int,
    heads: tuple[int, int],
    size: tuple[int, int],
) -> dict[str, Any]:
    height, width = size
    stem = [tensors[f'stem.{i}.weight'].shape[0] for i in range(4)]
    w = tensors['embed.weight'].shape[0]
    grid = (height // 2 // 2, width // 2 // 2)  # the blur pool halves, the patch convolution halves
    return {
        'family': _ARCHITECTURE,
        'input_channels': 3,
        'input_height': height,
        'input_width': width,
        'stem_channels': stem,
        'patch': 2,
        'grid_height': grid[0],
        'grid_width': grid[1],
        'tokens': grid[0] * grid[1],
        'width': w,
        'heads': heads[0],
        'mlp_ratio': tensors['blocks.0.mlp.fc1.weight'].shape[0] / w,
        'layers': layers,
        'post_layers': post,
        'reducer_heads': heads[1],
        'slots': tensors['reducer.query'].shape[0],
        'classes': tensors['head.weight'].shape[0],
    }


# ----------------------------------------------------------------------------------------- the source


def load_source(onnx_path: Path, config_path: Path, url: str) -> Loaded:
    """The ONNX graph and its config as a source (the config must be the one the engine plan carries)."""
    config = shipped.load_config(config_path)
    shipped.check_config(config)
    model = onnx.load(str(onnx_path), load_external_data=False)
    return from_model(model, (str(config['alphabet']), str(config['pad_char'])), onnx_path, url)


def from_model(
    model: onnx.ModelProto, charset: tuple[str, str], onnx_path: Path, url: str
) -> Loaded:
    """A parsed graph as a source; ``charset`` is the alphabet and its pad character."""
    alphabet, pad = charset
    g = _Graph(model)
    spec, tensors, cuts = read_graph(g)
    spec['pad_char'] = pad
    if (
        spec['classes'] != len(alphabet)
        or pad not in alphabet
        or len(set(alphabet)) != len(alphabet)
    ):
        raise common.ConversionError(
            f'{spec["classes"]} classes against the alphabet {alphabet!r} with pad {pad!r}'
        )
    unused = sorted(
        n
        for n in g.init
        if n not in g.used
        and g.init[n].size > 1
        and g.init[n].dtype == np.float32
        and not _ignored(n)
    )
    if unused:
        raise common.ConversionError(
            f'weights of the source graph that nothing converts: {unused[:6]}'
        )
    source = common.SourceEntry(name=onnx_path.name, url=url, sha256=common.sha256_file(onnx_path))
    return Loaded(spec, tensors, source, onnx_path, alphabet, cuts)


def _ignored(name: str) -> bool:
    """Initialisers the engine's graph does not use: the region head, and constants (shapes, scales)."""
    return name.startswith(('region', 'const', 'Const', 'new_shape')) or '/Reshape' in name


# ----------------------------------------------------------------------------------------- the manifest


def model_spec(src: Loaded, name: str, version: int) -> common.ModelSpec:
    """The structure the file is held to, from the architecture the source defines (never from the file)."""
    return common.ModelSpec(
        name=name,
        version=version,
        architecture=_ARCHITECTURE,
        scale='cct-s-v2-global',
        input_shape=(3, src.spec['input_height'], src.spec['input_width']),
        class_names=tuple(src.alphabet),
        num_classes=src.spec['classes'],
        tensor_shapes=identity_text_numpy.expected_shapes(src.spec),
        spec=src.spec,
    )


def convert(src: Loaded, out_dir: Path, name: str, version: int = 1) -> common.ModelManifest:
    """Write the folder (unverified); ``verify`` sets the verdict."""
    converter = common.ConverterEntry(name='identity_text', version='1', tools=tool_versions())
    return common.write_model(
        out_dir, src.tensors, model_spec(src, name, version), src.source, converter
    )


# ----------------------------------------------------------------------------------------- inputs


def synthetic_plates(height: int, width: int) -> dict[str, np.ndarray]:
    """Six synthetic plate crops, ``uint8`` ``[3, height, width]`` RGB: characters drawn on plain plates
    (no photograph, no owner data), two of them with noise. The reader needs inputs, not a benchmark."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=height * 5 // 8)
    rng = np.random.default_rng(7)
    out: dict[str, np.ndarray] = {}
    plates = [
        ('ABC1234', (250, 250, 250), (10, 10, 10)),
        ('XK9021', (20, 40, 120), (240, 240, 240)),
        ('7QZ55B', (250, 210, 40), (20, 20, 20)),
        ('MN08', (230, 230, 230), (160, 20, 20)),
        ('GH7J42', (250, 250, 250), (10, 10, 10)),
        ('R5', (60, 60, 60), (250, 250, 250)),
    ]
    for i, (text, background, ink) in enumerate(plates):
        image = Image.new('RGB', (width, height), background)
        ImageDraw.Draw(image).text((width // 12, height // 6), text, fill=ink, font=font)
        pixels = np.asarray(image, dtype=np.int16)
        if i >= 4:
            pixels = pixels + rng.integers(-18, 19, pixels.shape)
        out[f'plate{i}'] = np.ascontiguousarray(
            np.clip(pixels, 0, 255).astype(np.uint8).transpose(2, 0, 1)
        )
    return out


def decode_text(probabilities: np.ndarray, alphabet: str, pad: str) -> str:
    """The text of one read: each slot's best class (the first maximum, as ``numpy.argmax``), the pad
    character dropped wherever it stands, as the frame engine does (``branches/ocr/slots.rs``)."""
    return ''.join(c for c in (alphabet[i] for i in probabilities.argmax(axis=-1)) if c != pad)


# ----------------------------------------------------------------------------------------- reference


def _ort_stages(src: Loaded, images: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """Every stage of the source graph on each image, from ONNX Runtime (CPU), batch of one."""
    import onnxruntime as ort

    model = onnx.load(str(src.onnx_path), load_external_data=False)
    have = {o.name for o in model.graph.output}
    for tensor in src.cuts.values():
        if tensor not in have:
            model.graph.output.append(onnx.helper.make_empty_tensor_value_info(tensor))
    session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
    names = list(src.cuts.values())
    out: dict[str, dict[str, np.ndarray]] = {}
    for key, image in images.items():
        nhwc = np.ascontiguousarray(image.transpose(1, 2, 0))[None]
        got = dict(zip(names, session.run(names, {'input': nhwc}), strict=True))
        stages = {stage: got[tensor][0] for stage, tensor in src.cuts.items()}
        stages['stem'] = stages['stem']  # NCHW [C, h, w]
        out[key] = stages
    return out


def numeric_checks(
    folder: Path, src: Loaded, images: dict[str, np.ndarray]
) -> tuple[dict[str, float], dict[str, float]]:
    """``(module errors, final-output errors)`` of the file's NumPy forward against ONNX Runtime on the
    source graph, and ``ReferenceMismatchError`` when any crop's decoded text differs."""
    with safe_open(str(folder / common.MODEL_FILE), framework='np') as f:
        tensors = {k: f.get_tensor(k) for k in list(f.keys())}
    net = identity_text_numpy.CctNumpy(src.spec, tensors)
    ref = _ort_stages(src, images)
    modules: dict[str, float] = {}
    outputs: dict[str, float] = {}
    for key, image in images.items():
        mine = net.run(image)
        for stage, want in ref[key].items():
            if stage == 'plate':
                continue
            err = reference.relative_error(want, mine[stage])
            modules[stage] = max(modules.get(stage, 0.0), err)
        outputs[f'{key}.plate'] = reference.relative_error(ref[key]['plate'], mine['plate'])
        text = [
            decode_text(p['plate'], src.alphabet, src.spec['pad_char']) for p in (ref[key], mine)
        ]
        if text[0] != text[1]:
            raise reference.ReferenceMismatchError(
                f"{key}: decoded text {text[1]!r} differs from the source graph's {text[0]!r}"
            )
    return modules, outputs


def verify(
    folder: Path,
    src: Loaded,
    name: str,
    version: int,
    images: dict[str, np.ndarray],
    rtol: float = reference.RTOL,
) -> common.ModelManifest:
    """Structure, then numbers; ``common.verify_model`` records the verdict and raises on any failure."""
    spec = model_spec(src, name, version)
    if common.structure_problems(folder, spec):
        return common.verify_model(folder, spec, module_errors={}, output_errors={}, rtol=rtol)
    modules, outputs = numeric_checks(folder, src, images)
    return common.verify_model(
        folder, spec, module_errors=modules, output_errors=outputs, rtol=rtol
    )


# --------------------------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    conv = sub.add_parser('convert', help='write and verify a model folder')
    conv.add_argument('source', type=Path, help='the reader ONNX graph (cct_s_v2_global.onnx)')
    conv.add_argument('--out', required=True, type=Path)
    conv.add_argument('--name', required=True)
    conv.add_argument('--version', type=int, default=1)
    ver = sub.add_parser('verify', help='verify an existing folder against its source')
    ver.add_argument('folder', type=Path)
    ver.add_argument('source', type=Path)
    for p in (conv, ver):
        p.add_argument('--config', required=True, type=Path, help="the reader's plate config yaml")
        p.add_argument(
            '--source-url',
            default=f'{shipped.SOURCE_BASE}/{shipped.ONNX_FILE}',
            help='where it is published',
        )
        p.add_argument('--rtol', type=float, default=reference.RTOL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        src = load_source(args.source, args.config, args.source_url)
        images = synthetic_plates(src.spec['input_height'], src.spec['input_width'])
        if args.command == 'convert':
            manifest = convert(src, args.out, args.name, args.version)
            folder, name, version = args.out, manifest.name, manifest.version
        else:
            folder = args.folder
            old = common.load_manifest(folder)
            name, version = old.name, old.version
        done = verify(folder, src, name, version, images, args.rtol)
    except (
        common.ConversionError,
        common.VerificationError,
        reference.ReferenceMismatchError,
    ) as exc:
        print(f'FAILED: {exc}', file=sys.stderr)
        return 1
    worst = max([*done.verification.modules.values(), *done.verification.outputs.values()])
    print(f'{done.name}: verified, worst relative error {worst:.3g} ({len(done.tensors)} tensors)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
