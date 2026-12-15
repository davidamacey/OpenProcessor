"""Convert the SCRFD 10G face detector (insightface ``scrfd_10g_bnkps``) to verified FP32 safetensors plus ``model.json``.

    cd export && python -m weights.scrfd convert scrfd_10g_bnkps.onnx --out models/scrfd_10g_bnkps/1 \\
        --name scrfd_10g_bnkps [--source-url URL]
    cd export && python -m weights.scrfd verify models/scrfd_10g_bnkps/1 scrfd_10g_bnkps.onnx

Run from ``export/`` with the repository root on ``PYTHONPATH`` (the export image sets it to ``/app``).

The source is the published ONNX graph, in either form (the original with a free input size and flattened
outputs, or the engine's batched one with ``[batch, anchors, c]`` outputs; ``export/scrfd_onnx.py``). Batch
norms are folded into the convolutions in the file already. The converter walks the graph in the order of the
architecture (``face_onnx``), so a node of another kind or a wire that leads elsewhere is refused, and keeps
the layers' own values with three exact folds the engine's network wants:

- the learned scalar that multiplies each level's box branch is folded into that branch's convolution;
- the pixel normalisation ``(v - 127.5) / 128`` (``scrfd_constants``: mean 0.5, std 128/255 of ``v / 255``) is
  folded into the first convolution as a scale of ``255 / 128``, so the network reads
  ``(v - 127.5) / 255`` and zero padding keeps meaning mid-grey;
- nothing else is changed: the average pool of a shortcut and the stem's max pool stay in the graph spec.

The anchors, the box and keypoint decode, the non-maximum suppression and the alignment stay in the frame
engine. The ``spec`` of the manifest records the architecture; the one class is ``face``.

The written folder is verified: structure against the architecture the source defines, then a NumPy forward
built only from the safetensors (``scrfd_numpy``) against ONNX Runtime on the source graph at the stem, every
block, the neck outputs and the nine head tensors, on two images, at 1e-4 relative. Anything off leaves
``verification.passed`` false and exits non-zero. Plan: ``docs/design/v080_rust/00_plan.md`` section 6.6.

Docs read: insightface ``detection/scrfd`` (config ``scrfd_10g_bnkps.py``), ONNX IR and operators (``Conv``,
``MaxPool``, ``AveragePool``, ``Resize``, ``Mul``, ``Reshape``), onnx 1.21 Python API, ONNX Runtime 1.30
``InferenceSession``, safetensors 0.8.0.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import scrfd_constants
from google.protobuf.message import DecodeError
from safetensors import safe_open

from src.utils.http_download import sha256_file
from weights import common, face_onnx, public_images as public_images_module, reference, scrfd_numpy
from weights.face_onnx import Net, attribute


_TOOLS = ('onnx', 'onnxruntime', 'numpy', 'safetensors', 'pillow')
_ARCHITECTURE = 'scrfd'
_SCALE = '10g-bnkps'
_INPUT_SIZE = 640
_CLASS_NAMES = ('face',)
# The lowest score the engine's compact read of the detector's output may drop (plan 06 K3): a
# caller whose threshold is at or above it reads only the cells holding an anchor at or above it,
# one below it reads every anchor. The photo and video defaults are 0.5; 0.3 leaves room under
# them, and a crowd past the read's cap per image is read whole, so no floor changes an answer.
DECODE_SCORE_FLOOR = 0.3
_ANCHORS = 2
_TOWER_TAIL = ('score', 'bbox', 'kps')


@dataclass(frozen=True)
class Loaded:
    """One source, read: what to write and what to hold the written file to."""

    spec: dict[str, Any]
    tensors: dict[str, np.ndarray]
    source: common.SourceEntry
    onnx_path: Path
    cuts: dict[str, str]  # stage or output name -> the source graph's tensor that holds it


def tool_versions() -> dict[str, str]:
    out = {}
    for name in _TOOLS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


# ------------------------------------------------------------------------------------------ the graph


def _put(tensors: dict[str, np.ndarray], name: str, read: face_onnx.ConvRead) -> str:
    tensors[f'{name}.weight'], tensors[f'{name}.bias'] = read.weight, read.bias
    return read.out


def _block(net: Net, cur: str, tensors: dict[str, np.ndarray], name: str) -> tuple[str, int, int]:
    """One basic block reading ``cur``; returns ``(output tensor, stride, planes)``."""
    first = net.peek()
    stride = int(attribute(first, 'strides', [1, 1])[0]) if first is not None else 1
    a = net.conv(cur, k=3, stride=stride)
    tensors[f'{name}.conv1.weight'], tensors[f'{name}.conv1.bias'] = a.weight, a.bias
    relu = net.next('Relu', a.out)
    b = net.conv(relu.output[0], k=3, stride=1)
    tensors[f'{name}.conv2.weight'], tensors[f'{name}.conv2.bias'] = b.weight, b.bias
    short = cur
    pool = net.peek()
    if pool is not None and pool.op_type == 'AveragePool':
        node = net.next('AveragePool', cur)
        if (
            [int(v) for v in attribute(node, 'kernel_shape')] != [2, 2]
            or [int(v) for v in attribute(node, 'strides')] != [2, 2]
            or int(attribute(node, 'ceil_mode', 0)) != 1
            or any(attribute(node, 'pads', [0, 0, 0, 0]))
        ):
            raise common.ConversionError(f'{node.name}: not a 2x2 stride-2 ceil-mode average pool')
        sc = net.conv(node.output[0], k=1, stride=1)
        tensors[f'{name}.shortcut.weight'], tensors[f'{name}.shortcut.bias'] = sc.weight, sc.bias
        short = sc.out
    if (stride == 2) != (short != cur):
        raise common.ConversionError(f'{name}: a stride-{stride} block with an unexpected shortcut')
    add = net.next('Add')
    if list(add.input) != [b.out, short]:
        raise common.ConversionError(f'{add.name}: not the residual sum of {name}')
    out = net.next('Relu', add.output[0]).output[0]
    return out, stride, int(b.weight.shape[0])


def read_graph(net: Net) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, str]]:
    """The architecture spec, the tensors under their file names and the source tensor of each stage."""
    tensors: dict[str, np.ndarray] = {}
    cuts: dict[str, str] = {}
    cur = net.input.name
    stem: list[int] = []
    for i in range(3):
        read = net.conv(cur, k=3, stride=2 if i == 0 else 1)
        stem.append(int(read.weight.shape[0]))
        cur = net.next('Relu', _put(tensors, f'stem.{i}', read)).output[0]
    pool = net.next('MaxPool', cur)
    if (
        [int(v) for v in attribute(pool, 'kernel_shape')] != [2, 2]
        or [int(v) for v in attribute(pool, 'strides')] != [2, 2]
        or any(attribute(pool, 'pads', [0, 0, 0, 0]))
        or int(attribute(pool, 'ceil_mode', 0)) != 0
    ):
        raise common.ConversionError(f'{pool.name}: not the 2x2 stride-2 max pool of the stem')
    cur = cuts['stem'] = pool.output[0]
    stages: list[dict[str, int]] = []
    stage_out: list[str] = []
    while (
        (peek := net.peek()) is not None
        and peek.op_type == 'Conv'
        and ([int(v) for v in attribute(peek, 'kernel_shape')] == [3, 3])
    ):
        stride = int(attribute(peek, 'strides')[0])
        if stride == 2 or not stages:
            stages.append({'blocks': 0, 'planes': 0, 'stride': stride})
            stage_out.append(cur)
        name = f'layer{len(stages)}.{stages[-1]["blocks"]}'
        cur, _, planes = _block(net, cur, tensors, name)
        cuts[name] = cur
        stages[-1]['blocks'] += 1
        stages[-1]['planes'] = planes
        stage_out[-1] = cur
    if len(stages) < 3:
        raise common.ConversionError(f'{len(stages)} stages, the neck reads the last three')
    lat = [
        net.conv(stage_out[-3 + i], k=1, stride=1) for i in range(3)
    ]  # the three laterals come first in the file
    lateral_out = [_put(tensors, f'neck.lateral.{i}', r) for i, r in enumerate(lat)]
    feats = _neck(net, tensors, lateral_out)
    for i, f in enumerate(feats):
        cuts[f'neck.{i}'] = f
    head = _head(net, tensors, feats, cuts)
    spec = {
        'family': 'scrfd',
        'input_size': [_INPUT_SIZE, _INPUT_SIZE],
        'stem': stem,
        'stages': stages,
        'neck': {
            'channels': int(lat[0].weight.shape[0]),
            'in': [int(r.weight.shape[1]) for r in lat],
        },
        'head': head,
        'strides': list(scrfd_numpy.STRIDES),
    }
    net.done()
    return spec, tensors, cuts


def _resize(net: Net, inp: str) -> str:
    node = net.next('Resize', inp)
    if (
        attribute(node, 'mode', b'') != b'nearest'
        or attribute(node, 'coordinate_transformation_mode', b'') != b'asymmetric'
        or attribute(node, 'nearest_mode', b'') != b'floor'
    ):
        raise common.ConversionError(f'{node.name}: not a nearest, asymmetric, floor resize')
    return node.output[0]


def _sum(net: Net, a: str, b: str) -> str:
    node = net.next('Add')
    if list(node.input) != [a, b]:
        raise common.ConversionError(f'{node.name}: not the sum of {a!r} and {b!r}')
    return node.output[0]


def _neck(net: Net, tensors: dict[str, np.ndarray], lat: list[str]) -> list[str]:
    mid = _sum(net, lat[1], _resize(net, lat[2]))
    top = _sum(net, lat[0], _resize(net, mid))
    fpn = [
        _put(tensors, 'neck.fpn.0', net.conv(top, k=3, stride=1)),
        _put(tensors, 'neck.fpn.1', net.conv(mid, k=3, stride=1)),
        _put(tensors, 'neck.fpn.2', net.conv(lat[2], k=3, stride=1)),
    ]
    p1 = _sum(net, fpn[1], _put(tensors, 'neck.down.0', net.conv(fpn[0], k=3, stride=2)))
    p2 = _sum(net, fpn[2], _put(tensors, 'neck.down.1', net.conv(p1, k=3, stride=2)))
    return [
        fpn[0],
        _put(tensors, 'neck.pafpn.0', net.conv(p1, k=3, stride=1)),
        _put(tensors, 'neck.pafpn.1', net.conv(p2, k=3, stride=1)),
    ]


def _flatten(net: Net, conv_out: str, per_anchor: int) -> str:
    """``Transpose`` to NHWC and ``Reshape`` to ``[(batch,) -1, per_anchor]``; returns the tensor written."""
    t = net.next('Transpose', conv_out)
    perm = [int(v) for v in attribute(t, 'perm')]
    if perm not in ([0, 2, 3, 1], [2, 3, 0, 1]):  # the second is the batch-of-one original's
        raise common.ConversionError(f'{t.name}: transpose {perm}, not the NCHW to NHWC order')
    r = net.next('Reshape', t.output[0])
    shape = net.tensor_int(r.input[1])
    want = [-1, per_anchor] if perm[0] == 2 else [0, -1, per_anchor]
    if shape != want:
        raise common.ConversionError(f'{r.name}: reshape to {shape}, not {want}')
    return r.output[0]


def _head(
    net: Net, tensors: dict[str, np.ndarray], feats: list[str], cuts: dict[str, str]
) -> dict[str, Any]:
    scales: list[float] = []
    towers: list[int] = []
    anchors = 0
    for level, source in enumerate(feats):
        cur = source
        tower = 0
        while (
            (nxt := net.peek()) is not None
            and nxt.op_type == 'Conv'
            and (after := net.peek(1)) is not None
            and after.op_type == 'Relu'
        ):
            read = net.conv(cur, k=3, stride=1)
            cur = net.next('Relu', _put(tensors, f'head.{level}.tower.{tower}', read)).output[0]
            tower += 1
        towers.append(tower)
        cls = net.conv(cur, k=3, stride=1)
        reg = net.conv(cur, k=3, stride=1)
        mul = net.next('Mul', reg.out)
        scale = net.tensor(mul.input[1])
        if scale.size != 1:
            raise common.ConversionError(f'{mul.name}: the box scale is not a scalar')
        kps = net.conv(cur, k=3, stride=1)
        anchors = int(cls.weight.shape[0])
        if reg.weight.shape[0] != 4 * anchors or kps.weight.shape[0] != 10 * anchors:
            raise common.ConversionError(
                f'head {level}: branch widths disagree with {anchors} anchors'
            )
        scales.append(float(scale.reshape(())))
        tensors[f'head.{level}.cls.weight'], tensors[f'head.{level}.cls.bias'] = (
            cls.weight,
            cls.bias,
        )
        tensors[f'head.{level}.reg.weight'] = face_onnx.fold_scale(reg.weight, scales[-1])
        tensors[f'head.{level}.reg.bias'] = face_onnx.fold_scale(reg.bias, scales[-1])
        tensors[f'head.{level}.kps.weight'], tensors[f'head.{level}.kps.bias'] = (
            kps.weight,
            kps.bias,
        )
        stride = scrfd_numpy.STRIDES[level]
        sig = net.peek(2)
        if sig is None or sig.op_type != 'Sigmoid':
            raise common.ConversionError(
                f'head {level}: the class branch is not followed by a sigmoid'
            )
        score_in = _flatten(net, cls.out, 1)
        cuts[f'score_{stride}'] = net.next('Sigmoid', score_in).output[0]
        cuts[f'bbox_{stride}'] = _flatten(net, mul.output[0], 4)
        cuts[f'kps_{stride}'] = _flatten(net, kps.out, 10)
    if len(set(towers)) != 1 or anchors == 0:
        raise common.ConversionError(f'head towers of {towers} convolutions, {anchors} anchors')
    feat = int(tensors['head.0.tower.0.weight'].shape[0]) if towers[0] else 0
    return {
        'tower': towers[0],
        'feat': feat,
        'anchors': anchors,
        'classes': 1,
        'keypoints': 5,
        'reg_scale_folded': scales,
    }


def _folded_input(tensors: dict[str, np.ndarray]) -> float:
    """The source reads ``(v / 255 - mean) / std``; the file's first layer reads ``v / 255 - mean``."""
    scale = face_onnx.centred_scale(scrfd_constants.UINT8_MEAN, scrfd_constants.UINT8_STD)
    tensors['stem.0.weight'] = face_onnx.fold_scale(tensors['stem.0.weight'], scale)
    return scale


def from_model(model: onnx.ModelProto, onnx_path: Path, url: str) -> Loaded:
    """A parsed graph as a source."""
    net = Net(model)
    spec, tensors, cuts = read_graph(net)
    unused = net.unconverted()
    if unused:
        raise common.ConversionError(
            f'weights of the source graph that nothing converts: {unused[:6]}'
        )
    if list(net.outputs) != [cuts[f'{k}_{s}'] for k in _TOWER_TAIL for s in scrfd_numpy.STRIDES]:
        raise common.ConversionError(
            'the graph outputs are not the nine tensors, scores then boxes then points'
        )
    spec['normalize'] = {
        'mean': 127.5,
        'std': 128.0,
        'folded_into': 'stem.0',
        'scale': _folded_input(tensors),
    }
    source = common.SourceEntry(name=onnx_path.name, url=url, sha256=sha256_file(onnx_path))
    return Loaded(spec, tensors, source, onnx_path, cuts)


def load_source(path: Path, url: str) -> Loaded:
    try:
        model = onnx.load(str(path), load_external_data=False)
    except (OSError, DecodeError) as exc:
        raise common.ConversionError(f'{path}: not a readable ONNX file: {exc}') from exc
    return from_model(model, path, url)


# ----------------------------------------------------------------------------------------- the manifest


def model_spec(src: Loaded, name: str, version: int) -> common.ModelSpec:
    """The structure the file is held to, from the architecture the source defines (never from the file)."""
    return common.ModelSpec(
        name=name,
        version=version,
        architecture=_ARCHITECTURE,
        scale=_SCALE,
        task='detect',
        input_shape=(3, *src.spec['input_size']),
        class_names=_CLASS_NAMES,
        num_classes=len(_CLASS_NAMES),
        tensor_shapes=scrfd_numpy.expected_shapes(src.spec),
        spec=src.spec,
        decode_score_floor=DECODE_SCORE_FLOOR,
    )


def convert(src: Loaded, out_dir: Path, name: str, version: int = 1) -> common.ModelManifest:
    """Write the folder (unverified); ``verify`` sets the verdict."""
    converter = common.ConverterEntry(name='scrfd', version='1', tools=tool_versions())
    return common.write_model(
        out_dir, src.tensors, model_spec(src, name, version), src.source, converter
    )


# ----------------------------------------------------------------------------------------- inputs


def public_images(size: int) -> dict[str, np.ndarray]:
    """The two public COCO photos (one with faces), letterboxed to ``size`` x ``size``: ``uint8`` ``[1, 3, size, size]`` RGB."""
    from ultralytics.data.augment import LetterBox

    out = {}
    for key, bgr in public_images_module.load_bgr().items():
        boxed: Any = LetterBox((size, size), auto=False)(image=bgr)
        out[key] = np.ascontiguousarray(boxed[:, :, ::-1].transpose(2, 0, 1))[None]
    return out


# ----------------------------------------------------------------------------------------- reference


def _ort_stages(src: Loaded, images: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """Every cut of the source graph on each image (the source's own normalisation), ONNX Runtime CPU."""
    import onnxruntime as ort

    model = onnx.load(str(src.onnx_path), load_external_data=False)
    have = {o.name for o in model.graph.output}
    names = list(dict.fromkeys(src.cuts.values()))
    for tensor in names:
        if tensor not in have:
            model.graph.output.append(onnx.helper.make_empty_tensor_value_info(tensor))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        model.SerializeToString(), opts, providers=['CPUExecutionProvider']
    )
    out = {}
    for key, image in images.items():
        x = ((image.astype(np.float32) - 127.5) / 128.0).astype(np.float32)
        got = dict(zip(names, session.run(names, {src_input(model): x}), strict=True))
        out[key] = {stage: got[tensor] for stage, tensor in src.cuts.items()}
    return out


def src_input(model: onnx.ModelProto) -> str:
    return next(
        i.name for i in model.graph.input if i.name not in {t.name for t in model.graph.initializer}
    )


def numeric_checks(
    folder: Path, src: Loaded, images: dict[str, np.ndarray]
) -> tuple[dict[str, float], dict[str, float]]:
    """``(module errors, final-output errors)`` of the file's NumPy forward against ONNX Runtime."""
    with safe_open(str(folder / common.MODEL_FILE), framework='np') as f:
        tensors = {k: f.get_tensor(k) for k in list(f.keys())}
    net = scrfd_numpy.ScrfdNumpy(src.spec, tensors)
    ref = _ort_stages(src, images)
    outputs_of = {f'{k}_{s}' for k in _TOWER_TAIL for s in scrfd_numpy.STRIDES}
    modules: dict[str, float] = {}
    outputs: dict[str, float] = {}
    for key, image in images.items():
        mine = net.run(image)
        for stage, want in ref[key].items():
            got = mine[stage]
            if want.ndim == got.ndim - 1:  # the original graph's outputs are flat, batch of one
                got = got.reshape(want.shape)
            err = reference.relative_error(want, got)
            if stage in outputs_of:
                outputs[f'{key}.{stage}'] = err
            else:
                modules[stage] = max(modules.get(stage, 0.0), err)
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


def _default_url() -> str:
    return str(scrfd_constants.DOWNLOAD_PINS[0].url)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    conv = sub.add_parser('convert', help='write and verify a model folder')
    conv.add_argument('source', type=Path, help='the detector ONNX graph (scrfd_10g_bnkps.onnx)')
    conv.add_argument('--out', required=True, type=Path)
    conv.add_argument('--name', required=True)
    conv.add_argument('--version', type=int, default=1)
    ver = sub.add_parser('verify', help='verify an existing folder against its source')
    ver.add_argument('folder', type=Path)
    ver.add_argument('source', type=Path)
    for p in (conv, ver):
        p.add_argument(
            '--source-url', default=None, help='where it is published (default: the pin)'
        )
        p.add_argument('--rtol', type=float, default=reference.RTOL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        src = load_source(args.source, args.source_url or _default_url())
        images = public_images(_INPUT_SIZE)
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
