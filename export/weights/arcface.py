"""Convert ArcFace IResNet-50 (insightface ``w600k_r50``) to verified FP32 safetensors plus ``model.json``.

    cd export && python -m weights.arcface convert arcface_w600k_r50.onnx --out models/arcface_w600k_r50/1 \\
        --name arcface_w600k_r50 [--source-url URL]
    cd export && python -m weights.arcface verify models/arcface_w600k_r50/1 arcface_w600k_r50.onnx

Run from ``export/`` with the repository root on ``PYTHONPATH`` (the export image sets it to ``/app``).

The source is the published ONNX graph (``export/download_face_models.py`` pins it): convolution batch norms are
folded in the file already, each block keeps its own batch norm ahead of the first convolution. The converter
walks the graph in the order of the architecture (``face_onnx``): a node of another kind or a wire that leads
elsewhere is refused. The file keeps the layers' own values with these exact folds:

- each block batch norm becomes a per-channel ``scale`` and ``shift`` (``gamma / sqrt(var + eps)``);
- the last stage's batch norm and the embedding's batch norm are folded into the fully connected layer
  (a scale of the input channels, a scale and shift of the output), which is stored as a
  ``[512, 512, 7, 7]`` weight in the source's flatten order;
- the pixel normalisation ``(v - 127.5) / 127.5`` (``export_face_recognition.UINT8_MEAN`` / ``UINT8_STD``) is
  folded into the first convolution as a scale of 2, so the network reads ``(v - 127.5) / 255``.

The ``PReLU`` slopes are stored as vectors. The embedding is the raw output; the frame engine normalises it. The
``spec`` of the manifest records the architecture; the model classifies nothing, so it has no class names.

The written folder is verified: structure against the architecture the source defines, then a NumPy forward
built only from the safetensors (``arcface_numpy``) against ONNX Runtime on the source graph at the stem, every
block and the embedding, on two aligned faces, at 1e-4 relative. Anything off leaves ``verification.passed``
false and exits non-zero. Plan: ``docs/design/v080_rust/00_plan.md`` section 6.6.

Docs read: insightface ``recognition/arcface_torch/backbones/iresnet.py``, ONNX IR and operators
(``BatchNormalization`` inference form, ``PRelu``, ``Flatten``, ``Gemm``), onnx 1.21 Python API, ONNX Runtime
1.30 ``InferenceSession``, safetensors 0.8.0.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import export_face_recognition
import numpy as np
import onnx
from google.protobuf.message import DecodeError
from safetensors import safe_open

from weights import arcface_numpy, common, face_onnx, reference
from weights.face_onnx import Net, attribute


_TOOLS = ('onnx', 'onnxruntime', 'numpy', 'safetensors', 'pillow')
_ARCHITECTURE = 'iresnet'
_SCALE = 'r50-w600k'
_DOWNSAMPLE = 16  # the four stages of stride 2 divide the side by 16 (112 gives a 7 x 7 map)


@dataclass(frozen=True)
class Loaded:
    """One source, read: what to write and what to hold the written file to."""

    spec: dict[str, Any]
    tensors: dict[str, np.ndarray]
    source: common.SourceEntry
    onnx_path: Path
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


def _batch_norm(
    net: Net, inp: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str]:
    node = net.next('BatchNormalization', inp)
    gamma, beta, mean, var = (net.tensor(n) for n in node.input[1:5])
    return gamma, beta, mean, var, float(attribute(node, 'epsilon', 1e-5)), node.output[0]


def _affine(parts: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray]:
    """``y = scale * x + shift`` of an inference batch norm, in float64."""
    gamma, beta, mean, var, eps = (np.asarray(p, dtype=np.float64) for p in parts[:5])
    scale = gamma / np.sqrt(var + eps)
    return scale, beta - mean * scale


def _prelu(net: Net, inp: str, channels: int) -> tuple[np.ndarray, str]:
    node = net.next('PRelu', inp)
    slope = net.tensor(node.input[1])
    if slope.shape != (channels, 1, 1):
        raise common.ConversionError(f'{node.name}: slope {slope.shape}, one per channel expected')
    return slope.reshape(channels), node.output[0]


def read_graph(net: Net) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, str]]:
    """The architecture spec, the tensors under their file names and the source tensor of each stage."""
    tensors: dict[str, np.ndarray] = {}
    cuts: dict[str, str] = {}
    dims = [d.dim_value for d in net.input.type.tensor_type.shape.dim]
    size = dims[2] if len(dims) == 4 else 0
    if len(dims) != 4 or dims[1] != 3 or dims[3] != size or size <= 0 or size % _DOWNSAMPLE:
        raise common.ConversionError(
            f'the input is {dims}, a square image of a side divisible by {_DOWNSAMPLE} expected'
        )
    stem = net.conv(net.input.name, k=3, stride=1)
    tensors['stem.weight'], tensors['stem.bias'] = stem.weight, stem.bias
    c = int(stem.weight.shape[0])
    tensors['stem.prelu'], cur = _prelu(net, stem.out, c)
    cuts['stem'] = cur
    stages: list[dict[str, int]] = []
    while (
        (nxt := net.peek()) is not None
        and nxt.op_type == 'BatchNormalization'
        and (after := net.peek(1)) is not None
        and after.op_type == 'Conv'
    ):
        *bn, bn_out = _batch_norm(net, cur)
        scale, shift = _affine(tuple(bn))
        a = net.conv(bn_out, k=3, stride=1)
        slope, act = _prelu(net, a.out, int(a.weight.shape[0]))
        conv2_node = net.peek()
        stride = int(attribute(conv2_node, 'strides', [1, 1])[0]) if conv2_node is not None else 1
        b = net.conv(act, k=3, stride=stride)
        short = cur
        planes = int(b.weight.shape[0])
        sc = None
        if (p := net.peek()) is not None and p.op_type == 'Conv':
            sc = net.conv(cur, k=1, stride=stride)
            short = sc.out
        if (sc is not None) != (stride == 2) or planes != a.weight.shape[0]:
            raise common.ConversionError('a block whose shortcut and stride disagree')
        if stride == 2:
            stages.append({'blocks': 0, 'planes': planes, 'stride': 2})
        elif not stages or stages[-1]['planes'] != planes or int(a.weight.shape[1]) != planes:
            raise common.ConversionError('a stride-1 block that changes the width')
        name = f'layer{len(stages)}.{stages[-1]["blocks"]}'
        stages[-1]['blocks'] += 1
        tensors[f'{name}.bn.scale'] = scale.astype(np.float32)
        tensors[f'{name}.bn.shift'] = shift.astype(np.float32)
        tensors[f'{name}.conv1.weight'], tensors[f'{name}.conv1.bias'] = a.weight, a.bias
        tensors[f'{name}.prelu'] = slope
        tensors[f'{name}.conv2.weight'], tensors[f'{name}.conv2.bias'] = b.weight, b.bias
        if sc is not None:
            tensors[f'{name}.shortcut.weight'], tensors[f'{name}.shortcut.bias'] = (
                sc.weight,
                sc.bias,
            )
        add = net.next('Add')
        if list(add.input) != [b.out, short]:
            raise common.ConversionError(f'{add.name}: not the residual sum of {name}')
        cur = cuts[name] = add.output[0]
    if not stages:
        raise common.ConversionError('no blocks between the stem and the classifier')
    c = stages[-1]['planes']
    tail = _classifier(net, cur, c, tensors, size)
    cuts['output'] = tail
    spec = {
        'family': 'iresnet',
        'input_size': [size, size],
        'stem': int(stem.weight.shape[0]),
        'stages': stages,
        'embedding': int(tensors['fc.bias'].shape[0]),
        'final_map': [size // _DOWNSAMPLE] * 2,
    }
    net.done()
    return spec, tensors, cuts


def _classifier(net: Net, cur: str, c: int, tensors: dict[str, np.ndarray], size: int) -> str:
    """bn, flatten, fully connected, bn: folded into one layer; returns the embedding's tensor."""
    *bn2, bn2_out = _batch_norm(net, cur)
    flat = net.next('Flatten', bn2_out)
    if int(attribute(flat, 'axis', 1)) != 1:
        raise common.ConversionError(f'{flat.name}: flatten at another axis')
    gemm = net.next('Gemm', flat.output[0])
    if (
        int(attribute(gemm, 'transB', 0)) != 1
        or int(attribute(gemm, 'transA', 0)) != 0
        or float(attribute(gemm, 'alpha', 1.0)) != 1.0
        or float(attribute(gemm, 'beta', 1.0)) != 1.0
    ):
        raise common.ConversionError(f'{gemm.name}: not a plain x * W^T + b')
    weight, bias = net.tensor(gemm.input[1]), net.tensor(gemm.input[2])
    side = size // _DOWNSAMPLE
    n = int(bias.shape[0]) if bias.ndim == 1 else 0
    if n == 0 or weight.shape != (n, c * side * side):
        raise common.ConversionError(
            f'{gemm.name}: weight {weight.shape}, bias {bias.shape} for a {c}x{side}x{side} map'
        )
    *bn_f, out = _batch_norm(net, gemm.output[0])
    s2, t2 = _affine(tuple(bn2))
    sf, tf = _affine(tuple(bn_f))
    w = weight.astype(np.float64).reshape(n, c, side, side)
    b = bias.astype(np.float64) + (w * t2.reshape(1, c, 1, 1)).sum(axis=(1, 2, 3))
    w = w * s2.reshape(1, c, 1, 1)
    tensors['fc.weight'] = (w * sf.reshape(-1, 1, 1, 1)).astype(np.float32)
    tensors['fc.bias'] = ((b * sf) + tf).astype(np.float32)
    return out


def from_model(model: onnx.ModelProto, onnx_path: Path, url: str) -> Loaded:
    """A parsed graph as a source."""
    net = Net(model)
    spec, tensors, cuts = read_graph(net)
    unused = net.unconverted()
    if unused:
        raise common.ConversionError(
            f'weights of the source graph that nothing converts: {unused[:6]}'
        )
    if net.outputs != [cuts['output']]:
        raise common.ConversionError('the graph has outputs other than the embedding')
    scale = face_onnx.centred_scale(
        export_face_recognition.UINT8_MEAN, export_face_recognition.UINT8_STD
    )
    tensors['stem.weight'] = face_onnx.fold_scale(tensors['stem.weight'], scale)
    spec['normalize'] = {'mean': 127.5, 'std': 127.5, 'folded_into': 'stem', 'scale': scale}
    source = common.SourceEntry(name=onnx_path.name, url=url, sha256=common.sha256_file(onnx_path))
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
        input_shape=(3, *src.spec['input_size']),
        class_names=(),
        num_classes=0,
        tensor_shapes=arcface_numpy.expected_shapes(src.spec),
        spec=src.spec,
    )


def convert(src: Loaded, out_dir: Path, name: str, version: int = 1) -> common.ModelManifest:
    """Write the folder (unverified); ``verify`` sets the verdict."""
    converter = common.ConverterEntry(name='arcface', version='1', tools=tool_versions())
    return common.write_model(
        out_dir, src.tensors, model_spec(src, name, version), src.source, converter
    )


# ----------------------------------------------------------------------------------------- inputs


def public_faces(size: int) -> dict[str, np.ndarray]:
    """Two aligned-face-sized crops of a public photo (Ultralytics' bundled ``zidane.jpg``: the two faces,
    cut by hand-set boxes and resized to ``size``): ``uint8`` ``[1, 3, size, size]`` RGB. The network needs
    inputs with face statistics, not a benchmark."""
    import cv2
    import ultralytics

    path = Path(ultralytics.__file__).parent / 'assets' / 'zidane.jpg'
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise common.ConversionError(f'public image {path} is missing')
    out = {}
    for key, (x0, y0, x1, y1) in {
        'left': (730, 120, 1000, 450),
        'right': (270, 160, 520, 470),
    }.items():
        crop = cv2.resize(bgr[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
        out[key] = np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1))[None]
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
    inputs = {i.name for i in model.graph.input} - {t.name for t in model.graph.initializer}
    (input_name,) = inputs
    out = {}
    for key, image in images.items():
        x = ((image.astype(np.float32) - 127.5) / 127.5).astype(np.float32)
        got = dict(zip(names, session.run(names, {input_name: x}), strict=True))
        out[key] = {stage: got[tensor] for stage, tensor in src.cuts.items()}
    return out


def numeric_checks(
    folder: Path, src: Loaded, images: dict[str, np.ndarray]
) -> tuple[dict[str, float], dict[str, float]]:
    """``(module errors, final-output errors)`` of the file's NumPy forward against ONNX Runtime."""
    with safe_open(str(folder / common.MODEL_FILE), framework='np') as f:
        tensors = {k: f.get_tensor(k) for k in list(f.keys())}
    net = arcface_numpy.ArcfaceNumpy(src.spec, tensors)
    ref = _ort_stages(src, images)
    modules: dict[str, float] = {}
    outputs: dict[str, float] = {}
    for key, image in images.items():
        mine = net.run(image)
        for stage, want in ref[key].items():
            err = reference.relative_error(want, mine[stage])
            if stage == 'output':
                outputs[f'{key}.embedding'] = err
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
    import download_face_models

    return str(download_face_models.MODELS['arcface_w600k_r50']['pins'][0].url)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    conv = sub.add_parser('convert', help='write and verify a model folder')
    conv.add_argument(
        'source', type=Path, help='the recogniser ONNX graph (arcface_w600k_r50.onnx)'
    )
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
        images = public_faces(src.spec['input_size'][0])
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
