"""Convert PP-OCRv6 medium (detector or recogniser) to verified FP32 safetensors plus ``model.json``.

    cd export && python -m weights.ppocr convert det ppocrv6_det_medium.onnx --out DIR --name paddleocr_det
    cd export && python -m weights.ppocr convert rec ppocrv6_rec_medium.onnx --out DIR --name paddleocr_rec \\
        --dictionary ppocrv6_rec_medium.inference.yml
    cd export && python -m weights.ppocr verify rec DIR ppocrv6_rec_medium.onnx --dictionary ...

Run from ``export/`` with the repository root on ``PYTHONPATH`` (the export image sets it to ``/app``). The
sources are the ONNX files ``download_paddleocr.py`` fetches (PaddlePaddle's own ONNX repos, pinned by commit
and SHA-256). The graph is walked by dataflow (``ppocr_graph``, ``ppocr_parse``): any node the architecture
does not account for, any attribute that differs, any constant that is not the exporter's is a refusal. Exact
re-layouts are listed in ``ppocr_parse``'s docstring; the ``spec`` of the manifest holds what the engine builds
the network from (stem widths, the blocks with their strides, squeeze-excite widths and residuals, the
detector's feature taps and neck widths, the recogniser's heads and layer-norm epsilons) and the input
normalisation the frame engine's preprocessing and the model's first convolution must agree on.

The written folder is verified: structure against the architecture the source defines, then a NumPy forward
built only from the safetensors (``ppocr_numpy``) against ONNX Runtime on the source graph at every stage on
two synthetic inputs at 1e-4 relative; the recogniser's greedy CTC reading must also be identical. Anything off
leaves ``verification.passed`` false and exits non-zero. Plan: ``docs/design/v080_rust/00_plan.md`` sections
6.4 and 6.6.

Docs read: ONNX IR and operators (onnx 1.21), ONNX Runtime 1.30 ``InferenceSession`` (extra graph outputs),
safetensors 0.8.0, PaddleOCR PP-OCRv6 ``inference.yml`` (``PreProcess``, ``PostProcess.character_dict``).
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
from safetensors import safe_open

from weights import common, ppocr_numpy, reference
from weights.ppocr_graph import Graph
from weights.ppocr_parse import parse_det, parse_rec


_TOOLS = ('onnx', 'onnxruntime', 'numpy', 'safetensors')
SOURCE_BASE = 'https://huggingface.co/PaddlePaddle'
KINDS = {
    'det': ('ppocr_det', 'PP-OCRv6_medium_det_onnx'),
    'rec': ('ppocr_rec', 'PP-OCRv6_medium_rec_onnx'),
}
# The exporters' normalisation (export_paddleocr_det.UINT8_MEAN/UINT8_STD, and the recogniser's
# ``(x / 255 - 0.5) / 0.5`` of export_paddleocr_rec): applied to BGR planes of ``uint8 / 255``.
INPUT = {
    'det': {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]},
    'rec': {'mean': [0.5, 0.5, 0.5], 'std': [0.5, 0.5, 0.5]},
}
REC_HEIGHT = 48
BLANK = '<blank>'
SPACE = ' '


@dataclass(frozen=True)
class Loaded:
    """One source, read: what to write and what to hold the written file to."""

    kind: str
    spec: dict[str, Any]
    tensors: dict[str, np.ndarray]
    source: common.SourceEntry
    onnx_path: Path
    cuts: dict[str, str]
    class_names: tuple[str, ...]


def tool_versions() -> dict[str, str]:
    out = {}
    for name in _TOOLS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def character_names(config_path: Path) -> tuple[str, ...]:
    """The recogniser's classes by name: the CTC blank, the model's ``character_dict``, then the space."""
    import yaml

    document = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    chars = [str(c) for c in document['PostProcess']['character_dict']]
    return (BLANK, *chars, SPACE)


def from_model(
    kind: str, model: onnx.ModelProto, onnx_path: Path, url: str, class_names: tuple[str, ...] = ()
) -> Loaded:
    """A parsed graph as a source."""
    if kind not in KINDS:
        raise common.ConversionError(f'unknown model kind {kind!r} (det or rec)')
    g = Graph(model)
    dims = g.input_dims
    if len(dims) != 4 or dims[1] != 3:
        raise common.ConversionError(f'the input is not [N, 3, H, W]: {dims}')
    if kind == 'rec' and dims[2] != REC_HEIGHT:
        raise common.ConversionError(f'the recogniser reads {REC_HEIGHT} rows, the graph {dims[2]}')
    parsed = parse_det(g) if kind == 'det' else parse_rec(g)
    leftover = g.unused()
    if leftover:
        raise common.ConversionError(
            f'nodes of the source graph that nothing converts: {leftover[:6]}'
        )
    spec = dict(parsed.spec)
    spec['input'] = INPUT[kind]
    spec['input_height'] = 0 if kind == 'det' else REC_HEIGHT
    names: tuple[str, ...] = ()
    if kind == 'rec':
        names = class_names
        if len(names) != spec['classes']:
            raise common.ConversionError(
                f'{spec["classes"]} classes in the graph, {len(names)} names (the dictionary and '
                'the blank and space classes)'
            )
    source = common.SourceEntry(name=onnx_path.name, url=url, sha256=common.sha256_file(onnx_path))
    return Loaded(kind, spec, parsed.tensors, source, onnx_path, parsed.cuts, names)


def load_source(kind: str, onnx_path: Path, url: str, dictionary: Path | None) -> Loaded:
    model = onnx.load(str(onnx_path), load_external_data=False)
    names = character_names(dictionary) if (kind == 'rec' and dictionary) else ()
    return from_model(kind, model, onnx_path, url, names)


def expected_shapes(kind: str, spec: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """Every tensor of the file and its shape, from the architecture alone (never from the tensors)."""
    shapes: dict[str, tuple[int, ...]] = {}

    def layer(name: str, shape: tuple[int, ...], bias: int | None = None) -> None:
        shapes[f'{name}.weight'] = shape
        if bias is not None:
            shapes[f'{name}.bias'] = (bias,)

    c0, c1, c2, c3 = spec['stem']
    layer('stem.conv0', (c0, 3, 3, 3), c0)
    layer('stem.conv1', (c1, c0, 2, 2), c1)
    layer('stem.conv2', (c2, c1, 2, 2), c2)
    layer('stem.conv3', (c3, c0 + c2, 3, 3), c3)
    layer('pre', (spec['pre'], c3, 1, 1), spec['pre'])
    previous = spec['pre']
    for i, b in enumerate(spec['blocks']):
        if b['c_in'] != previous or b['residual'] != (
            b['c_in'] == b['c_out'] and b['stride'] == [1, 1]
        ):
            raise common.ConversionError(f'block {i} does not follow from the one before it')
        layer(f'blocks.{i}.dw', (b['c_in'], 1, 3, 3), b['c_in'])
        if b['se']:
            layer(f'blocks.{i}.se1', (b['se'], b['c_in'], 1, 1), b['se'])
            layer(f'blocks.{i}.se2', (b['c_in'], b['se'], 1, 1), b['c_in'])
        layer(f'blocks.{i}.pw1', (b['hidden'], b['c_in'], 1, 1), b['hidden'])
        layer(f'blocks.{i}.pw2', (b['c_out'], b['hidden'], 1, 1), b['c_out'])
        previous = b['c_out']
    if kind == 'det':
        _det_shapes(spec, layer)
    else:
        _rec_shapes(spec, previous, layer)
    return shapes


def _det_shapes(spec: dict[str, Any], layer: Any) -> None:
    n = spec['neck']
    inner, w, mid = n['inner'], n['width'], n['mid']
    for t, i in enumerate(spec['taps']):
        layer(f'neck.in{t}', (inner, spec['blocks'][i]['c_out'], 1, 1))
        layer(f'neck.lk{t}.dw', (inner, 1, n['lk'], n['lk']), inner)
        layer(f'neck.lk{t}.pw', (w, inner, 1, 1), w)
        if t < 3:
            layer(f'neck.down{t}', (w, w, 3, 3))
        layer(f'neck.refine{t}.dw', (w, 1, n['lk'], n['lk']), w)
        layer(f'neck.refine{t}.pw', (w, w, 1, 1), w)
        layer(f'neck.asf{t}.reduce', (mid, w, 1, 1), mid)
        for k in n['ks']:
            layer(f'neck.asf{t}.k{k}', (mid, mid, k, k), mid)
        layer(f'neck.asf{t}.expand', (w, mid, 1, 1), w)
    layer('head.conv', (w, 4 * w, 3, 3), w)
    layer('head.up1', (w, w, 2, 2), w)
    layer('head.up2', (w, 1, 2, 2), 1)


def _rec_shapes(spec: dict[str, Any], c_last: int, layer: Any) -> None:
    width, classes = spec['width'], spec['classes']
    layer('tail.a', (width, c_last, 1, 1), width)
    layer('tail.b', (width, c_last, 1, 1), width)
    layer('tail.dw', (width, 1, 1, 7), width)
    for i, entry in enumerate(spec['layers']):
        name = f'layers.{i}'
        layer(f'{name}.ln1', (width,), width)
        layer(f'{name}.qkv', (3 * width, width), 3 * width)
        layer(f'{name}.proj', (width, width), width)
        layer(f'{name}.ln2', (width,), width)
        layer(f'{name}.fc1', (entry['hidden'], width), entry['hidden'])
        layer(f'{name}.fc2', (width, entry['hidden']), width)
    layer('norm', (width,), width)
    layer('head', (classes, width), classes)


def model_spec(src: Loaded, name: str, version: int) -> common.ModelSpec:
    """The structure the file is held to, from the architecture the source defines."""
    architecture, _ = KINDS[src.kind]
    height = src.spec['input_height']
    return common.ModelSpec(
        name=name,
        version=version,
        architecture=architecture,
        scale='medium',
        input_shape=(3, height, 0),
        class_names=src.class_names,
        num_classes=len(src.class_names),
        tensor_shapes=expected_shapes(src.kind, src.spec),
        spec=src.spec,
    )


def convert(src: Loaded, out_dir: Path, name: str, version: int = 1) -> common.ModelManifest:
    """Write the folder (unverified); ``verify`` sets the verdict."""
    converter = common.ConverterEntry(name='ppocr', version='1', tools=tool_versions())
    return common.write_model(
        out_dir, src.tensors, model_spec(src, name, version), src.source, converter
    )


# ----------------------------------------------------------------------------------------- inputs


def synthetic_image(shape: tuple[int, int, int], seed: int) -> np.ndarray:
    """A synthetic ``uint8`` BGR ``[3, H, W]`` image (no photograph): blocks and bars of text-like
    contrast on a plain background, with noise. The nets need inputs, not a benchmark."""
    rng = np.random.default_rng(seed)
    h, w = shape[1:]
    img = np.full(shape, 235 - 40 * (seed % 2), dtype=np.int16)
    for r in range(3):
        y = 2 + r * (h // 3)
        x = 4 + 5 * r
        img[:, y : y + max(h // 6, 2), x : x + max(w // 2 + 9 * (seed % 2), 2)] = 25 + 30 * r
        img[:, y + 1 : y + max(h // 12, 2), x + 1 : x + max(w // 3, 2)] = 215
    img = img + rng.integers(-12 - 8 * (seed % 2), 13 + 8 * (seed % 2), shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def synthetic_inputs(kind: str) -> dict[str, np.ndarray]:
    """Two synthetic inputs of the converter's check."""
    shape = (3, 64, 96) if kind == 'det' else (3, REC_HEIGHT, 72)
    return {f'input{i}': synthetic_image(shape, 5 + i) for i in range(2)}


def normalise(kind: str, image: np.ndarray) -> np.ndarray:
    """The network's input, ``[1, 3, H, W]`` FP32: ``(x / 255 - mean) / std`` per BGR plane."""
    mean = np.array(INPUT[kind]['mean'], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(INPUT[kind]['std'], dtype=np.float32).reshape(1, 3, 1, 1)
    return ((image.astype(np.float32)[None] / np.float32(255.0) - mean) / std).astype(np.float32)


def ctc_text(probabilities: np.ndarray) -> list[int]:
    """The greedy CTC reading as class indices: the best class per step, repeats merged, blanks dropped."""
    best = probabilities.argmax(axis=-1)
    out: list[int] = []
    previous = -1
    for cls in best.tolist():
        if cls not in (previous, 0):
            out.append(cls)
        previous = cls
    return out


# ----------------------------------------------------------------------------------------- reference


def ort_stages(src: Loaded, inputs: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    import onnxruntime as ort

    model = onnx.load(str(src.onnx_path), load_external_data=False)
    have = {o.name for o in model.graph.output}
    for tensor in src.cuts.values():
        if tensor not in have:
            model.graph.output.append(onnx.helper.make_empty_tensor_value_info(tensor))
    session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
    names = list(dict.fromkeys(src.cuts.values()))
    out: dict[str, dict[str, np.ndarray]] = {}
    for key, image in inputs.items():
        got = dict(
            zip(
                names,
                session.run(names, {session_input(model): normalise(src.kind, image)}),
                strict=True,
            )
        )
        stages = {stage: got[tensor][0] for stage, tensor in src.cuts.items()}
        if 'features' in stages:
            stages['features'] = stages['features'][:, 0, :].T
        out[key] = stages
    return out


def session_input(model: onnx.ModelProto) -> str:
    return model.graph.input[0].name


def numeric_checks(
    folder: Path, src: Loaded, inputs: dict[str, np.ndarray]
) -> tuple[dict[str, float], dict[str, float]]:
    """``(module errors, final-output errors)`` of the file's NumPy forward against ONNX Runtime."""
    with safe_open(str(folder / common.MODEL_FILE), framework='np') as f:
        tensors = {k: f.get_tensor(k) for k in list(f.keys())}
    forward = ppocr_numpy.det_forward if src.kind == 'det' else ppocr_numpy.rec_forward
    final = 'map' if src.kind == 'det' else 'probabilities'
    ref = ort_stages(src, inputs)
    modules: dict[str, float] = {}
    outputs: dict[str, float] = {}
    for key, image in inputs.items():
        mine = forward(tensors, src.spec, normalise(src.kind, image))
        for stage, want in ref[key].items():
            err = reference.relative_error(want, mine[stage])
            if stage == final:
                outputs[f'{key}.{stage}'] = err
            else:
                modules[stage] = max(modules.get(stage, 0.0), err)
        if src.kind == 'rec' and ctc_text(ref[key]['probabilities']) != ctc_text(
            mine['probabilities']
        ):
            raise reference.ReferenceMismatchError(
                f'{key}: the greedy reading differs from the source graph'
            )
    return modules, outputs


def verify(
    folder: Path,
    src: Loaded,
    name: str,
    version: int,
    inputs: dict[str, np.ndarray],
    rtol: float = reference.RTOL,
) -> common.ModelManifest:
    """Structure, then numbers; ``common.verify_model`` records the verdict and raises on any failure."""
    spec = model_spec(src, name, version)
    if common.structure_problems(folder, spec):
        return common.verify_model(folder, spec, module_errors={}, output_errors={}, rtol=rtol)
    modules, outputs = numeric_checks(folder, src, inputs)
    return common.verify_model(
        folder, spec, module_errors=modules, output_errors=outputs, rtol=rtol
    )


# --------------------------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    conv = sub.add_parser('convert', help='write and verify a model folder')
    conv.add_argument('kind', choices=sorted(KINDS))
    conv.add_argument('source', type=Path, help='the ONNX graph')
    conv.add_argument('--out', required=True, type=Path)
    conv.add_argument('--name', required=True)
    conv.add_argument('--version', type=int, default=1)
    ver = sub.add_parser('verify', help='verify an existing folder against its source')
    ver.add_argument('kind', choices=sorted(KINDS))
    ver.add_argument('folder', type=Path)
    ver.add_argument('source', type=Path)
    for p in (conv, ver):
        p.add_argument('--dictionary', type=Path, help="the recogniser's inference.yml")
        p.add_argument('--source-url', default=None, help='where the source is published')
        p.add_argument('--rtol', type=float, default=reference.RTOL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    url = args.source_url or f'{SOURCE_BASE}/{KINDS[args.kind][1]}'
    try:
        if args.kind == 'rec' and args.dictionary is None:
            raise common.ConversionError('the recogniser needs --dictionary (its inference.yml)')
        src = load_source(args.kind, args.source, url, args.dictionary)
        inputs = synthetic_inputs(args.kind)
        if args.command == 'convert':
            manifest = convert(src, args.out, args.name, args.version)
            folder, name, version = args.out, manifest.name, manifest.version
        else:
            folder = args.folder
            old = common.load_manifest(folder)
            name, version = old.name, old.version
        done = verify(folder, src, name, version, inputs, args.rtol)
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
