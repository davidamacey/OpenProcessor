"""Convert the MediaPipe Face Landmarker (FaceMesh V2 and Blendshape V2) to verified FP32 safetensors plus ``model.json``.

    cd export && python -m weights.face_landmarker convert landmarker face_landmarker.task \\
        --out models/facemesh_v2/1 --name facemesh_v2
    cd export && python -m weights.face_landmarker convert blendshapes face_landmarker.task \\
        --out models/blendshape_v2/1 --name blendshape_v2
    cd export && python -m weights.face_landmarker verify blendshapes models/blendshape_v2/1 face_landmarker.task

Run from ``export/`` with the repository root on ``PYTHONPATH`` (the export image sets it to ``/app``).

The source is Google's own bundle (``BUNDLE_URL``, never a mirror), pinned by SHA-256 together with the
SHA-256 of the two members read from it, ``face_landmarks_detector.tflite`` (478 points from a 256 x 256 face
crop, a face-presence logit and a tongue score that is cut away) and ``face_blendshapes.tflite`` (52 expression scores from 146
of those points). The bundle's BlazeFace detector is not used: SCRFD finds our faces. The pins are also
compared with what the litert-community card lists (``MIRROR_PREFIXES``); a mismatch names both values.

Each member is read by ``tflite_graph`` (LiteRT's own generated reader of the TFLite schema; no hand-written
flatbuffer parser, no TensorFlow, no ONNX step): the graph becomes the manifest's ``spec`` and the float16
weights are widened to FP32. An operator outside the model's known set is refused by name. The landmarker's
pixel scale (``1/255``: the model's own normalisation, mean 0 and std 255) is folded into its first convolution,
so it reads RGB values 0-255. The blendshape manifest carries the 52 output names in model order as its class
names and the 146-point subset it reads; the engine reads scores by name, never by index. The model carries no
names of its own (its metadata holds only the runtime version), so both lists come from MediaPipe's graph
source at the pinned tag (``MEDIAPIPE_SOURCE``, ``kBlendshapeNames`` and ``kLandmarksSubsetIdxs``).

The written folder is verified: structure against the graph the source defines, then the NumPy forward built
only from the file (``face_landmarker_numpy``) against the LiteRT interpreter on the member, at every tensor of
the graph and on every output, on two public face crops (``public_images``), at 1e-4 relative. Anything off
leaves ``verification.passed`` false and exits non-zero. Plan: ``docs/design/v080_rust/
17_culling_and_photo_quality_plan.md`` section 3.2.

Docs read: the LiteRT Python interpreter (``ai_edge_litert.interpreter.Interpreter`` 2.4.1: ``model_content``,
``experimental_op_resolver_type``, ``experimental_preserve_all_tensors``, https://ai.google.dev/edge/litert); the
MediaPipe Face Landmarker guide (https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
and Google's model cards "MediaPipe Face Mesh V2" and "Blendshape V2" (Apache License 2.0); MediaPipe v1.3.0
``face_blendshapes_graph.cc`` and ``face_landmarks_detector_graph.cc``; the litert-community card
(https://huggingface.co/litert-community/MediaPipe-FaceLandmarker).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from src.utils.http_download import sha256_file
from weights import common, public_images, reference, tflite_graph
from weights.face_landmarker_numpy import WEIGHT, GraphNumpy


BUNDLE = 'face_landmarker.task'
BUNDLE_URL = (
    'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/'
    + BUNDLE
)
BUNDLE_SHA256 = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
BUNDLE_BYTES = 3_758_596
LANDMARKER_MEMBER = 'face_landmarks_detector.tflite'
BLENDSHAPES_MEMBER = 'face_blendshapes.tflite'
MEMBER_SHA256 = {
    LANDMARKER_MEMBER: 'c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5',
    BLENDSHAPES_MEMBER: '4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082',
}
# The litert-community card (commit cfb66f449dc5cb9f8dada3d52174d4cdae1c9ef1) lists the bundle's full SHA-256
# and the first 16 hex digits of each member's.
MIRROR_PREFIXES = {
    BUNDLE: '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff',
    LANDMARKER_MEMBER: 'c7d54204ce044847',
    BLENDSHAPES_MEMBER: '4f36dded049db18d',
}
MEDIAPIPE_SOURCE = (
    'https://github.com/google-ai-edge/mediapipe/blob/dd1d0716a979cc3c94803df6c65c0cde3c53726e/'
    'mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc'
)  # tag v1.3.0, the release R5 and R5b ran
BLENDSHAPE_NAMES = (
    '_neutral', 'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft',
    'browOuterUpRight', 'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight', 'eyeBlinkLeft',
    'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight',
    'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft',
    'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen', 'jawRight',
    'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight',
    'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft',
    'mouthPressRight', 'mouthPucker', 'mouthRight', 'mouthRollLower', 'mouthRollUpper',
    'mouthShrugLower', 'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft',
    'mouthStretchRight', 'mouthUpperUpLeft', 'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight',
)  # fmt: skip
LANDMARK_SUBSET = (
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66,
    67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144,
    145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173,
    176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283, 284,
    285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332,
    334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386,
    387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473,
    474, 475, 476, 477,
)  # fmt: skip
LANDMARK_POINTS = 478
PIXEL_SCALE = 1.0 / 255.0
_TOOLS = ('ai-edge-litert', 'flatbuffers', 'numpy', 'safetensors', 'opencv-python')
_SCALE = 'float16-1'  # the bundle's precision and version path
_LANDMARKER_OPS = frozenset({
    'CONV_2D', 'DEPTHWISE_CONV_2D', 'PRELU', 'ADD', 'MAX_POOL_2D', 'PAD', 'LOGISTIC',
    'RESHAPE',
})  # fmt: skip
_BLENDSHAPE_OPS = frozenset({
    'MEAN', 'SUB', 'MUL', 'SUM', 'SQRT', 'DIV', 'RESHAPE', 'STRIDED_SLICE', 'TRANSPOSE',
    'CONV_2D', 'CONCATENATION', 'NEG', 'SQUARED_DIFFERENCE', 'ADD', 'RSQRT', 'LOGISTIC',
})  # fmt: skip


@dataclass(frozen=True)
class Kind:
    """One model of the bundle: what it is read as and what the reader holds its graph to."""

    key: str
    member: str
    architecture: str
    ends: tflite_graph.Interface
    ops: frozenset[str]
    class_names: tuple[str, ...] = ()
    pixel_scale: float | None = None


KINDS = {
    'landmarker': Kind(
        key='landmarker',
        member=LANDMARKER_MEMBER,
        architecture='facemesh_v2',
        ends=tflite_graph.Interface(
            'input_12',
            'image',
            (('Identity', 'face_landmarks'), ('Identity_1', 'presence')),
            # the tongue score: MediaPipe reads only the first two outputs
            # (face_landmarks_detector_graph.cc kFaceLandmarksOutputTensorsNum = 2), and so do we
            dropped=('Identity_2',),
        ),
        ops=_LANDMARKER_OPS,
        pixel_scale=PIXEL_SCALE,
    ),
    'blendshapes': Kind(
        key='blendshapes',
        member=BLENDSHAPES_MEMBER,
        architecture='blendshape_v2',
        ends=tflite_graph.Interface(
            'serving_default_input_points:0',
            'points',
            (('StatefulPartitionedCall:0', 'blendshapes'),),
        ),
        ops=_BLENDSHAPE_OPS,
        class_names=BLENDSHAPE_NAMES,
    ),
}


@dataclass(frozen=True)
class Pins:
    """What the bundle and its members must be (tests pass their own for a synthetic bundle)."""

    sha256: str = BUNDLE_SHA256
    members: Mapping[str, str] = field(default_factory=lambda: dict(MEMBER_SHA256))
    mirror: Mapping[str, str] = field(default_factory=lambda: dict(MIRROR_PREFIXES))


@dataclass(frozen=True)
class Loaded:
    """One model of the bundle, read: what to write and what to hold the written file to."""

    kind: Kind
    spec: dict[str, Any]
    tensors: dict[str, np.ndarray]
    source: common.SourceEntry
    members: dict[str, bytes]


def tool_versions() -> dict[str, str]:
    out = {}
    for name in _TOOLS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def _mirror_check(name: str, digest: str, pins: Pins) -> None:
    prefix = pins.mirror.get(name)
    if prefix is not None and not digest.startswith(prefix):
        raise common.ConversionError(
            f'{name}: SHA-256 {digest} does not match the mirror card, which lists {prefix}'
        )


def read_bundle(path: Path, pins: Pins | None = None) -> dict[str, bytes]:
    """The members of the pinned bundle by name; any other bundle or member is refused, naming both hashes."""
    pins = pins or Pins()
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise common.ConversionError(f'{path}: cannot be read: {exc}') from exc
    digest = hashlib.sha256(data).hexdigest()
    if digest != pins.sha256:
        raise common.ConversionError(
            f'{path.name}: SHA-256 {digest}, the pinned bundle is {pins.sha256}'
        )
    _mirror_check(BUNDLE, digest, pins)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            missing = sorted(set(pins.members) - set(bundle.namelist()))
            if missing:
                raise common.ConversionError(f'{path.name}: members missing: {missing}')
            members = {name: bundle.read(name) for name in pins.members}
    except zipfile.BadZipFile as exc:
        raise common.ConversionError(f'{path.name}: not a zip bundle: {exc}') from exc
    for name, member in members.items():
        got = hashlib.sha256(member).hexdigest()
        if got != pins.members[name]:
            raise common.ConversionError(
                f'{name}: SHA-256 {got}, the pinned member is {pins.members[name]}'
            )
        _mirror_check(name, got, pins)
    return members


# ----------------------------------------------------------------------------------------- the graph


def _fold_pixel_scale(spec: dict[str, Any], weights: dict[str, np.ndarray], scale: float) -> None:
    """The model's ``x / 255`` into the one convolution that reads the input (exact under zero padding)."""
    ref = spec['input']['ref']
    first = [op for op in spec['ops'] if ref in op['inputs']]
    if len(first) != 1 or first[0]['op'] != 'CONV_2D' or first[0]['inputs'][0] != ref:
        raise common.ConversionError('the input feeds something other than one convolution')
    name = first[0]['inputs'][1][len(WEIGHT) :]
    if sum(WEIGHT + name in op['inputs'] for op in spec['ops']) != 1:
        raise common.ConversionError(f'the first filter {name} is shared')
    weights[name] = (weights[name].astype(np.float64) * scale).astype(np.float32)
    spec['normalize'] = {'scale': scale, 'folded_into': name, 'input_range': [0, 255]}


def _kind_rules(spec: dict[str, Any], kind: Kind) -> None:
    """What each model's reader relies on beyond the graph: the point count and the names by position."""
    by_name = {o['name']: o for o in spec['outputs']}
    if kind.key == 'landmarker':
        size = int(np.prod(by_name['face_landmarks']['shape']))
        if size != LANDMARK_POINTS * 3:
            raise common.ConversionError(f'{size} landmark values, expected {LANDMARK_POINTS} x 3')
        by_name['face_landmarks']['points'] = LANDMARK_POINTS
        by_name['presence']['apply'] = 'sigmoid'  # MediaPipe's TensorsToFloatsCalculator SIGMOID
        return
    size = int(np.prod(by_name['blendshapes']['shape']))
    if size != len(kind.class_names):
        raise common.ConversionError(
            f'{size} blendshape scores, {len(kind.class_names)} names in {MEDIAPIPE_SOURCE}'
        )
    if list(spec['input']['shape'][-2:]) != [len(LANDMARK_SUBSET), 2]:
        raise common.ConversionError(f'input {spec["input"]["shape"]}, expected [1, 146, 2]')
    spec['landmark_subset'] = list(LANDMARK_SUBSET)
    spec['names_source'] = MEDIAPIPE_SOURCE


def read_graph(member: bytes, kind: Kind) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """``(spec, weights)`` of one member: the graph the manifest records and the FP32 weights."""
    graph, weights = tflite_graph.read_tflite(member, kind.member, kind.ops, kind.ends)
    spec: dict[str, Any] = {
        'graph': 'tflite',
        'layout': 'NHWC',
        'filter_layout': {'CONV_2D': 'OHWI', 'DEPTHWISE_CONV_2D': '1HWO'},
        'member': kind.member,
        'member_sha256': hashlib.sha256(member).hexdigest(),
        **graph,
    }
    if kind.pixel_scale is not None:
        _fold_pixel_scale(spec, weights, kind.pixel_scale)
    _kind_rules(spec, kind)
    return spec, weights


def load_source(path: Path, model: str, url: str, pins: Pins | None = None) -> Loaded:
    """One model (``landmarker`` or ``blendshapes``) of the bundle at ``path``."""
    kind = KINDS[model]
    members = read_bundle(path, pins)
    spec, tensors = read_graph(members[kind.member], kind)
    source = common.SourceEntry(name=BUNDLE, url=url, sha256=sha256_file(path))
    return Loaded(kind, spec, tensors, source, members)


# ----------------------------------------------------------------------------------------- the manifest


def model_spec(src: Loaded, name: str, version: int) -> common.ModelSpec:
    """The structure the file is held to, from the graph the source defines (never from the file)."""
    return common.ModelSpec(
        name=name,
        version=version,
        architecture=src.kind.architecture,
        scale=_SCALE,
        input_shape=tuple(src.spec['input']['shape'][1:]),
        class_names=src.kind.class_names,
        num_classes=len(src.kind.class_names),
        tensor_shapes={n: tuple(a.shape) for n, a in src.tensors.items()},
        spec=src.spec,
    )


def convert(src: Loaded, out_dir: Path, name: str, version: int = 1) -> common.ModelManifest:
    """Write the folder (unverified); ``verify`` sets the verdict."""
    converter = common.ConverterEntry(name='face_landmarker', version='1', tools=tool_versions())
    return common.write_model(
        out_dir, src.tensors, model_spec(src, name, version), src.source, converter
    )


# ----------------------------------------------------------------------------------------- reference


def litert_tensors(member: bytes, x: np.ndarray) -> dict[int, np.ndarray]:
    """Every tensor of the member after one run of the LiteRT interpreter on ``x`` (its builtin CPU kernels,
    no delegate, every intermediate kept), by tensor index."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    interpreter = Interpreter(
        model_content=member,
        num_threads=1,
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        experimental_preserve_all_tensors=True,
    )
    interpreter.allocate_tensors()
    interpreter.set_tensor(interpreter.get_input_details()[0]['index'], x.astype(np.float32))
    interpreter.invoke()
    out = {}
    for detail in interpreter.get_tensor_details():
        try:
            out[detail['index']] = np.array(interpreter.get_tensor(detail['index']))
        except ValueError:  # a float16 source constant: it lives in no arena buffer
            continue
    return out


def _source_input(src: Loaded, x: np.ndarray) -> np.ndarray:
    """What the source model reads for our input: the folded pixel scale undone."""
    scale = src.spec.get('normalize', {}).get('scale')
    return x if scale is None else (x.astype(np.float64) * scale).astype(np.float32)


def face_crops(size: int, check_dir: Path | None = None) -> dict[str, np.ndarray]:
    """The two faces of the public COCO photo (val2017 000000286553, hand-set square boxes) and any check
    photos of ``check_dir``, each resized to ``size``: float32 RGB 0-255, ``[1, size, size, 3]``."""
    import cv2

    bgr = public_images.load_bgr()['faces']
    boxes = {'left': (83, 20, 233, 170), 'right': (362, 62, 518, 218)}
    crops = {key: bgr[y0:y1, x0:x1] for key, (x0, y0, x1, y1) in boxes.items()}
    if check_dir is not None:
        crops.update(public_images.load_dir_bgr(check_dir))
    out = {}
    for key, crop in crops.items():
        rgb = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        out[key] = np.ascontiguousarray(rgb, dtype=np.float32)[None]
    return out


def model_inputs(src: Loaded, check_dir: Path | None = None) -> dict[str, np.ndarray]:
    """The verification inputs: face crops for the landmarker; for the blendshape model, the 146 points
    (x, y in crop pixels) the bundle's own landmarker finds on those crops under LiteRT."""
    landmarker = KINDS['landmarker']
    member = src.members[landmarker.member]
    lm_spec, _ = read_graph(member, landmarker)
    crops = face_crops(lm_spec['input']['shape'][1], check_dir)
    if src.kind.key == 'landmarker':
        return crops
    out_index = int(lm_spec['outputs'][0]['ref'][1:])
    points = {}
    for key, crop in crops.items():
        xyz = litert_tensors(member, crop * PIXEL_SCALE)[out_index].reshape(LANDMARK_POINTS, 3)
        points[key] = xyz[list(LANDMARK_SUBSET), :2].astype(np.float32)[None]
    return points


def numeric_checks(
    folder: Path, src: Loaded, inputs: Mapping[str, np.ndarray]
) -> tuple[dict[str, float], dict[str, float]]:
    """``(worst error per operator kind over every tensor, final-output errors)`` of the file's NumPy forward
    against the LiteRT interpreter on the member."""
    with safe_open(str(folder / common.MODEL_FILE), framework='np') as f:
        tensors = {k: f.get_tensor(k) for k in list(f.keys())}
    net = GraphNumpy(src.spec, tensors)
    member = src.members[src.kind.member]
    modules: dict[str, float] = {}
    outputs: dict[str, float] = {}
    for key, x in inputs.items():
        mine = net.run(x)
        ref = litert_tensors(member, _source_input(src, x))
        for op in src.spec['ops']:
            (out,) = op['outputs']
            err = reference.relative_error(ref[int(out[1:])], mine[out])
            modules[op['op']] = max(modules.get(op['op'], 0.0), err)
        for o in src.spec['outputs']:
            outputs[f'{key}.{o["name"]}'] = reference.relative_error(
                ref[int(o['ref'][1:])], mine[o['ref']]
            )
    return modules, outputs


def verify(
    folder: Path,
    src: Loaded,
    name: str,
    version: int,
    inputs: Mapping[str, np.ndarray],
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
    conv.add_argument('model', choices=sorted(KINDS))
    conv.add_argument('source', type=Path, help=f'the bundle ({BUNDLE})')
    conv.add_argument('--out', required=True, type=Path)
    conv.add_argument('--name', required=True)
    conv.add_argument('--version', type=int, default=1)
    ver = sub.add_parser('verify', help='verify an existing folder against its source')
    ver.add_argument('model', choices=sorted(KINDS))
    ver.add_argument('folder', type=Path)
    ver.add_argument('source', type=Path)
    for p in (conv, ver):
        p.add_argument('--source-url', default=BUNDLE_URL, help='where it is published')
        p.add_argument('--rtol', type=float, default=reference.RTOL)
        p.add_argument('--check-images', type=Path, default=None, help='extra face photos')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        src = load_source(args.source, args.model, args.source_url)
        inputs = model_inputs(src, args.check_images)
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
