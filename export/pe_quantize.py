"""INT8 Q/DQ graph of the PE-Core L14 crop encoder by ModelOpt post-training quantisation (plan 14 TK6a, E3).

The recipe for ``pe_crop_encoder_int8``: the 224 crop encoder's cut graph (``trt/sources/pe.py``, the pinned
checkpoint exported and proved against ``model.safetensors``) becomes an explicitly quantised graph whose scales sit
in ``QuantizeLinear`` / ``DequantizeLinear`` nodes, calibrated on public COCO photos cut the way the engine cuts a box
(letterboxed whole to the square, grey 128 padding). The sensitive ends of the network stay FP32: the patch
embedding, the attention-pooling head and the final projection (``EXCLUDE``); the attention products inside the
blocks are left unquantised too (``disable_mha_qdq``).

    python export/pe_quantize.py --models-dir /app/models --source-dir /app/pytorch_models --out /app/int8

writes ``<out>/pe_crop_encoder_int8.onnx`` and ``<out>/report.json`` and exits 1 when the graph's embeddings differ
from the FP32 graph's by less than ``COSINE_BAR`` (cosine) on photos the calibration did not see. PE INT8 failed
every vector gate before (v0.7.0 research, issue 213): this is the check that decides whether it does again, run in
the export container as wave row R2b. **Nothing serves the graph yet**: the engine key knows two precisions, ``fp16``
and ``fp32`` (``trt/engine_key.py``, held equal to the Rust reader by shared goldens), so an INT8 engine needs a
``precision`` value in both readers and the build's request line. Until that card exists ``pe_crop_encoder_int8``
has no recipe in ``model_sources.py`` and no ``config.pbtxt``, and an install of that name refuses.

Docs read: ModelOpt 0.48.0 ``modelopt.onnx.quantization.quantize`` and the ONNX PTQ guide
(https://nvidia.github.io/Model-Optimizer/guides/_onnx_quantization.html: ``calibration_data`` a dict keyed by input
name, ``calibration_method`` entropy or max, ``nodes_to_exclude`` regular expressions, ``high_precision_dtype``,
``disable_mha_qdq``); ONNX Runtime 1.30 CPU provider for the gate; TensorRT 11.5 "Working with quantized types"
(an explicitly quantised network runs INT8 where Q/DQ pairs are, the rest in the types of its tensors).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import onnx


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root: src/
sys.path.insert(0, str(Path(__file__).resolve().parent))  # export/: weights, trt, model_sources

import model_store
from trt.calibration import calibration_files, load_bgr
from trt.sources import pe as pe_source, single

from src.domain.image_geometry import letterbox_geometry


if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

MODEL = 'pe_crop_encoder_int8'
SOURCE_MODEL = 'pe_crop_encoder'  # the repository model whose weights and size it quantises
SIZE = 224
FILL = 128  # the engine's letterbox padding
COSINE_BAR = 0.999  # the PE rows' bar (trt/sources/pe.py: the FP16 plan is held to it)
GATE_PHOTOS = 8  # the last photos are the gate's, never the calibration's
#: Nodes (regular expressions, ``re.match`` from the start) kept FP32: the patch embedding, the pooling head and the
#: final projection, where one coarse rounding reaches every output channel.
EXCLUDE = (r'/model/conv1/.*', r'/model/attn_pool/.*', r'/model/MatMul$')

#: ``modelopt.onnx.quantization.quantize``, called with the keywords ``quantize_int8`` passes.
Quantize = Callable[..., object]


class GateError(RuntimeError):
    """The quantised graph is not quantised, or its embeddings are too far from the FP32 graph's."""


@dataclass(frozen=True)
class Report:
    """What the run measured; written beside the graph."""

    model: str
    calibration_photos: int
    calibration_crops: int
    gate_crops: int
    excluded: tuple[str, ...]
    min_cosine: float
    mean_cosine: float
    bar: float
    passed: bool


def crops_of(photo: np.ndarray) -> list[np.ndarray]:
    """The regions of one photo (``uint8`` BGR) the calibration sees: the whole photo, its centre half and its four
    quadrants, the sizes of object boxes in a crowded and in a sparse photo."""
    height, width = photo.shape[:2]
    hh, hw = height // 2, width // 2
    q_h, q_w = height // 4, width // 4
    return [
        photo,
        photo[q_h : q_h + hh, q_w : q_w + hw],
        photo[:hh, :hw],
        photo[:hh, hw:],
        photo[hh:, :hw],
        photo[hh:, hw:],
    ]


def letterboxed(region: np.ndarray, size: int = SIZE) -> np.ndarray:
    """``region`` (``uint8`` BGR) as the crop encoder's input: the whole region fitted to ``size`` x ``size`` keeping
    its aspect, centred on grey ``FILL``, as float32 ``[3, size, size]`` RGB through the model's ``(x - 0.5) / 0.5``."""
    import cv2

    height, width = region.shape[:2]
    box = letterbox_geometry(width, height, size)
    canvas = np.full((size, size, 3), FILL, np.uint8)
    shrinking = box.new_w < width or box.new_h < height
    resized = cv2.resize(
        region,
        (box.new_w, box.new_h),
        interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR,
    )
    canvas[box.top : box.top + box.new_h, box.left : box.left + box.new_w] = resized
    rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
    return ((rgb / np.float32(255.0)) - np.float32(0.5)) / np.float32(0.5)


def crop_array(photos: Sequence[np.ndarray], size: int = SIZE) -> np.ndarray:
    """Every region of every photo as one ``float32 [N, 3, size, size]`` array."""
    return np.stack([letterboxed(region, size) for photo in photos for region in crops_of(photo)])


def check_quantised(quantised: onnx.ModelProto) -> None:
    """Refuse a graph with no ``QuantizeLinear`` and a graph whose excluded ends were quantised.

    Raises:
        GateError: Nothing was quantised, or a ``MatMul``/``Conv``/``Gemm`` the exclusion names reads a dequantised
            weight.
    """
    import re

    nodes = list(quantised.graph.node)
    if not any(n.op_type == 'QuantizeLinear' for n in nodes):
        raise GateError('the graph holds no QuantizeLinear node: nothing was quantised')
    dequantised = {o for n in nodes if n.op_type == 'DequantizeLinear' for o in n.output}
    pattern = re.compile('|'.join(EXCLUDE))
    for node in nodes:
        if node.op_type in {'Conv', 'Gemm', 'MatMul'} and pattern.match(node.name):
            touched = [i for i in node.input if i in dequantised]
            if touched:
                raise GateError(
                    f'{node.name} ({node.op_type}) is excluded but reads quantised {touched}'
                )


def quantize_int8(
    onnx_in: Path,
    onnx_out: Path,
    calibration: np.ndarray,
    *,
    quantize: Quantize | None = None,
) -> Path:
    """Write the INT8 Q/DQ graph of the FP32 cut graph ``onnx_in`` to ``onnx_out``.

    ``quantize`` is ``modelopt.onnx.quantization.quantize`` (imported here: ModelOpt is in the export image only)
    unless a test passes a stand-in.

    Raises:
        GateError: The result holds no quantisation, or touched a node ``EXCLUDE`` keeps FP32.
    """
    if quantize is None:
        from modelopt.onnx.quantization import quantize as modelopt_quantize

        quantize = modelopt_quantize
    model = onnx.load(str(onnx_in))
    initializers = {i.name for i in model.graph.initializer}
    (input_name,) = [i.name for i in model.graph.input if i.name not in initializers]
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f'INT8 {MODEL}: {len(calibration)} calibration crops, excluding {list(EXCLUDE)}')
    quantize(
        str(onnx_in),
        quantize_mode='int8',
        calibration_data={input_name: calibration},
        nodes_to_exclude=list(EXCLUDE),
        output_path=str(onnx_out),
        high_precision_dtype='fp32',
        disable_mha_qdq=True,
    )
    check_quantised(onnx.load(str(onnx_out)))
    return onnx_out


def cosines(fp32_onnx: Path, int8_onnx: Path, crops: np.ndarray, batch: int = 8) -> np.ndarray:
    """Cosine of each crop's embedding row in the INT8 graph against the FP32 graph's (ONNX Runtime, CPU)."""
    out = []
    for start in range(0, len(crops), batch):
        feeds = {pe_source.INPUT: crops[start : start + batch]}
        (reference,) = single.run_cut(fp32_onnx, feeds).values()
        (quantised,) = single.run_cut(int8_onnx, feeds).values()
        a = reference.reshape(len(reference), -1).astype(np.float64)
        b = quantised.reshape(len(quantised), -1).astype(np.float64)
        out.append((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))
    return np.concatenate(out)


def gate(values: np.ndarray, bar: float = COSINE_BAR) -> Report:
    """The verdict on the per-crop cosines (a ``Report`` whose ``passed`` is whether every crop reaches ``bar``)."""
    if not len(values):
        raise GateError('the gate has no crop to compare')
    return Report(
        model=MODEL,
        calibration_photos=0,
        calibration_crops=0,
        gate_crops=len(values),
        excluded=EXCLUDE,
        min_cosine=float(values.min()),
        mean_cosine=float(values.mean()),
        bar=bar,
        passed=bool(values.min() >= bar),
    )


def run(
    cut_onnx: Path,
    out_dir: Path,
    photos: Sequence[np.ndarray],
    *,
    quantize: Quantize | None = None,
) -> Report:
    """Calibrate on all but the last ``GATE_PHOTOS`` photos, write the graph and check it on the rest."""
    if len(photos) <= GATE_PHOTOS:
        raise GateError(
            f'{len(photos)} photos: more than {GATE_PHOTOS} are needed (the gate keeps that many apart)'
        )
    fit, held = photos[:-GATE_PHOTOS], photos[-GATE_PHOTOS:]
    calibration = crop_array(fit)
    graph = quantize_int8(cut_onnx, out_dir / f'{MODEL}.onnx', calibration, quantize=quantize)
    verdict = gate(cosines(cut_onnx, graph, crop_array(held)))
    report = Report(
        **{**asdict(verdict), 'calibration_photos': len(fit), 'calibration_crops': len(calibration)}
    )
    (out_dir / 'report.json').write_text(
        json.dumps(asdict(report), indent=2) + '\n', encoding='utf-8'
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--models-dir', type=Path, default=Path('/app/models'))
    parser.add_argument('--source-dir', type=Path, default=model_store.SOURCE_DIR)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument(
        '--calibration-dir', type=Path, default=None, help='public photos (default: the pinned set)'
    )
    args = parser.parse_args(argv)
    from trt import build_engines
    from weights import common

    folder = args.models_dir / SOURCE_MODEL / '1'
    manifest = common.require_loadable(folder)
    checkpoint = build_engines.source_checkpoint(
        SOURCE_MODEL, folder, args.source_dir, manifest.source.sha256
    )
    args.out.mkdir(parents=True, exist_ok=True)
    prepared = pe_source.prepare(folder, checkpoint, args.out / 'work', [(SIZE, SIZE)])
    photos = load_bgr(calibration_files(args.calibration_dir))
    report = run(prepared.onnx_path, args.out, photos)
    logger.info(
        f'{MODEL}: min cosine {report.min_cosine:.5f}, bar {report.bar}, passed {report.passed}'
    )
    return 0 if report.passed else 1


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    sys.exit(main())
