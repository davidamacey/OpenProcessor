#!/usr/bin/env python3
"""
Identity text line reader: download, check, wrap and build for the frame engine.

The reader is ``cct-s-v2-global-model`` of ``fast-plate-ocr`` 1.1.0 (code MIT; the publisher does
not state the weights' training data, see ATTRIBUTION.md). The package's hub downloads the two
files below from the release ``arg-plates`` of ``ankandrew/cnn-ocr-lp`` (``fast_plate_ocr/inference/
hub.py``, ``BASE_URL``); this script fetches them the same way, pinned by SHA-256.

The graph reads a uint8 NHWC RGB batch ``input [N, 64, 128, 3]`` (the cast and scale are inside) and
answers ``plate [N, 10, 37]`` probabilities (softmax inside) and ``region [N, 66]``. The engine's
resampler writes uint8 CHW planes, so the build wraps the graph:

- ``x`` ``[B, 3, 64, 128]`` uint8 RGB planes, cast to float32 (TensorRT takes a uint8 network input
  only into a cast, not into the transpose) and transposed to NHWC in the graph; the values stay
  0 to 255 as the source graph's own cast and ``1/255`` scale expect;
- ``region`` removed (and what only it needed), ``plate`` replaced by ``indices`` (INT32 ``[B, 10]``,
  arg-max over the 37 classes, first maximum as ``numpy.argmax``) and ``scores`` (FP32 ``[B, 10]``,
  their probability), by ``ocr_graph.add_argmax_outputs``.

The script refuses a model config that differs from ``EXPECTED_CONFIG``, which a test keeps equal to
the constants of ``src/services/engine_inference.py`` the engine's plan carries.

Usage (in the ``model-export`` image):
    python export/export_identity_text_reader.py                  # download, check, build
    python export/export_identity_text_reader.py --skip-tensorrt  # download, check, wrap only
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import requests


# The release the package's hub downloads from (BASE_URL + "/arg-plates/<file>").
SOURCE_BASE = 'https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates'
SOURCE_FILES: dict[str, str] = {
    'cct_s_v2_global.onnx': '384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b',
    'cct_s_v2_global_plate_config.yaml': (
        '0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6'
    ),
}
ONNX_FILE = 'cct_s_v2_global.onnx'
CONFIG_FILE = 'cct_s_v2_global_plate_config.yaml'
DOWNLOAD_TIMEOUT_S = 120

MODEL_NAME = 'identity_text_reader'
INPUT_NAME = 'x'
SOURCE_INPUT_NAME = 'input'
SOURCE_PLATE_OUTPUT = 'plate'
SLOTS = 10
MAX_BATCH = 32
OPT_BATCH = 8
# What the engine's plan carries (``engine_inference.LINE_READER_*``); the model's own config must say
# the same, and the engine always writes RGB planes, so the colour mode and the stretch are fixed.
EXPECTED_CONFIG: dict[str, Any] = {
    'img_height': 64,
    'img_width': 128,
    'alphabet': '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_',
    'pad_char': '_',
    'max_plate_slots': SLOTS,
    'image_color_mode': 'rgb',
    'keep_aspect_ratio': False,
    'interpolation': 'linear',
}

_PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = _PROJECT_DIR / 'models'
WORK_DIR = (
    Path('/app/pytorch_models/identity_text')
    if Path('/app').exists()
    else _PROJECT_DIR / 'pytorch_models/identity_text'
)
PLAN_OUTPUT = MODELS_DIR / MODEL_NAME / '1/model.plan'


def check_config(config: dict[str, Any]) -> None:
    """Raise ``ValueError`` naming every key of ``EXPECTED_CONFIG`` the model's config differs in."""
    wrong = [
        f'{key}: model says {config.get(key)!r}, the engine plan says {want!r}'
        for key, want in EXPECTED_CONFIG.items()
        if config.get(key) != want
    ]
    if wrong:
        raise ValueError('the model config differs from the engine plan: ' + '; '.join(wrong))


def load_config(path: Path) -> dict[str, Any]:
    """The model's config as a mapping (``yaml.safe_load``)."""
    import yaml

    with path.open(encoding='utf-8') as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f'{path}: not a mapping')
    return loaded


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def download(work_dir: Path) -> None:
    """Fetch ``SOURCE_FILES`` into ``work_dir`` unless a file with the pinned digest is there.

    Raises:
        ValueError: a downloaded file does not have its pinned SHA-256 (it is not kept).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    for name, pinned in SOURCE_FILES.items():
        target = work_dir / name
        if target.exists() and sha256_of(target) == pinned:
            continue
        partial = target.with_suffix(target.suffix + '.part')
        with (
            requests.get(f'{SOURCE_BASE}/{name}', stream=True, timeout=DOWNLOAD_TIMEOUT_S) as r,
            partial.open('wb') as out,
        ):
            r.raise_for_status()
            for block in r.iter_content(1 << 20):
                out.write(block)
        if (got := sha256_of(partial)) != pinned:
            partial.unlink()
            raise ValueError(f'{name}: SHA-256 {got} is not the pinned {pinned}')
        partial.replace(target)


def _prune(graph: Any, keep: set[str]) -> None:
    """Drop the nodes and initialisers no tensor of ``keep`` (the graph's outputs) depends on."""
    needed = set(keep)
    kept = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            kept.append(node)
            needed.update(node.input)
    kept.reverse()
    graph.ClearField('node')
    graph.node.extend(kept)
    unused = [t for t in graph.initializer if t.name not in needed]
    for tensor in unused:
        graph.initializer.remove(tensor)


def wrap_graph(onnx_in: Path, onnx_out: Path) -> Path:
    """The engine's graph: planar uint8 ``x`` in, ``indices`` and ``scores`` out (see the module doc).

    Raises:
        ValueError: the graph is not the one this build was written for (input or output names,
            input type or shape).
    """
    import onnx
    from ocr_graph import add_argmax_outputs
    from onnx import TensorProto, helper

    model = onnx.load(str(onnx_in))
    graph = model.graph
    if [i.name for i in graph.input] != [SOURCE_INPUT_NAME]:
        raise ValueError(f'{onnx_in}: inputs {[i.name for i in graph.input]}')
    source = graph.input[0].type.tensor_type
    dims = [d.dim_value for d in source.shape.dim]
    height, width = EXPECTED_CONFIG['img_height'], EXPECTED_CONFIG['img_width']
    if source.elem_type != TensorProto.UINT8 or dims[1:] != [height, width, 3]:
        raise ValueError(f'{onnx_in}: input is not uint8 [N, {height}, {width}, 3]: {dims}')
    if SOURCE_PLATE_OUTPUT not in [o.name for o in graph.output]:
        raise ValueError(f'{onnx_in}: no output {SOURCE_PLATE_OUTPUT}')

    for out in [o for o in graph.output if o.name != SOURCE_PLATE_OUTPUT]:
        graph.output.remove(out)
    _prune(graph, {SOURCE_PLATE_OUTPUT})
    graph.input.remove(graph.input[0])
    graph.input.append(
        helper.make_tensor_value_info(INPUT_NAME, TensorProto.UINT8, ['batch', 3, height, width])
    )
    planes = f'{INPUT_NAME}__f32'
    nodes = [
        helper.make_node('Cast', [INPUT_NAME], [planes], to=TensorProto.FLOAT),
        helper.make_node('Transpose', [planes], [SOURCE_INPUT_NAME], perm=[0, 2, 3, 1]),
        *graph.node,
    ]
    graph.ClearField('node')
    graph.node.extend(nodes)
    wrapped = onnx_out.with_suffix('.plate.onnx')
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, str(wrapped))
    return add_argmax_outputs(wrapped, onnx_out)


def create_triton_config(model_dir: Path) -> Path:
    """Write ``model_dir/config.pbtxt`` (the file ``models/identity_text_reader`` tracks)."""
    height, width = EXPECTED_CONFIG['img_height'], EXPECTED_CONFIG['img_width']
    path = model_dir / 'config.pbtxt'
    path.write_text(
        f"""# Identity text line reader (TensorRT), the frame engine's build
#
# Input:
#   - {INPUT_NAME}: [B, 3, {height}, {width}] uint8 RGB planes, the picture stretched to the input;
#        cast to float32 first (TensorRT takes uint8 only into a cast), then transposed to NHWC and
#        scaled in the graph
#
# Output (the arg-max over the {len(EXPECTED_CONFIG['alphabet'])} classes of each of the {SLOTS} character slots runs in the graph):
#   - indices: [B, {SLOTS}] INT32, best class per slot (the pad class marks an empty slot)
#   - scores:  [B, {SLOTS}] FP32, its probability

name: "{MODEL_NAME}"
platform: "tensorrt_plan"
max_batch_size: {MAX_BATCH}

input [
  {{
    name: "{INPUT_NAME}"
    data_type: TYPE_UINT8
    dims: [ 3, {height}, {width} ]
  }}
]

output [
  {{
    name: "indices"
    data_type: TYPE_INT32
    dims: [ {SLOTS} ]
  }},
  {{
    name: "scores"
    data_type: TYPE_FP32
    dims: [ {SLOTS} ]
  }}
]

instance_group [
  {{
    count: 2
    kind: KIND_GPU
    gpus: [0]
  }}
]

# The engine sends one region per call: concurrent calls are merged into one batch.
dynamic_batching {{
  max_queue_delay_microseconds: 2000
}}
""",
        encoding='utf-8',
    )
    return path


def build_plan(onnx_path: Path, plan_path: Path) -> Path:
    """The TensorRT plan of ``onnx_path`` with a dynamic batch of 1 to ``MAX_BATCH``.

    Raises:
        RuntimeError: the ONNX parser or the builder failed.
    """
    import tensorrt as trt
    from trt_build_settings import workspace_bytes
    from trt_utils import atomic_write_plan, create_explicit_network

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = create_explicit_network(builder)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError('ONNX parse failed: ' + '; '.join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes(MODEL_NAME))
    shape = (EXPECTED_CONFIG['img_height'], EXPECTED_CONFIG['img_width'])
    profile = builder.create_optimization_profile()
    profile.set_shape(INPUT_NAME, (1, 3, *shape), (OPT_BATCH, 3, *shape), (MAX_BATCH, 3, *shape))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError('TensorRT engine build failed (see the log above)')
    return atomic_write_plan(bytes(serialized), plan_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=2)[1])
    parser.add_argument('--skip-tensorrt', action='store_true', help='stop after the wrapped ONNX')
    args = parser.parse_args(argv)
    try:
        download(WORK_DIR)
        check_config(load_config(WORK_DIR / CONFIG_FILE))
        wrapped = wrap_graph(WORK_DIR / ONNX_FILE, WORK_DIR / f'{MODEL_NAME}.onnx')
        print(f'wrapped graph: {wrapped}')
        if args.skip_tensorrt:
            return 0
        print(f'plan: {build_plan(wrapped, PLAN_OUTPUT)}')
        print(f'config: {create_triton_config(PLAN_OUTPUT.parent.parent)}')
    except (ValueError, RuntimeError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
