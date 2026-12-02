"""SCRFD ONNX steps: download, structure analysis, batch-dimension fix, validation and benchmark."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from hub_pins import ChecksumMismatchError, matches_any, verify_file
from scrfd_constants import ALL_OUTPUT_NAMES, DOWNLOAD_PINS, FPN_STRIDES, INPUT_SIZE, NUM_ANCHORS


if TYPE_CHECKING:
    from pathlib import Path


logger = logging.getLogger(__name__)


def download_onnx(output_path: Path, force: bool = False) -> bool:
    """Download the pinned SCRFD ONNX model from HuggingFace; a file that is not the pin is refused."""
    from urllib.error import HTTPError, URLError
    from urllib.request import urlretrieve

    if output_path.exists() and not force:
        if matches_any(output_path, DOWNLOAD_PINS):
            logger.info(f'ONNX already exists and is the pinned file: {output_path}')
            return True
        logger.info(f'Existing file is not the pinned SCRFD model: {output_path}, re-downloading')

    output_path.parent.mkdir(parents=True, exist_ok=True)

    for i, pin in enumerate(DOWNLOAD_PINS):
        logger.info(f'Downloading from source {i + 1}/{len(DOWNLOAD_PINS)}...')
        logger.info(f'  URL: {pin.url}')
        try:
            start = time.time()
            urlretrieve(pin.url, output_path)  # nosec B310  URL comes from the pinned DOWNLOAD_PINS list
            elapsed = time.time() - start
            size_mb = output_path.stat().st_size / (1024 * 1024)
            logger.info(f'  Downloaded: {size_mb:.1f} MB in {elapsed:.1f}s')
            verify_file(output_path, pin)
            return True
        except (URLError, HTTPError) as e:
            logger.warning(f'  Failed: {e}')
        except ChecksumMismatchError as e:
            logger.warning(f'  Refused: {e}')
            output_path.unlink(missing_ok=True)

    logger.error('Failed to download from all sources')
    return False


def analyze_onnx(onnx_path: Path) -> dict:
    """Analyze SCRFD ONNX model and return structure info."""
    import onnx

    logger.info(f'Analyzing ONNX: {onnx_path}')
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    logger.info(f'  Nodes: {len(model.graph.node)}, Opset: {model.opset_import[0].version}')

    info: dict[str, dict[str, Any]] = {'inputs': {}, 'outputs': {}}

    shape: list[int | str]  # a dim is its size, its symbolic name or -1
    for inp in model.graph.input:
        shape: list[int | str] = []
        for d in inp.type.tensor_type.shape.dim:
            if d.dim_value > 0:
                shape.append(d.dim_value)
            elif d.dim_param:
                shape.append(d.dim_param)
            else:
                shape.append(-1)
        info['inputs'][inp.name] = shape
        logger.info(f'  Input: {inp.name} {shape}')

    for out in model.graph.output:
        shape = []
        for d in out.type.tensor_type.shape.dim:
            if d.dim_value > 0:
                shape.append(d.dim_value)
            elif d.dim_param:
                shape.append(d.dim_param)
            else:
                shape.append(-1)
        info['outputs'][out.name] = shape
        logger.info(f'  Output: {out.name} {shape}')

    # Verify expected outputs
    output_names = set(info['outputs'].keys())
    expected = set(ALL_OUTPUT_NAMES)
    if expected.issubset(output_names):
        logger.info('  All 9 expected output tensors found')
    else:
        missing = expected - output_names
        logger.warning(f'  Missing outputs: {missing}')
        logger.info(f'  Available outputs: {output_names}')

    return info


def _rename_outputs_semantically(model: Any) -> dict[str, str]:
    """Rename the numeric output tensors to ``score_<stride>`` / ``bbox_<stride>`` / ``kps_<stride>``.

    Returns the ``old name -> new name`` map (also applied to the producing nodes).
    """
    score_outputs = []
    bbox_outputs = []
    kps_outputs = []

    for out in model.graph.output:
        dims = [d.dim_value for d in out.type.tensor_type.shape.dim]
        last_dim = dims[-1] if dims else 0
        if last_dim == 1:
            score_outputs.append(out)
        elif last_dim == 4:
            bbox_outputs.append(out)
        elif last_dim == 10:
            kps_outputs.append(out)

    rename_map = {}
    for outputs, prefix in [(score_outputs, 'score'), (bbox_outputs, 'bbox'), (kps_outputs, 'kps')]:
        outputs.sort(key=lambda o: o.type.tensor_type.shape.dim[0].dim_value, reverse=True)
        for out, stride in zip(outputs, FPN_STRIDES, strict=True):
            new_name = f'{prefix}_{stride}'
            if out.name != new_name:
                rename_map[out.name] = new_name
                logger.info(f'  Rename: {out.name} -> {new_name}')

    for node in model.graph.node:
        for i, output_name in enumerate(node.output):
            if output_name in rename_map:
                node.output[i] = rename_map[output_name]
    return rename_map


def _find_output_transposes(model: Any, rename_map: dict[str, str]) -> tuple[set[str], set[str]]:
    """Find the Transpose nodes (by output tensor name; protobuf wrappers have no stable ``id``) and Reshape shape initializers feeding the outputs."""
    producer = {}
    for node in model.graph.node:
        for o in node.output:
            producer[o] = node

    output_names = set()
    for out in model.graph.output:
        name = rename_map.get(out.name, out.name)
        output_names.add(name)

    # Find Transpose nodes that feed into output-connected Reshape nodes
    transpose_ids: set[str] = set()
    reshape_init_names = set()
    for out_name in output_names:
        node = producer.get(out_name)
        if not node:
            continue
        current = node
        for _ in range(3):
            if current.op_type == 'Reshape':
                reshape_init_names.add(current.input[1])
            if current.op_type == 'Transpose':
                transpose_ids.add(current.output[0])
                break
            if current.input:
                prev = producer.get(current.input[0])
                if prev:
                    current = prev
                else:
                    break
            else:
                break
    return transpose_ids, reshape_init_names


def _fix_transpose_perms(model: Any, transpose_ids: set[str]) -> None:
    """Transpose perm [2,3,0,1] -> [0,2,3,1] so the batch stays first."""
    fixed_transposes = 0
    for node in model.graph.node:
        if node.op_type == 'Transpose' and node.output[0] in transpose_ids:
            for attr in node.attribute:
                if attr.name == 'perm' and list(attr.ints) == [2, 3, 0, 1]:
                    attr.ints[:] = [0, 2, 3, 1]
                    fixed_transposes += 1
    logger.info(f'  Fixed {fixed_transposes} Transpose nodes: perm [2,3,0,1] -> [0,2,3,1]')


def _fix_reshape_shapes(model: Any, reshape_init_names: set[str]) -> None:
    """Reshape shape initializers [-1, D] -> [0, -1, D] so the batch is preserved."""
    fixed_reshapes = 0
    for init in model.graph.initializer:
        if init.name in reshape_init_names:
            old_shape = np.frombuffer(init.raw_data, dtype=np.int64)
            if len(old_shape) == 2 and old_shape[0] == -1:
                new_shape = np.array([0, -1, old_shape[1]], dtype=np.int64)
                init.raw_data = new_shape.tobytes()
                init.dims[:] = [len(new_shape)]
                fixed_reshapes += 1
                logger.info(f'  Reshape {init.name}: {old_shape} -> {new_shape}')
    logger.info(f'  Fixed {fixed_reshapes} Reshape initializers')


def _set_dynamic_batch_input(model: Any) -> None:
    """Replace the graph input with a ``['batch', 3, H, W]`` spec."""
    from onnx import TensorProto, helper

    input_tensor = model.graph.input[0]
    new_input = helper.make_tensor_value_info(
        input_tensor.name, TensorProto.FLOAT, ['batch', 3, INPUT_SIZE, INPUT_SIZE]
    )
    model.graph.input.remove(input_tensor)
    model.graph.input.insert(0, new_input)


def _set_batched_outputs(model: Any, rename_map: dict[str, str]) -> None:
    """Replace the output specs with ``[batch, N_anchors, D]`` shapes."""
    from onnx import TensorProto, helper

    fm_sizes = {s: INPUT_SIZE // s for s in FPN_STRIDES}
    n_anchors_map = {s: fm_sizes[s] * fm_sizes[s] * NUM_ANCHORS for s in FPN_STRIDES}
    last_dim_map = {'score': 1, 'bbox': 4, 'kps': 10}

    new_outputs = []
    for out in model.graph.output:
        name = rename_map.get(out.name, out.name)
        prefix = name.split('_')[0]
        stride = int(name.split('_')[1])
        n_anchors = n_anchors_map[stride]
        last_dim = last_dim_map[prefix]
        new_out = helper.make_tensor_value_info(
            name, TensorProto.FLOAT, ['batch', n_anchors, last_dim]
        )
        new_outputs.append(new_out)

    while len(model.graph.output) > 0:
        model.graph.output.pop()
    for new_out in new_outputs:
        model.graph.output.append(new_out)


def make_batch_dynamic(
    onnx_path: Path, output_path: Path | None = None, *, reuse: bool = False
) -> Path:
    """
    Fix SCRFD ONNX to support dynamic batch dimension with Triton batching.

    Standard InsightFace SCRFD ONNX has two issues preventing batch support:
    1. Transpose uses perm=[2,3,0,1] (puts spatial dims first, batch gets absorbed)
    2. Reshape uses [-1, D] (flattens batch into first dim)

    This function fixes both:
    1. Renames numeric output tensors to semantic names (score_8, bbox_16, etc.)
    2. Changes Transpose perm to [0,2,3,1] (keeps batch first: [B,H,W,C])
    3. Changes Reshape from [-1,D] to [0,-1,D] (preserves batch: [B,N_anchors,D])
    4. Sets dynamic batch dimension on input and output tensor specs

    Result: outputs go from [N_anchors, D] to [batch, N_anchors, D], enabling
    Triton's dynamic_batching scheduler.

    Args:
        onnx_path: Input ONNX path
        output_path: Output path (default: adds _batched suffix)
        reuse: Keep an output already written from the same input by the same recipe untouched
            (``onnx_cache``); the build script sets it for the file it keeps in the model cache.

    Returns:
        Path to batch-compatible ONNX model
    """
    if output_path is None:
        output_path = onnx_path.parent / f'{onnx_path.stem}_batched.onnx'
    if reuse:
        from onnx_cache import reuse_or_build

        return reuse_or_build(
            output_path,
            lambda: make_batch_dynamic(onnx_path, output_path),
            inputs=[onnx_path],
            params='scrfd make_batch_dynamic',
        )
    import onnx

    logger.info('Patching ONNX for batch support (rename + transpose + reshape)...')

    model = onnx.load(str(onnx_path))

    rename_map = _rename_outputs_semantically(model)
    transpose_ids, reshape_init_names = _find_output_transposes(model, rename_map)
    _fix_transpose_perms(model, transpose_ids)
    _fix_reshape_shapes(model, reshape_init_names)
    _set_dynamic_batch_input(model)
    _set_batched_outputs(model, rename_map)

    onnx.save(model, str(output_path))
    logger.info(f'  Batch-compatible model saved: {output_path}')

    return output_path


def check_onnx_inference(onnx_path: Path, batch_size: int = 1) -> bool:
    """Test SCRFD inference with ONNX Runtime."""
    logger.info(f'Testing ONNX inference (batch={batch_size})...')

    try:
        import onnxruntime as ort

        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session = ort.InferenceSession(str(onnx_path), providers=providers)
        active_provider = session.get_providers()[0]
        logger.info(f'  Provider: {active_provider}')

        # Input info
        input_info = session.get_inputs()[0]
        logger.info(f'  Input: {input_info.name} {input_info.shape}')

        # Create test input (normalized)
        test_input = np.random.randint(0, 256, (batch_size, 3, INPUT_SIZE, INPUT_SIZE))
        test_input = (test_input.astype(np.float32) - 127.5) / 128.0

        # Run inference
        start = time.time()
        outputs = session.run(None, {input_info.name: test_input})
        inference_time = (time.time() - start) * 1000

        logger.info(f'  Inference time: {inference_time:.2f}ms (batch={batch_size})')

        # Log output shapes
        output_names = [o.name for o in session.get_outputs()]
        for name, arr in zip(output_names, outputs, strict=False):
            logger.info(f'  Output {name}: shape={arr.shape}, dtype={arr.dtype}')

        # Verify 9 outputs for KPS model
        if len(outputs) == 9:
            logger.info('  9 output tensors confirmed (scores + boxes + landmarks)')
        elif len(outputs) == 6:
            logger.warning('  Only 6 outputs (no landmarks) - wrong model variant?')
        else:
            logger.warning(f'  Unexpected {len(outputs)} outputs')

        return True

    except Exception as e:
        logger.error(f'ONNX inference test failed: {e}')
        return False


def benchmark_onnx(onnx_path: Path, iterations: int = 100) -> None:
    """Benchmark SCRFD ONNX inference at various batch sizes."""
    import onnxruntime as ort

    logger.info(f'Benchmarking ONNX ({iterations} iterations per batch size)...')

    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = session.get_inputs()[0].name

    for batch_size in [1, 4, 8, 16, 32]:
        test_input = np.random.rand(batch_size, 3, INPUT_SIZE, INPUT_SIZE).astype(np.float32)
        test_input = (test_input - 0.5) * 2  # rough normalize

        # Warmup
        for _ in range(10):
            session.run(None, {input_name: test_input})

        # Benchmark
        latencies = []
        for _ in range(iterations):
            start = time.time()
            session.run(None, {input_name: test_input})
            latencies.append((time.time() - start) * 1000)

        mean_lat = np.mean(latencies)
        p95_lat = np.percentile(latencies, 95)
        per_img = mean_lat / batch_size
        fps = 1000 * batch_size / mean_lat

        logger.info(
            f'  Batch {batch_size:2d}: {mean_lat:.2f}ms total, '
            f'{per_img:.2f}ms/img, {fps:.0f} FPS (p95: {p95_lat:.2f}ms)'
        )
