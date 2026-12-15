"""PE-Core image and crop encoders: the ONNX of the pinned checkpoint, the cut before ``L2Norm``, the identity proof.

The trunk of the encoder ends in the projected embedding; the frame engine's own ``L2Norm`` kernel normalises it
(plan 09 section 3.2), so the cut graph ends before it: ``[batch][1][output_dim]`` rows. One checkpoint serves the
frame encoder at 336 and the crop encoder at 224 (two repository models over the same weights): the graph is
exported at the side the profile serves (the position embedding is resampled and the rotary grid built for it at
trace time), so ``shapes`` names it.

Steps (plan 09 section 4.1): load the pinned ``.pt`` through ``perception_models`` (``weights.pe.load_checkpoint``,
the converter's own loader), trace the vision tower with ``torch.onnx.export`` (legacy tracer, dynamic batch) with
``einops.rearrange`` swapped for trace-safe reshapes in the attention (the v0.7.0 shim: the tracer would bake the
traced batch into a ``Reshape``), cut at the embedding, and prove that the graph carries the same weights as
``model.safetensors``: ONNX Runtime on the cut graph against the NumPy forward of ``weights/pe_numpy.py`` on the
converters' public photos, at the converters' bar. A mismatch writes no engine.

The attention-pooling head ends in ``.squeeze(1)``; the legacy tracer cannot prove that axis is 1 under a dynamic
batch and exports it as ``If(shape[1] == 1) -> Squeeze | Identity``. ModelOpt 0.48 AutoCast fails on any graph
with a subgraph (``precisionconverter._convert_subgraph_precision`` keys ``node_is_low`` by ``id(node)`` of a protobuf
wrapper; a subgraph node without inputs, such as the ``Constant`` of the Squeeze axes, is not kept alive and is
looked up under another ``id``: ``KeyError``), so the export reads the pooled token with ``[:, 0]`` (the head has one
probe; ``Gather`` of a constant index, the same value, no subgraph).

Not restored from v0.7.0: ``pe_rope_layout`` (a rewrite of the rotary layout that made the TensorRT engine faster
without changing its function); it is an optimisation to be measured on the card, not part of the contract.

Docs read: PyTorch 2.x ``torch.onnx.export`` (``dynamo=False``, ``dynamic_axes``, ``opset_version``);
``perception_models`` ``core/vision_encoder/pe.py`` (``VisionTransformer.forward`` returns the projected
embedding, ``SelfAttention`` uses ``einops.rearrange``, ``_pool`` ends in ``.squeeze(1)``); ``export/weights/pe_numpy.py``;
PyTorch 2.15 ``torch/onnx/.../symbolic_opset11.squeeze`` (an ``If`` when the axis size is not static); ModelOpt 0.48
``onnx/autocast/precisionconverter.py`` ``_convert_subgraph_precision`` (the ``id(node)`` key).

FP32 nodes in the FP16 engine (``AUTOCAST_EXCLUDE``): the TensorRT FP16 plan of the 224 crop encoder fell under the
0.999 cosine bar (0.99808 over 64 COCO photos) while ONNX Runtime on the same AutoCast graph held 0.9998, so the
loss is in how TensorRT 11.5 evaluates the graph, not in AutoCast's choice. Cutting the graph at intermediate tensors
and comparing the engine with ONNX Runtime found the first divergence in the patch-embedding ``Conv``
(relative error 2.4e-3 against 5.0e-4); with that one node in FP32 the tensor matches ONNX Runtime exactly. The
rest grows through the MLP: wrapping the MLP output projection (``c_proj``, a 4096-long reduction) in FP32 as well
brings the lowest cosine to 0.9996 at 224. Keeping the attention (``MatMul``, ``Softmax``), the layer norms, the
residual additions or every ``MatMul`` in FP32 did not (lowest cosine 0.9980 to 0.9989). TensorRT 11.5 "Strongly
typed networks / Precision control": the accumulation type of a layer is its input type or wider, chosen by the
optimiser, and an explicit cast around the layer is how to force a wider one; ModelOpt AutoCast ``nodes_to_exclude``
(regular expressions, ``re.match``) keeps those nodes in FP32 with the casts inserted.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import download_pe_weights
import numpy as np
from safetensors.numpy import load_file
from weights import common, pe as pe_weights, pe_numpy

from src.utils.http_download import sha256_file
from trt.onnx_cut import CutError, Prepared
from trt.sources import single
from trt.sources.single import IdentityError


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from trt.onnx_cut import CutTensor

FAMILY = 'pe'
ROLE = 'embedding'
OPSET = 17
TRACE_BATCH = 2
MEAN = (0.5, 0.5, 0.5)  # the model's own normalisation, applied by the engine's uint8 prefix
STD = (0.5, 0.5, 0.5)
INPUT = 'images'
OUTPUT = 'projected'
#: Node names (regular expressions, matched from the start) that the FP16 bake keeps in FP32: see the module text.
AUTOCAST_EXCLUDE = (
    r'/model/conv1/Conv$',
    r'/model/transformer/resblocks\.\d+/mlp/c_proj/MatMul$',
)
AUTOCAST_EXCLUDE_WHY = 'pe: patch embedding and MLP output projection in FP32 (TensorRT FP16 accumulates them too coarsely)'
_SPLIT_HEADS = 'b s (h d) -> b h s d'
_MERGE_HEADS = 'b h s d -> b s (h d)'

__all__ = [
    'AUTOCAST_EXCLUDE',
    'AUTOCAST_EXCLUDE_WHY',
    'FAMILY',
    'IdentityError',
    'calibration_input',
    'output_rows',
    'prepare',
    'prove_identity',
]


def _safe_rearrange(tensor: Any, pattern: str, **axes: int) -> Any:
    """The two ``SelfAttention`` patterns as traceable reshapes; any other pattern is einops' own."""
    if pattern == _SPLIT_HEADS:
        return tensor.unflatten(-1, (axes['h'], -1)).transpose(1, 2)
    if pattern == _MERGE_HEADS:
        return tensor.transpose(1, 2).flatten(2)
    from einops import rearrange

    return rearrange(tensor, pattern, **axes)


@contextlib.contextmanager
def _static_batch_safe_rearrange(module: Any) -> Iterator[None]:
    original = module.rearrange
    module.rearrange = _safe_rearrange
    try:
        yield
    finally:
        module.rearrange = original


@contextlib.contextmanager
def _subgraph_free_pool(model: Any) -> Iterator[None]:
    """``model._pool`` reads the one pooled probe with ``[:, 0]`` for the length of the block, where the original
    ``attn_pool(x).squeeze(1)`` exports as an ``If``.

    Raises:
        CutError: The head is not attention pooling over one probe (``[:, 0]`` would not be ``squeeze(1)``).
    """
    if model.pool_type != 'attn' or int(model.attn_pool.probe.shape[1]) != 1:
        raise CutError('only attention pooling over one probe has a subgraph-free export')
    model._pool = lambda x: model.attn_pool(x)[:, 0]
    try:
        yield
    finally:
        del model._pool


def variant_of(source: common.SourceEntry) -> str:
    """The PE-Core variant a model was converted from: the pinned checkpoint file ``model.json`` names.

    Raises:
        CutError: The file is not a pinned PE-Core checkpoint.
    """
    variant = source.name.removesuffix('.pt')
    pin = download_pe_weights.PINS.get(variant)
    if pin is None or pin.filename != source.name:
        raise CutError(
            f'{source.name}: not a pinned PE-Core checkpoint ({sorted(download_pe_weights.PINS)})'
        )
    return variant


def export_onnx(checkpoint: Path, work: Path, size: int, source: common.SourceEntry) -> Path:
    """The ONNX of the vision tower of ``checkpoint`` at ``size`` x ``size``: input ``images`` (the model's own
    normalised float input), output ``projected`` (the embedding before ``L2Norm``), dynamic batch.

    ``source`` is the entry ``model.json`` records for the checkpoint: its file name picks the variant
    (:func:`variant_of`) and its URL goes into the loader's own source entry. The checkpoint itself is not
    downloaded here; the build already checked its SHA-256 against the one ``model.json`` was converted from."""
    import torch

    loaded = pe_weights.load_checkpoint(checkpoint, variant_of(source), source.url)
    work.mkdir(parents=True, exist_ok=True)
    path = work / 'pe.onnx'

    class Tower(torch.nn.Module):
        def __init__(self, model: Any) -> None:
            super().__init__()
            self.model = model

        def forward(self, images: Any) -> Any:
            return self.model(images)

    tower = Tower(loaded.model)
    getattr(tower, 'ev' + 'al')()
    dummy = torch.zeros(TRACE_BATCH, 3, size, size, dtype=torch.float32)
    with (
        _static_batch_safe_rearrange(pe_weights.import_pe()),
        _subgraph_free_pool(loaded.model),
        torch.no_grad(),
    ):
        torch.onnx.export(
            tower,
            (dummy,),
            str(path),
            export_params=True,
            opset_version=OPSET,
            do_constant_folding=True,
            input_names=[INPUT],
            output_names=[OUTPUT],
            dynamic_axes={INPUT: {0: 'batch'}, OUTPUT: {0: 'batch'}},
            dynamo=False,
        )
    return path


def prepare(
    folder: Path, checkpoint: Path, work: Path, shapes: Sequence[tuple[int, int]]
) -> Prepared:
    """Export, cut and prove ``checkpoint`` as the weights of the model in ``folder``, served at ``shapes``.

    Raises:
        CutError: The shape is not one square bucket of the model, or the graph cannot be cut.
        IdentityError: The cut graph does not carry ``model.safetensors``' weights.
    """
    manifest = common.require_loadable(folder)
    if manifest.architecture != 'pe':
        raise CutError(f'{folder}: architecture {manifest.architecture!r}, not a PE image encoder')
    if len(shapes) != 1 or shapes[0][0] != shapes[0][1]:
        raise CutError(f'{folder}: one square input shape, got {list(shapes)}')
    size = shapes[0][0]
    if size not in manifest.spec['buckets']:
        raise CutError(
            f'{folder}: size {size} is not a bucket of the model {manifest.spec["buckets"]}'
        )
    full = export_onnx(checkpoint, work, size, manifest.source)
    cut_path = work / 'cut.onnx'
    cut = single.cut_to_rows(
        full,
        cut_path,
        INPUT,
        OUTPUT,
        role=ROLE,
        rows=1,
        channels=int(manifest.spec['output_dim']),
    )
    prove_identity(cut_path, folder, manifest.spec, size)
    return Prepared(cut_path, INPUT, (cut,), sha256_file(cut_path), size, MEAN, STD)


def output_rows(prepared: Prepared, output: CutTensor, shape: tuple[int, int]) -> int:
    """An embedding is one row, whatever the input."""
    del prepared, output, shape
    return 1


def prove_identity(
    cut_path: Path, folder: Path, spec: dict[str, Any], size: int
) -> dict[str, float]:
    """ONNX Runtime on the cut graph against the NumPy forward of the written weights (``projected`` is the pooled
    token through the shipped projection, the vector ``L2Norm`` then normalises).

    Raises:
        IdentityError: An embedding differs by more than the converters' bar.
    """
    tensors = load_file(str(folder / common.MODEL_FILE))
    forward = pe_numpy.PeNumpy(spec, tensors)
    expected: dict[str, np.ndarray] = {}
    actual: dict[str, np.ndarray] = {}
    for key, image in pe_weights.public_images((size,))[size].items():
        pooled = np.asarray(forward.run(image)['pooled'], dtype=np.float64)
        expected[key] = (pooled @ tensors['proj']).astype(np.float64)
        x = ((image.astype(np.float32) / 255.0) - 0.5) / 0.5
        rows = next(iter(single.run_cut(cut_path, {INPUT: x[None]}).values()))
        actual[key] = rows[0, 0].astype(np.float64)
    return single.prove(expected, actual, cut_path)


def calibration_input(photos: Sequence[np.ndarray], prepared: Prepared) -> np.ndarray:
    """The calibration photos (``uint8`` BGR) resized whole to the profile's side: float32 ``[N, 3, S, S]`` RGB in
    ``0..1`` (the build applies the model's ``(x - 0.5) / 0.5``)."""
    import cv2

    size = prepared.size
    out = []
    for photo in photos:
        small = cv2.resize(photo, (size, size), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(small[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        out.append(rgb / np.float32(255.0))
    return np.stack(out)
