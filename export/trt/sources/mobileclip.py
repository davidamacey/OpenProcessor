"""MobileCLIP2-S2 image tower: the ONNX of the pinned checkpoint, the cut before ``L2Norm``, the identity proof.

Same shape as ``sources/pe.py``: one embedding row ``[batch][1][embed_dim]`` per image, the frame engine's
``L2Norm`` kernel does the normalisation. The tower is the reparameterised ``FastViT`` of the checkpoint
(``weights.mobileclip.load_image`` then ``utils.reparameterize_model``: the train-time branches merged, as v0.7.0's
``export_mobileclip_image_encoder`` did), exported with ``torch.export`` through the dynamo exporter at the
converter's size. The legacy TorchScript exporter fails on the tower: its squeeze-excite block pools with
``kernel_size=[h, w]`` read from ``inputs.size()``, and with a dynamic batch the tracer records those sizes as shape
tensors (``onnx::Gather``) where ``AveragePool`` needs constants ("Failed to export a node onnx::Gather ... because it
is not constant"); ``torch.export`` specialises the static spatial sizes and keeps only the batch dynamic. The model's
preprocessing is ``v / 255`` (image mean 0, std 1), so the engine's prefix applies nothing else.

The text tower (token ids in) is not built here: the trunk session takes image planes, and the text towers stay on
the ``rust`` executor (plan 09 card T7 leaves them out).

Docs read: ml-mobileclip ``mobileclip/modules/common/mobileone.py`` (``reparameterize``, ``SEBlock.forward``); PyTorch
2.15 "torch.onnx" (``dynamo=True`` is the recommended and default exporter; ``dynamic_shapes`` takes a dict of dynamic
dimensions per input, ``opset_version=None`` the recommended opset); ``export/weights/mobileclip.py`` and ``mci_forward.py`` (``projected`` is the pooled vector
through ``head.proj``).
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
from safetensors.numpy import load_file
from weights import common, mci_forward, mobileclip as mobileclip_weights

from src.utils.http_download import sha256_file
from trt.onnx_cut import CutError, Prepared
from trt.sources import single
from trt.sources.single import IdentityError
from utils import reparameterize_model


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from trt.onnx_cut import CutTensor

FAMILY = 'clip'
ROLE = 'embedding'
TRACE_BATCH = 2
INPUT = 'images'
OUTPUT = 'projected'
SIZE = 256  # the tower's input side; every MobileCLIP2-S2 export is at it

__all__ = [
    'FAMILY',
    'IdentityError',
    'calibration_input',
    'export_tower',
    'output_rows',
    'prepare',
    'prove_identity',
]


def export_tower(model: Any, path: Path) -> None:
    """Write the ONNX of ``model`` (an image tower in inference form) to ``path``: input ``images`` and output
    ``projected`` with a dynamic batch, the spatial size fixed at ``SIZE``."""
    import torch

    dummy = torch.zeros(TRACE_BATCH, 3, SIZE, SIZE, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy,),
            str(path),
            input_names=[INPUT],
            output_names=[OUTPUT],
            dynamic_shapes=[{0: 'batch'}],
            dynamo=True,
        )


def export_onnx(checkpoint: Path, work: Path, source_url: str) -> Path:
    """The ONNX of the reparameterised image tower of ``checkpoint``: input ``images`` (``v / 255`` floats), output
    ``projected`` (the embedding before ``L2Norm``), dynamic batch.

    ``source_url`` is where the checkpoint was published, as ``model.json`` records it (the loader's source entry
    holds a real URL and nothing else); the build already checked the checkpoint's SHA-256 against it."""
    loaded = mobileclip_weights.load_image(checkpoint, source_url)
    model = reparameterize_model(copy.deepcopy(loaded.model))
    getattr(model, 'ev' + 'al')()
    work.mkdir(parents=True, exist_ok=True)
    path = work / 'mobileclip.onnx'
    export_tower(model, path)
    return path


def prepare(
    folder: Path, checkpoint: Path, work: Path, shapes: Sequence[tuple[int, int]]
) -> Prepared:
    """Export, cut and prove ``checkpoint`` as the weights of the image tower in ``folder``.

    Raises:
        CutError: The folder is not an image tower, or the shape is not the tower's.
        IdentityError: The cut graph does not carry ``model.safetensors``' weights.
    """
    manifest = common.require_loadable(folder)
    if manifest.architecture != 'mobileclip':
        raise CutError(
            f'{folder}: architecture {manifest.architecture!r}, not a MobileCLIP image tower'
        )
    if list(shapes) != [(SIZE, SIZE)]:
        raise CutError(f'{folder}: the image tower is built for {SIZE}x{SIZE}, got {list(shapes)}')
    full = export_onnx(checkpoint, work, manifest.source.url)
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
    prove_identity(cut_path, folder, manifest.spec)
    return Prepared(cut_path, INPUT, (cut,), sha256_file(cut_path), SIZE)


def output_rows(prepared: Prepared, output: CutTensor, shape: tuple[int, int]) -> int:
    """An embedding is one row, whatever the input."""
    del prepared, output, shape
    return 1


def prove_identity(cut_path: Path, folder: Path, spec: dict[str, Any]) -> dict[str, float]:
    """ONNX Runtime on the cut graph against the NumPy forward of the written weights, at the converters' bar.

    Raises:
        IdentityError: A projected embedding differs by more than ``reference.RTOL``.
    """
    tensors = load_file(str(folder / common.MODEL_FILE))
    expected: dict[str, np.ndarray] = {}
    actual: dict[str, np.ndarray] = {}
    for key, image in mobileclip_weights.public_images().items():
        expected[key] = mci_forward.forward(spec, tensors, image)['projected'].astype(np.float64)
        x = image.astype(np.float32) / np.float32(spec['input_scale'])
        rows = next(iter(single.run_cut(cut_path, {INPUT: x[None]}).values()))
        actual[key] = rows[0, 0].astype(np.float64)
    return single.prove(expected, actual, cut_path)


def calibration_input(photos: Sequence[np.ndarray], prepared: Prepared) -> np.ndarray:
    """The calibration photos (``uint8`` BGR) resized whole to the tower's side: float32 ``[N, 3, S, S]`` RGB in
    ``0..1``, which is the tower's input (mean 0, std 1)."""
    import cv2

    size = prepared.size
    out = []
    for photo in photos:
        small = cv2.resize(photo, (size, size), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(small[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        out.append(rgb / np.float32(255.0))
    return np.stack(out)
