"""The ONNX side of the YOLO converter: weights out of an Ultralytics ONNX export, and module cut points.

An Ultralytics ONNX export folds batch norm and names its convolution initializers after the fused module
path (``model.2.cv1.conv.weight``), so the tensors of a published ONNX asset are read by those names and held
to the shapes the architecture defines. ``cut_points`` finds, per backbone and neck layer, the one graph
tensor that leaves ``/model.<i>/``; ONNX Runtime run with them as extra outputs gives the per-module oracle of
the parity ladder (plan section 7), and the same tensors check the NumPy forward when the source is an ONNX.

Docs read: ONNX IR (initializers, node names), onnx 1.21 Python API ``onnx.load``, ``numpy_helper.to_array``;
Ultralytics 8.4.220 export metadata (``names``, ``imgsz``, ``end2end``, ``description``).
"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx import numpy_helper
from onnx.external_data_helper import uses_external_data

from weights.common import ConversionError


if TYPE_CHECKING:
    from pathlib import Path


_WEIGHT_PREFIX = 'model.'
_HINT = re.compile(r'YOLO(v?)(\d+)([nsmlx])(u?)\b')


def load_onnx(path: Path) -> onnx.ModelProto:
    """The graph of ``path``, refused when any initializer keeps its bytes in another file.

    ``numpy_helper.to_array`` resolves an external location against the working folder and
    ``onnxruntime`` against the folder of the file, so an upload could name any file it can reach;
    ``onnx.external_data_helper.uses_external_data`` (https://onnx.ai/onnx/api/external_data_helper.html)
    finds such a tensor before any tensor is read.
    """
    try:
        model = onnx.load(str(path), load_external_data=False)
    except (OSError, DecodeError) as exc:
        raise ConversionError(f'{path}: not a readable ONNX file: {exc}') from exc
    for init in model.graph.initializer:
        if uses_external_data(init):
            raise ConversionError(
                f'{path}: the tensor {init.name!r} keeps its weights in an external data file; '
                'export the model with the weights inside the file'
            )
    return model


def metadata(model: onnx.ModelProto) -> dict[str, str]:
    return {p.key: p.value for p in model.metadata_props}


def require_task(meta: dict[str, str], wanted: str) -> None:
    """The export's ``task`` entry must be present and equal ``wanted``; anything else is refused."""
    task = meta.get('task')
    if task != wanted:
        raise ConversionError(f'the ONNX metadata task is {task!r}, only {wanted!r} is converted')


def class_names(meta: dict[str, str]) -> list[str]:
    """The export's ``names`` entry (a Python dict literal ``{0: 'person'}``) as an ordered list."""
    try:
        names = ast.literal_eval(meta['names'])
    except (KeyError, ValueError, SyntaxError) as exc:
        raise ConversionError('the ONNX metadata has no readable class names') from exc
    if not isinstance(names, dict) or sorted(names) != list(range(len(names))):
        raise ConversionError('the ONNX class ids are not 0..n-1')
    return [str(names[i]) for i in range(len(names))]


def image_size(meta: dict[str, str]) -> int:
    try:
        size = ast.literal_eval(meta['imgsz'])
    except (KeyError, ValueError, SyntaxError) as exc:
        raise ConversionError('the ONNX metadata has no readable imgsz') from exc
    if not (isinstance(size, list) and len(size) == 2 and size[0] == size[1]):
        raise ConversionError(f'imgsz {size!r}: only square inputs are supported')
    return int(size[0])


def family_hint(meta: dict[str, str]) -> tuple[str, str] | None:
    """``('yolo26', 'n')`` from the metadata description, or ``None``."""
    match = _HINT.search(meta.get('description', ''))
    if match is None:
        return None
    v, digits, scale, u = match.groups()
    return (f'yolo{v}{digits}{u}', scale)


def _wrapped(model: onnx.ModelProto) -> bool:
    """True for the embedded-NMS export, where Ultralytics' ``NMSModel`` holds the network as ``model``
    (nodes ``/model/model.<i>/...``, initializers ``model.model.<i>...``)."""
    return any(i.name.startswith('model.model.') for i in model.graph.initializer)


def weight_tensors(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    """The ``model.*`` initializers as FP32 arrays; any other precision is refused."""
    out: dict[str, np.ndarray] = {}
    wrapper = len(_WEIGHT_PREFIX) if _wrapped(model) else 0
    for init in model.graph.initializer:
        if not init.name.startswith(_WEIGHT_PREFIX):
            continue
        name = init.name[wrapper:]
        array = numpy_helper.to_array(init)
        if array.dtype != np.float32:
            raise ConversionError(f'{init.name}: {array.dtype}, the converter reads FP32 exports')
        if name.endswith('.dfl.conv.weight'):  # the fixed integral ramp: checked, then not stored
            if not np.array_equal(array.reshape(-1), np.arange(array.size, dtype=np.float32)):
                raise ConversionError(f'{init.name}: the DFL weights are not the ramp 0..reg_max-1')
            continue
        out[name] = array
    return out


def cut_points(model: onnx.ModelProto, layers: int) -> dict[str, str]:
    """``{'model.<i>': tensor name}`` for ``i < layers``: the single tensor produced by a node under
    ``/model.<i>/`` and consumed outside it. Anything but exactly one is refused."""
    producers: dict[str, str] = {}
    for node in model.graph.node:
        if (
            node.op_type == 'Constant'
        ):  # a shared constant is not a module output, wherever it is named
            continue
        for out in node.output:
            producers[out] = node.name
    consumers: dict[str, list[str]] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node.name)
    graph_outputs = {o.name for o in model.graph.output}
    base = '/model' if _wrapped(model) else ''
    cuts: dict[str, str] = {}
    for i in range(layers):
        prefix = f'{base}/model.{i}/'
        found = sorted(
            t
            for t, producer in producers.items()
            if producer.startswith(prefix)
            and (t in graph_outputs or any(not c.startswith(prefix) for c in consumers.get(t, [])))
        )
        if len(found) != 1:
            raise ConversionError(
                f'layer {i}: {len(found)} tensors leave {prefix}, expected one: {found}'
            )
        cuts[f'model.{i}'] = found[0]
    return cuts


def head_tensor(model: onnx.ModelProto, head: int) -> str | None:
    """The head's pre-selection tensor ``[B, 4 + nc, anchors]`` (boxes in pixels, then class scores): the output
    of the ``Concat`` that joins the head's own ``Sigmoid`` to the boxes, wherever the graph goes on from there
    (top-k, NMS) or whether it is the graph output itself (a non-end2end export). ``None`` when the graph does
    not have that shape, for instance after it was rewritten."""
    prefix = f'{"/model" if _wrapped(model) else ""}/model.{head}/'
    sigmoid = next((n for n in model.graph.node if n.name == f'{prefix}Sigmoid'), None)
    if sigmoid is None:
        return None
    joined = [
        n
        for n in model.graph.node
        if n.op_type == 'Concat' and n.name.startswith(prefix) and sigmoid.output[0] in n.input
    ]
    return joined[0].output[0] if len(joined) == 1 else None


def selects_rows(model: onnx.ModelProto) -> bool:
    """True when the graph picks rows out of the head (top-k or NMS): its output is then the served rows, not
    the raw head."""
    return any(n.op_type in ('TopK', 'NonMaxSuppression') for n in model.graph.node)


def layers_before_head(model: onnx.ModelProto) -> int:
    """The index of the head: the highest ``/model.<i>/`` among the node names."""
    found = [
        int(m.group(1))
        for n in model.graph.node
        if (m := re.match(r'(?:/model)?/model\.(\d+)/', n.name))
    ]
    if not found:
        raise ConversionError('no /model.<i>/ nodes: not an Ultralytics export')
    return max(found)
