"""An original YOLOv5 checkpoint (``.pt`` of github.com/ultralytics/yolov5) read without its code.

The repository's checkpoints pickle whole ``nn.Module`` objects whose classes live in the repository's
``models`` package (``models.yolo.Model``, ``models.common.Conv`` ...). A plain unpickle would import and run that
package, and Ultralytics' loader refuses them. This module reads them safely instead:

* ``torch.load(path, weights_only=True)`` under ``torch.serialization.safe_globals``: the restricted unpickler
  only builds the classes it is told are safe, calls nothing else and imports nothing (PyTorch
  "Serialization semantics", ``weights_only`` and ``add_safe_globals``, torch 2.15). A global outside the list is
  refused with an error that names it (the user's own fork may define modules this engine has no kernel for).
* The listed classes of ``models.common`` are *Ultralytics' own* classes of the same name and layout (``Conv``,
  ``Bottleneck``, ``C3``, ``SPPF``, ``SPP``, ``Focus``, ``Concat``), registered under the repository's dotted names;
  ``models.yolo.Detect`` and ``models.yolo.Model`` are the two small classes below. No class of the checkpoint's
  repository is vendored or executed: the unpickler sets their saved state and nothing runs.

The head is the anchor-based ``Detect`` of the repository (``models/yolo.py``, v7.0): per level a 1x1 convolution to
``na * (5 + nc)`` channels, then ``sigmoid``, ``xy = (2 s + grid - 0.5) * stride``, ``wh = (2 s) ** 2 * anchor`` and the
class score ``objectness * class``. ``Focus`` (v5.0 and older) is written as the equivalent 6 x 6 stride 2 convolution
and ``SPP(5, 9, 13)`` as ``SPPF`` (three chained 5 x 5 pools are the 5, 9 and 13 pools), both exact up to rounding and
checked by the converter's numeric comparison against the source model.

Docs read: PyTorch 2.15 ``torch.load`` (``weights_only``), ``torch.serialization.add_safe_globals`` and
``safe_globals``; yolov5 v7.0 ``models/yolo.py`` (``Detect``, ``DetectionModel``, ``parse_model``),
``models/common.py``, ``utils/general.py`` (``non_max_suppression``).
"""

from __future__ import annotations

import importlib
import pickle  # nosec B403 - only the exception class; nothing is unpickled here
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn
from torch.serialization import safe_globals
from ultralytics.nn.modules import C3, SPP, SPPF, Bottleneck, Concat, Conv, Focus

from src.domain.model_families import MAX_DET, NMS_CONF, NMS_IOU
from weights import yolo_spec
from weights.common import ConversionError


if TYPE_CHECKING:
    from pathlib import Path

Desc = dict[str, Any]
Tensors = dict[str, np.ndarray]

FAMILY = 'yolov5'
FAMILY_V5 = 'yolov5-v5'  # `models/yolov5s.yaml` of v5.0: the `Focus` stem, `SPP`, repeats 3/9/9
FAMILY_P6 = 'yolov5-p6'  # `yolov5s6.yaml`: a fourth level at stride 64 (four anchor sets)
HEAD = 'DetectV5'
_MODEL_NAMES = ('models.yolo.Model', 'models.yolo.DetectionModel')
# the scales of the yaml's `depth_multiple` and `width_multiple` (yolov5 v7.0 models/yolov5{n,s,m,l,x}.yaml)
_MULTIPLES = {
    (0.33, 0.25): 'n',
    (0.33, 0.5): 's',
    (0.67, 0.75): 'm',
    (1.0, 1.0): 'l',
    (1.33, 1.25): 'x',
}


class _Detect(nn.Module):
    """``models.yolo.Detect``: only the saved state is used, plus the inference forward (v7.0 ``Detect.forward``)
    for the converter's reference run."""

    nc: Any
    nl: Any
    na: Any
    no: Any
    m: Any
    stride: Any
    anchors: Any

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """``[B, A, 5 + nc]``: ``x, y, w, h`` in input pixels, objectness and class probabilities, anchors
        ordered level, anchor, row, column (``Detect.forward`` in inference mode)."""
        z = []
        for i in range(self.nl):
            y = self.m[i](x[i])
            bs, _, ny, nx = y.shape
            y = y.view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous().sigmoid()
            gy, gx = torch.meshgrid(
                torch.arange(ny, dtype=y.dtype), torch.arange(nx, dtype=y.dtype), indexing='ij'
            )
            grid = torch.stack((gx, gy), 2).expand(1, self.na, ny, nx, 2) - 0.5
            stride = self.stride[i]
            anchor_grid = (self.anchors[i] * stride).view(1, self.na, 1, 1, 2).expand_as(grid)
            xy = (y[..., 0:2] * 2 + grid) * stride
            wh = (y[..., 2:4] * 2) ** 2 * anchor_grid
            z.append(torch.cat((xy, wh, y[..., 4:]), 4).view(bs, -1, self.no))
        return torch.cat(z, 1)


class _Model(nn.Module):
    """``models.yolo.Model``: the layers run in order, each reading the layers its ``f`` names."""

    model: Any
    yaml: Any
    names: Any

    def forward(self, x: torch.Tensor, record: dict[str, np.ndarray] | None = None) -> torch.Tensor:
        outs: dict[int, Any] = {}
        value: Any = x
        for m in self.model:
            if m.f != -1:
                value = (
                    outs[m.f]
                    if isinstance(m.f, int)
                    else [value if j == -1 else outs[j] for j in m.f]
                )
            value = m(value)
            outs[m.i] = value
            if record is not None and not isinstance(m, _Detect):
                record[f'model.{m.i}'] = value.detach().numpy()
        return torch.as_tensor(value)


def _allowed() -> list[Any]:
    """The classes the unpickler may build: the repository's dotted names bound to the classes that stand for
    them, and the ``torch.nn`` modules those classes are made of."""
    named = {
        'models.common.Conv': Conv,
        'models.common.Bottleneck': Bottleneck,
        'models.common.C3': C3,
        'models.common.SPPF': SPPF,
        'models.common.SPP': SPP,
        'models.common.Focus': Focus,
        'models.common.Concat': Concat,
        'models.yolo.Detect': _Detect,
        **dict.fromkeys(_MODEL_NAMES, _Model),
    }
    torch_nn = (
        nn.SiLU,
        nn.BatchNorm2d,
        nn.Conv2d,
        nn.MaxPool2d,
        nn.Upsample,
        nn.Sequential,
        nn.ModuleList,
        nn.Identity,
    )
    # The trainer of v5.0 saves `best_fitness` as a NumPy array: the pieces that rebuild one (a float64 array;
    # the legacy `numpy.core` and the NumPy 2 `numpy._core` name of the rebuild function) and nothing else of NumPy.
    rebuild = importlib.import_module('numpy._core.multiarray')._reconstruct
    arrays = [
        (np.ndarray, 'numpy.ndarray'),
        (np.dtype, 'numpy.dtype'),
        (type(np.dtype('f8')), 'numpy.dtypes.Float64DType'),
        (rebuild, 'numpy.core.multiarray._reconstruct'),
        (rebuild, 'numpy._core.multiarray._reconstruct'),
    ]
    return [*((cls, name) for name, cls in named.items()), *torch_nn, *arrays]


def load_checkpoint(path: Path) -> tuple[Any, dict[str, Any]]:
    """``(model, opt)``: the FP32 model of ``ckpt['ema'] or ckpt['model']`` and the training options it records.

    Raises:
        ConversionError: the file is not a restricted-loadable YOLOv5 checkpoint; a global outside the list is
            named in the message.
    """
    try:
        with safe_globals(_allowed()):
            ckpt = torch.load(path, map_location='cpu', weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, AttributeError, KeyError) as exc:
        raise ConversionError(
            f'{path.name}: not a YOLOv5 checkpoint the restricted load can read: {exc}'
        ) from exc
    model = (ckpt.get('ema') or ckpt.get('model')) if isinstance(ckpt, dict) else None
    if not isinstance(model, _Model):
        raise ConversionError(f'{path.name}: the checkpoint holds no YOLOv5 model')
    opt = ckpt.get('opt') if isinstance(ckpt.get('opt'), dict) else {}
    return model.float().train(False), opt


def image_size(opt: dict[str, Any], levels: int = 3) -> int:
    """The square training size the options record (``imgsz`` is an int or a list), else the repository's default
    for the family: 640, or 1280 for a P6 model (four levels), which the README trains and tests at 1280."""
    size = opt.get('imgsz', 1280 if levels == 4 else 640)
    size = size[0] if isinstance(size, (list, tuple)) else size
    return int(size)


def class_names(model: Any) -> list[str]:
    names = model.names
    ordered = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
    if isinstance(names, dict) and sorted(names) != list(range(len(names))):
        raise ConversionError('class ids are not 0..n-1')
    return [str(n) for n in ordered]


def scale_of(model: Any) -> str:
    key = (
        round(float(model.yaml.get('depth_multiple', 0)), 2),
        round(float(model.yaml.get('width_multiple', 0)), 2),
    )
    scale = _MULTIPLES.get(key)
    if scale is None:
        raise ConversionError(
            f'depth and width multiples {key} are none of the YOLOv5 scales {sorted(_MULTIPLES.values())}'
        )
    return scale


def _focus(m: Any, path: str, tensors: Tensors) -> Desc:
    """``Focus`` (space to depth, then ``Conv`` k): the 6 x 6 stride 2 convolution with the weights of the
    ``Conv`` placed at ``W[:, c, 2 ky + dy, 2 kx + dx] = w[:, (dy + 2 dx) * c_in + c, ky, kx]``."""
    conv = m.conv
    if conv.conv.stride != (1, 1) or conv.conv.kernel_size != (3, 3) or conv.conv.padding != (1, 1):
        raise ConversionError(f'{path}: only the Focus with a 3 x 3 convolution is converted')
    _, attrs, _ = yolo_spec._conv_block(conv, path, tensors)
    w = tensors[f'{path}.conv.weight']
    c_out, c4, _, _ = w.shape
    c_in = c4 // 4
    big = np.zeros((c_out, c_in, 6, 6), dtype=np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            block = dy + 2 * dx
            big[:, :, dy::2, dx::2] = w[:, block * c_in : (block + 1) * c_in]
    tensors[f'{path}.conv.weight'] = big
    attrs.update(c1=c_in, k=[6, 6], s=[2, 2], p=[2, 2])
    return {'type': 'Conv', 'attrs': attrs}


def _spp(m: Any, path: str, tensors: Tensors) -> Desc:
    sizes = [p.kernel_size for p in m.m]
    if sizes != [5, 9, 13] or any(p.stride != 1 for p in m.m):
        raise ConversionError(f'{path}: only SPP with pools 5, 9 and 13 is converted, got {sizes}')
    return {
        'type': 'SPPF',
        'attrs': {'k': 5, 'n': 3, 'add': False},
        'children': {
            n: yolo_spec.describe_module(getattr(m, n), f'{path}.{n}', tensors)
            for n in ('cv1', 'cv2')
        },
    }


def _head(m: Any, path: str, tensors: Tensors) -> Desc:
    """The anchor head: ``nl`` 1x1 convolutions and the anchors in input pixels (``anchors * stride``)."""
    nl, na, no = int(m.nl), int(m.na), int(m.no)
    anchors = (m.anchors.float() * m.stride.float().view(-1, 1, 1)).detach().numpy()
    if anchors.shape != (nl, na, 2) or len(m.m) != nl:
        raise ConversionError(
            f'{path}: the anchors or the output convolutions disagree with nl and na'
        )
    tensors[f'{path}.anchors'] = anchors.astype(np.float32)
    return {
        'type': HEAD,
        'attrs': {
            'nc': int(m.nc),
            'nl': nl,
            'na': na,
            'no': no,
            'strides': [int(s) for s in m.stride.tolist()],
        },
        'children': {
            'm': {
                'type': 'ModuleList',
                'attrs': {},
                'children': {
                    str(i): yolo_spec.describe_module(c, f'{path}.m.{i}', tensors)
                    for i, c in enumerate(m.m)
                },
            }
        },
    }


def describe(model: Any, imgsz: int) -> tuple[Desc, Tensors]:
    """``(spec, tensors)`` of the model in the form every other family has (``yolo_spec.describe_model``)."""
    tensors: Tensors = {}
    layers: list[Desc] = []
    last = len(model.model) - 1
    for index, m in enumerate(model.model):
        if m.i != index:
            raise ConversionError(f'layer {index} reports index {m.i}')
        path = f'model.{index}'
        if index == last:
            if not isinstance(m, _Detect):
                raise ConversionError(f'{path}: the last layer is {type(m).__name__}, not Detect')
            desc = _head(m, path, tensors)
        elif isinstance(m, Focus):
            desc = _focus(m, path, tensors)
        elif isinstance(m, SPP):
            desc = _spp(m, path, tensors)
        else:
            desc = yolo_spec.describe_module(m, path, tensors)
        layers.append({'index': index, 'from': m.f, **desc})
    levels = len(layers[-1]['from'])
    if levels not in (3, 4):
        raise ConversionError(
            f'the head reads {levels} levels; the engine takes three or four (P6)'
        )
    focus = isinstance(model.model[0], Focus)
    if focus and levels == 4:
        raise ConversionError(
            'a Focus stem over four levels is no graph of the repository (v5.0 has no P6 model)'
        )
    spec: Desc = {
        'family': FAMILY_P6 if levels == 4 else FAMILY_V5 if focus else FAMILY,
        'scale': scale_of(model),
        'input': {'size': [imgsz, imgsz], 'channels': int(model.yaml.get('ch', 3))},
        'postprocess': {
            'kind': 'nms',
            'max_det': MAX_DET,
            'conf': NMS_CONF,
            'iou': NMS_IOU,
            'agnostic': True,
        },
        'layers': layers,
    }
    return spec, tensors


def served_rows(pred: torch.Tensor) -> np.ndarray:
    """``[B, MAX_DET, 6]`` rows ``x1 y1 x2 y2 score class`` as the product serves them: the repository's
    ``non_max_suppression`` (candidates by objectness, score ``objectness * class``, the best class per box, a
    floor of ``NMS_CONF``) with class-agnostic ``torchvision.ops.nms`` at ``NMS_IOU``."""
    import torchvision

    out = pred.new_zeros((pred.shape[0], MAX_DET, 6)).numpy()
    for b, image in enumerate(pred):
        x = image[image[:, 4] > NMS_CONF]
        if not len(x):
            continue
        x = x.clone()
        x[:, 5:] *= x[:, 4:5]
        box = torch.cat((x[:, :2] - x[:, 2:4] / 2, x[:, :2] + x[:, 2:4] / 2), 1)
        conf, cls = x[:, 5:].max(1)
        keep = conf > NMS_CONF
        box, conf, cls = box[keep], conf[keep], cls[keep]
        kept = torchvision.ops.nms(box, conf, NMS_IOU)[:MAX_DET]
        rows = torch.cat((box[kept], conf[kept, None], cls[kept, None].float()), 1)
        out[b, : len(rows)] = rows.numpy()
    return out


def reference(model: Any, x: np.ndarray) -> dict[str, np.ndarray]:
    """The source model's cut points for ``x`` (``[1, 3, H, W]`` in 0..1, of the model's float type): ``model.<i>`` per layer, the
    decoded boxes ``head.boxes`` (``[B, A, 4]`` xyxy pixels), the scores ``head.scores`` (``[B, A, nc]``,
    objectness times class) and ``output``."""
    record: dict[str, np.ndarray] = {}
    with torch.no_grad():
        pred = model(torch.from_numpy(x), record)
    xywh, obj, cls = pred[..., :4], pred[..., 4:5], pred[..., 5:]
    boxes = torch.cat((xywh[..., :2] - xywh[..., 2:] / 2, xywh[..., :2] + xywh[..., 2:] / 2), -1)
    record['head.boxes'] = boxes.numpy()
    record['head.scores'] = (obj * cls).numpy()
    record['output'] = served_rows(pred)
    return record
