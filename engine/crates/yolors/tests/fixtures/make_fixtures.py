#!/usr/bin/env python3
"""Writes the committed synthetic fixtures of the `yolors` crate: a tiny YOLO26 model, per-block cases
and decode goldens, all from Ultralytics' own modules with random weights (never real weights).

    .venv/bin/python make_fixtures.py [--out DIR]

Outputs, next to this script by default:

- ``tiny_detect/model.safetensors`` and ``model.json``: a YOLO26 detect model of scale ``t`` (width
  0.03125), 3 classes, written and verified by the P2.1 converter itself (``export/weights/yolo.py``
  ``convert`` then ``verify`` on two synthetic images): batch norm folded, the one-to-one head kept,
  tensor names the fused state dict's (``model.2.cv1.conv.weight``), and the manifest's ``spec``
  (the live graph attributes) as the converter writes it.
- ``tiny_detect/golden.safetensors``: the uint8 input ``small`` (2 x 3 x 64 x 64), the output of every
  layer for it (``small/layer.N``, NCHW float32), the head's raw boxes and class logits and the final
  ``[2, 84, 6]`` rows; ``big`` (1 x 3 x 160 x 160) with its heads and its ``[1, 300, 6]`` rows.
- ``tiny_detect_w8/model.safetensors`` and ``model.json`` (``--w8``): the same model at scale ``t`` = [0.33, 0.25,
  256], where every convolution reads a multiple of 8 channels; only the manifest and weights are committed (the
  FP16 tests compare against the crate's own FP32 path, not goldens).
- ``tiny_detect_wide_cls/`` (``--wide-cls``): a one-class YOLO26 detector whose class tower keeps the width of a
  20-class model, as a model trained from a wider checkpoint and then given one class does (its class convolutions
  are replaced, the tower in front of them is not): the width ``Detect.__init__`` would build for one class is
  8, the weights' is 20. Same converter, same goldens as ``tiny_detect``.
- ``blocks.safetensors`` and ``blocks.json``: one case per block type, weights ``<case>/<name>``, input
  ``<case>/@input`` and output ``<case>/@output``; ``blocks.json`` holds each case's constructor
  arguments.
- ``decode.safetensors``: raw heads and the rows the module's own ``Detect.postprocess`` returns.

Docs read: Ultralytics 8.4.220 ``nn/modules/{conv,block,head}.py``, ``nn/tasks.py`` ``parse_model`` and
``utils/torch_utils.py`` ``fuse_conv_and_bn``; safetensors 0.8.0 ``safetensors.torch.save_file``.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import ultralytics
import yaml
from safetensors.torch import save_file
from torch import nn
from ultralytics.nn.modules import C2PSA, C3, SPPF, Bottleneck, C2f, C3k2, Conv, Detect, DWConv
from ultralytics.nn.modules.block import Attention, C3k, PSABlock
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.tal import dist2bbox, make_anchors
from ultralytics.utils.torch_utils import fuse_conv_and_bn


if TYPE_CHECKING:
    from types import ModuleType


SEED = 20261208
NC = 3
SCALE = [0.5, 0.03125, 1024]
# `--w8`: every convolution input a multiple of 8 channels, which the tensor-core convolution needs.
SCALE_W8 = [0.33, 0.25, 256]
# `--wide-cls`: the class count the class tower is built for (its width is `max(first level, min(nc, 100))`).
NC_TOWER = 20


def randomise(module: nn.Module, gen: torch.Generator) -> None:
    """Random weights and batch-norm statistics, so no tensor is a trivial value."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            fan = m.weight[0].numel()
            m.weight.data = torch.randn(m.weight.shape, generator=gen) * (1.5 / fan) ** 0.5
            if m.bias is not None:
                m.bias.data = torch.randn(m.bias.shape, generator=gen) * 0.2
        elif isinstance(m, nn.BatchNorm2d):
            n = m.weight.shape
            m.weight.data = 0.7 + 0.6 * torch.rand(n, generator=gen)
            m.bias.data = torch.randn(n, generator=gen) * 0.2
            m.running_mean.data = torch.randn(n, generator=gen) * 0.2
            m.running_var.data = 0.5 + torch.rand(n, generator=gen)


def fuse(module: nn.Module) -> nn.Module:
    """What ``Model.fuse`` does to every ``Conv``: fold the batch norm into the convolution."""
    for m in module.modules():
        if isinstance(m, Conv) and hasattr(m, 'bn'):
            m.conv = fuse_conv_and_bn(m.conv, m.bn)
            delattr(m, 'bn')
            m.forward = m.forward_fuse
    return module.train(False)


def tensors_of(module: nn.Module, prefix: str = '') -> dict[str, torch.Tensor]:
    return {
        prefix + k: v.detach().clone().float().contiguous() for k, v in module.state_dict().items()
    }


def tiny_model(gen: torch.Generator, nc: int = NC) -> DetectionModel:
    """The unfused model (random weights, one-to-one head on), as a loaded checkpoint is."""
    path = Path(ultralytics.__file__).parent / 'cfg/models/26/yolo26.yaml'
    with path.open() as handle:
        cfg = yaml.safe_load(handle)
    cfg['scales']['t'] = SCALE
    cfg['scale'] = 't'
    cfg['nc'] = nc
    cfg['yaml_file'] = (
        'yolo26t.yaml'  # what `parse_model`'s loader records; the converter names the family from it
    )
    model = DetectionModel(copy.deepcopy(cfg), ch=3, nc=nc, verbose=False)
    model.names = {i: f'class_{i}' for i in range(nc)}
    randomise(model, gen)
    model.model[-1].end2end = True
    return model.train(False)


def one_class(model: DetectionModel, gen: torch.Generator) -> DetectionModel:
    """Gives a model built for ``NC_TOWER`` classes one class, the way a trained model changes its classes: only
    the last 1x1 convolution of each class branch (both heads) is replaced, so the tower in front of it keeps its
    width."""
    head = model.model[-1]
    for branches in (head.cv3, head.one2one_cv3):
        for seq in branches:
            old = seq[-1]
            seq[-1] = nn.Conv2d(old.in_channels, 1, 1)
    head.nc = 1
    head.no = 1 + head.reg_max * 4
    model.nc = 1
    model.names = {0: 'class_0'}
    randomise(model, gen)
    # A wide logit spread keeps the final rows' scores apart: with one class they would otherwise sit within a
    # thousandth of each other, which the converter's row comparison refuses.
    for branches in (head.cv3, head.one2one_cv3):
        for seq in branches:
            seq[-1].weight.data *= 2.0
    return model


def fused_copy(model: DetectionModel) -> DetectionModel:
    """What the golden outputs come from: the model after ``Model.fuse``."""
    fused = copy.deepcopy(model)
    fused.fuse()
    return fused


def golden_inputs() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(SEED + 1)
    return {
        'small': torch.randint(0, 256, (2, 3, 64, 64), generator=g, dtype=torch.uint8),
        'big': torch.randint(0, 256, (1, 3, 160, 160), generator=g, dtype=torch.uint8),
    }


def rows_of(model: DetectionModel, image: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(image.float() / 255.0)[0]


def run_model(model: DetectionModel, image: torch.Tensor) -> dict[str, torch.Tensor]:
    cuts: dict[str, torch.Tensor] = {}
    hooks = []
    for i, layer in enumerate(model.model[:-1]):
        hooks.append(
            layer.register_forward_hook(
                lambda _m, _i, out, i=i: cuts.__setitem__(f'layer.{i}', out.detach())
            )
        )
    x = image.float() / 255.0
    with torch.no_grad():
        y, preds = model(x)
    for h in hooks:
        h.remove()
    one = preds['one2one']
    cuts['rows'] = y
    cuts['head.boxes'] = one['boxes']
    cuts['head.logits'] = one['scores']
    return cuts


def write_model(out: Path, model: DetectionModel, fused: DetectionModel) -> None:
    """``model.json`` and ``model.safetensors`` from the P2.1 converter, goldens from the fused model."""
    out.mkdir(parents=True, exist_ok=True)
    images = golden_inputs()
    golden: dict[str, torch.Tensor] = {f'{n}/input': img.float() for n, img in images.items()}
    for name, image in images.items():
        for key, value in run_model(fused, image).items():
            if name == 'big' and key.startswith('layer.'):
                continue
            golden[f'{name}/{key}'] = value.float().contiguous()
    save_file(golden, str(out / 'golden.safetensors'))
    head = fused.model[-1]
    tensors = tensors_of(fused.model.train(False), 'model.')
    meta = {
        'architecture': 'yolo26',
        'scale': 't',
        'task': 'detect',
        'reg_max': head.reg_max,
        'end2end': True,
        'strides': [float(s) for s in head.stride],
        'nc': head.nc,
        'tensors': {k: list(v.shape) for k, v in tensors.items()},
        'layers': [type(m).__name__ for m in fused.model],
    }
    (out / 'meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    convert_and_verify(out, model, images['small'].shape[-1])


def converter() -> tuple[ModuleType, ModuleType, ModuleType]:
    """The P2.1 converter modules (``export/weights``), which import ``src.domain`` from the repo root."""
    root = Path(__file__).resolve().parents[5]
    for path in (root, root / 'export'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from weights import common, yolo, yolo_spec

    return common, yolo, yolo_spec


def convert_and_verify(out: Path, model: DetectionModel, imgsz: int) -> None:
    """Runs the converter's own ``convert`` and ``verify`` (structure, then its NumPy forward against
    this PyTorch model on two synthetic images) so ``model.json`` is the converter's manifest."""
    common, yolo, yolo_spec = converter()
    spec, tensors = yolo_spec.describe_model(model, imgsz)
    src = yolo.Loaded(
        spec=spec,
        tensors=tensors,
        class_names=yolo_spec.class_names(model),
        source=common.SourceEntry(
            name='synthetic fixture, random weights',
            url='https://example.invalid/none',
            sha256='0' * 64,
        ),
        imgsz=imgsz,
        scale=spec['scale'],
        family=spec['family'],
        task=yolo_spec.read_task(model).task,
        model=model,
    )
    yolo.convert(src, out, 'tiny_detect')
    inputs = golden_inputs()['small'].float().numpy() / 255.0
    images = {f'synthetic{i}': inputs[i : i + 1] for i in range(2)}
    yolo.verify(out, src, 'tiny_detect', 1, images)


def case(name, module, inputs, params, store, meta):
    module = fuse(module)
    store.update(tensors_of(module, f'{name}/'))
    with torch.no_grad():
        out = module(*inputs)
    store[f'{name}/@output'] = out.detach().float().contiguous()
    for i, x in enumerate(inputs):
        store[f'{name}/@input{i}' if len(inputs) > 1 else f'{name}/@input'] = x.float().contiguous()
    meta[name] = params


def blocks(gen: torch.Generator) -> tuple[dict[str, torch.Tensor], dict]:
    store: dict[str, torch.Tensor] = {}
    meta: dict = {}

    def build(module):
        randomise(module, gen)
        return module.train(False)

    def rnd(*shape):
        return torch.randn(*shape, generator=gen)

    case(
        'conv_s2',
        build(Conv(5, 12, 3, 2)),
        [rnd(2, 5, 9, 11)],
        {'kind': 'conv', 'k': 3, 's': 2, 'act': 'silu'},
        store,
        meta,
    )
    case(
        'conv_1x1_noact',
        build(Conv(6, 10, 1, 1, act=False)),
        [rnd(2, 6, 5, 7)],
        {'kind': 'conv', 'k': 1, 's': 1, 'act': 'none'},
        store,
        meta,
    )
    case(
        'dwconv',
        build(DWConv(8, 8, 3)),
        [rnd(2, 8, 6, 7)],
        {'kind': 'conv', 'k': 3, 's': 1, 'act': 'silu', 'groups': 8},
        store,
        meta,
    )
    case(
        'bottleneck_add',
        build(Bottleneck(8, 8, True)),
        [rnd(2, 8, 6, 6)],
        {'kind': 'bottleneck', 'add': True},
        store,
        meta,
    )
    case(
        'bottleneck_plain',
        build(Bottleneck(8, 12, True)),
        [rnd(2, 8, 6, 6)],
        {'kind': 'bottleneck', 'add': False},
        store,
        meta,
    )
    case(
        'c2f',
        build(C2f(8, 16, 2, True)),
        [rnd(2, 8, 7, 5)],
        {'kind': 'c2f', 'n': 2, 'c': 8},
        store,
        meta,
    )
    case(
        'c3k',
        build(C3k(8, 8, 2, True)),
        [rnd(2, 8, 6, 6)],
        {'kind': 'c3k', 'n': 2},
        store,
        meta,
    )
    case(
        'c3k2_bottleneck',
        build(C3k2(16, 16, 2, c3k=False, e=0.25)),
        [rnd(2, 16, 6, 6)],
        {'kind': 'c3k2', 'n': 2, 'mode': 'bottleneck'},
        store,
        meta,
    )
    case(
        'c3k2_c3k',
        build(C3k2(16, 16, 1, c3k=True)),
        [rnd(2, 16, 6, 6)],
        {'kind': 'c3k2', 'n': 1, 'mode': 'c3k'},
        store,
        meta,
    )
    case(
        'c3k2_attn',
        build(C3k2(16, 16, 1, c3k=True, e=0.5, attn=True)),
        [rnd(2, 16, 6, 6)],
        {'kind': 'c3k2', 'n': 1, 'mode': 'attn', 'heads': 1},
        store,
        meta,
    )
    case(
        'sppf_add',
        build(SPPF(16, 16, 5, 3, True)),
        [rnd(2, 16, 7, 6)],
        {'kind': 'sppf', 'add': True},
        store,
        meta,
    )
    case(
        'sppf_plain',
        build(SPPF(16, 24, 5, 3, False)),
        [rnd(2, 16, 7, 6)],
        {'kind': 'sppf', 'add': False},
        store,
        meta,
    )
    case(
        'attention_2heads',
        build(Attention(16, num_heads=2, attn_ratio=0.5)),
        [rnd(2, 16, 5, 6)],
        {'kind': 'attention', 'heads': 2},
        store,
        meta,
    )
    case(
        'psablock',
        build(PSABlock(16, attn_ratio=0.5, num_heads=2)),
        [rnd(2, 16, 5, 6)],
        {'kind': 'psablock', 'heads': 2},
        store,
        meta,
    )
    case(
        'c2psa',
        build(C2PSA(16, 16, 1)),
        [rnd(2, 16, 5, 6)],
        {'kind': 'c2psa', 'n': 1, 'heads': 1},
        store,
        meta,
    )
    return store, meta


def legacy_blocks() -> tuple[dict[str, torch.Tensor], dict]:
    """YOLOv8's `C2f` (the head's blocks carry no shortcut) and YOLOv5's `C3` and 6 x 6 stem, drawn from a generator
    of their own so the random values of the cases above and of the decode goldens stay what they were."""
    gen = torch.Generator().manual_seed(SEED + 7)
    store: dict[str, torch.Tensor] = {}
    meta: dict = {}

    def build(module):
        randomise(module, gen)
        return module.train(False)

    def rnd(*shape):
        return torch.randn(*shape, generator=gen)

    case(
        'c2f_noshortcut',
        build(C2f(8, 16, 2, False)),
        [rnd(2, 8, 7, 5)],
        {'kind': 'c2f', 'n': 2, 'c': 8, 'shortcut': False},
        store,
        meta,
    )
    case(
        'c3',
        build(C3(8, 16, 2, True)),
        [rnd(2, 8, 6, 6)],
        {'kind': 'c3', 'n': 2, 'shortcut': True},
        store,
        meta,
    )
    case(
        'c3_noshortcut',
        build(C3(8, 16, 1, False)),
        [rnd(2, 8, 6, 6)],
        {'kind': 'c3', 'n': 1, 'shortcut': False},
        store,
        meta,
    )
    case(
        'conv_6x6_s2',
        build(Conv(3, 12, 6, 2, 2)),
        [rnd(2, 3, 12, 14)],
        {'kind': 'conv', 'k': 6, 's': 2, 'act': 'silu'},
        store,
        meta,
    )
    return store, meta


def decode_cases(gen: torch.Generator) -> dict[str, torch.Tensor]:
    """Raw heads (distances and class probabilities) and the rows `Detect.postprocess` gives them."""
    out: dict[str, torch.Tensor] = {}
    for name, size, nc, ties in (
        ('a', (64, 64), 3, False),
        ('b', (160, 160), 3, False),
        ('ties', (128, 128), 5, True),
    ):
        h, w = size
        shapes = [(h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)]
        strides = [8.0, 16.0, 32.0]
        feats = [torch.zeros(2, 1, sh, sw) for sh, sw in shapes]
        anchors, stride_t = make_anchors(feats, strides, 0.5)
        total = anchors.shape[0]
        boxes = torch.rand(2, 4, total, generator=gen) * 3.0
        scores = torch.rand(2, nc, total, generator=gen)
        if ties:
            scores = (
                torch.round(scores * 8) / 8
            )  # many equal probabilities across anchors and classes
        det = Detect(nc=nc, reg_max=1, end2end=True, ch=(8, 8, 8))
        det.stride = torch.tensor(strides)
        dbox = dist2bbox(
            boxes, anchors.transpose(0, 1).unsqueeze(0), xywh=False, dim=1
        ) * stride_t.transpose(0, 1)
        y = torch.cat((dbox, scores), 1)
        rows = det.postprocess(y.permute(0, 2, 1))
        out[f'{name}/boxes'] = boxes.contiguous()
        out[f'{name}/scores'] = scores.contiguous()
        out[f'{name}/rows'] = rows.contiguous().float()
        out[f'{name}/levels'] = torch.tensor(
            [[float(sh), float(sw), s] for (sh, sw), s in zip(shapes, strides, strict=True)]
        )
    return out


def ranked_rows(
    boxes: np.ndarray, scores: np.ndarray, levels: np.ndarray, k: int = 300
) -> np.ndarray:
    """The rows of the end-to-end decode with ties to the lower index (ONNX TopK order), in numpy."""
    batch, nc, total = scores.shape
    result = []
    for n in range(batch):
        best = scores[n].max(axis=0)
        first = np.lexsort((np.arange(total), -best))[: min(k, total)]
        cand = scores[n][:, first].T.reshape(-1)
        second = np.lexsort((np.arange(cand.size), -cand))[: min(k, total)]
        rows = []
        for f in second:
            a = first[f // nc]
            sizes = [int(lv[0] * lv[1]) for lv in levels]
            offsets = [0, sizes[0], sizes[0] + sizes[1]]
            level = 2 if a >= offsets[2] else (1 if a >= offsets[1] else 0)
            local = a - offsets[level]
            x, y = local % int(levels[level][1]), local // int(levels[level][1])
            ax, ay = np.float32(x) + np.float32(0.5), np.float32(y) + np.float32(0.5)
            s = np.float32(levels[level][2])
            b = boxes[n][:, a]
            rows.append(
                [
                    (ax - b[0]) * s,
                    (ay - b[1]) * s,
                    (ax + b[2]) * s,
                    (ay + b[3]) * s,
                    cand[f],
                    float(f % nc),
                ]
            )
        result.append(rows)
    return np.array(result, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument(
        '--wide-cls',
        action='store_true',
        help='write only tiny_detect_wide_cls (one class, the class tower of a 20-class model)',
    )
    ap.add_argument(
        '--w8',
        action='store_true',
        help='write only tiny_detect_w8 (scale t = SCALE_W8: no convolution input narrower than 8 channels)',
    )
    args = ap.parse_args()
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    if args.w8:
        SCALE[:] = SCALE_W8
    if args.wide_cls:
        model = tiny_model(gen, NC_TOWER)
        write_model(
            args.out / 'tiny_detect_wide_cls', model := one_class(model, gen), fused_copy(model)
        )
        return
    model = tiny_model(gen)
    if args.w8:
        write_model(args.out / 'tiny_detect_w8', model, fused_copy(model))
        return
    write_model(args.out / 'tiny_detect', model, fused_copy(model))
    store, meta = blocks(gen)
    dec = decode_cases(gen)
    more_store, more_meta = legacy_blocks()
    store.update(more_store)
    meta.update(more_meta)
    save_file(store, str(args.out / 'blocks.safetensors'))
    (args.out / 'blocks.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    # The module's own topk agrees with the lower-index rule wherever the input has no ties.
    for name in ('a', 'b'):
        want = ranked_rows(
            dec[f'{name}/boxes'].numpy(),
            dec[f'{name}/scores'].numpy(),
            dec[f'{name}/levels'].numpy(),
        )
        got = dec[f'{name}/rows'].numpy()
        assert got.shape == want.shape, f'torch and numpy shapes differ on case {name}'
        assert np.array_equal(got, want), f'torch and numpy disagree on case {name}'
    dec['ties/rows'] = torch.from_numpy(
        ranked_rows(
            dec['ties/boxes'].numpy(), dec['ties/scores'].numpy(), dec['ties/levels'].numpy()
        )
    )
    save_file(dec, str(args.out / 'decode.safetensors'))


if __name__ == '__main__':
    main()
