"""Wrap any ONNX ReID network with the manifest the frame engine's ``reid`` family reads (plan 14, card TK6b).

    cd export && python -m weights.reid_onnx convert reid.onnx --out models/<name>/1 --name <name> \\
        --size 128 64 --mean 0.485 0.456 0.406 --std 0.229 0.224 0.225 --source-url URL

Run from ``export/`` with the repository root on ``PYTHONPATH`` (the export image sets it to ``/app``).

Unlike the other converters this one reads no weights: a dedicated ReID network is served by TensorRT from the
file itself, so the folder holds ``model.onnx`` (the given file, byte for byte) and a ``model.json`` of
architecture ``reid``. The manifest records what the engine and the frame engine need and cannot read from the
file alone: the input size (``[3, height, width]``), the normalisation the engine bakes in front of the network
(``(pixel / 255 - mean) / std`` per channel), and the width of the embedding, found by running the graph. The run is
the verification: ONNX Runtime on a batch of one and a batch of two must answer ``[batch, output_dim]`` of finite
numbers, and the graph must have one float input of three channels and one float output of rank 2. Anything else is
a ``ConversionError`` and nothing is written. The frame engine refuses a manifest that lacks a size or a width.

No weights are fetched and no recipe names one: which network to serve is the owner's decision (``02_sources.md``).

Docs read: ONNX 1.21 Python API (``onnx.load``, ``onnx.checker.check_model``, ``ModelProto.graph.input`` and
``initializer``), ONNX IR (a graph input that is also an initializer is a default, not a feed); ONNX Runtime 1.30
``InferenceSession`` (dynamic dimensions come back as names or ``None``).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx
import onnxruntime
from google.protobuf.message import DecodeError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.utils.http_download import sha256_file
from weights import common
from weights.common import ConversionError


MODEL_FILE = 'model.onnx'
MAX_OUTPUT_DIM = 4096  # the frame engine's bound (``reid::MAX_OUTPUT_DIM``)
_TOOLS = ('onnx', 'onnxruntime', 'numpy', 'pydantic')
_CONVERTER = 'reid_onnx'
_VERSION = '1'


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


class OnnxEntry(_Strict):
    name: Literal['model.onnx']
    sha256: str
    bytes: int = Field(ge=1)

    _check_sha = field_validator('sha256')(common._digest)


class ReidVerification(_Strict):
    passed: bool
    batches: list[int]
    finite: bool


class ReidManifest(_Strict):
    """``model.json`` of a ``reid`` folder; the frame engine reads ``architecture`` to the end of ``verification``."""

    schema_version: Literal[1] = 1
    name: str = Field(min_length=1)
    version: int = Field(ge=1)
    architecture: Literal['reid'] = 'reid'
    scale: Literal['onnx'] = 'onnx'
    input_shape: list[int] = Field(min_length=3, max_length=3)
    mean: list[float] = Field(min_length=3, max_length=3)
    std: list[float] = Field(min_length=3, max_length=3)
    output_dim: int = Field(ge=1, le=MAX_OUTPUT_DIM)
    onnx: OnnxEntry
    source: common.SourceEntry
    converter: common.ConverterEntry
    verification: ReidVerification


def _tool_versions() -> dict[str, str]:
    out = {}
    for name in _TOOLS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def _dim(value: Any) -> int | None:
    """A fixed dimension as an int; a symbolic or missing one as ``None``."""
    return value if isinstance(value, int) else None


def _read(path: Path) -> onnx.ModelProto:
    try:
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
    except (OSError, DecodeError, onnx.checker.ValidationError) as exc:
        raise ConversionError(f'{path}: not an ONNX graph the checker accepts: {exc}') from exc
    return model


def _check_arguments(
    name: str, size: tuple[int, int], mean: tuple[float, ...], std: tuple[float, ...]
) -> None:
    if not name:
        raise ConversionError('the model needs a name')
    if len(size) != 2 or min(size) < 1:
        raise ConversionError(f'size {size}: two positive sides (height, width) are needed')
    if len(mean) != 3 or not np.isfinite(mean).all():
        raise ConversionError(f'mean {mean}: three finite values are needed')
    if len(std) != 3 or not (np.isfinite(std).all() and min(std) > 0):
        raise ConversionError(f'std {std}: three finite positive values are needed')


def _input_of(model: onnx.ModelProto, size: tuple[int, int]) -> onnx.ValueInfoProto:
    fed = {i.name for i in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in fed]
    if len(inputs) != 1:
        raise ConversionError(f'the graph has {len(inputs)} inputs, one image is expected')
    tensor = inputs[0].type.tensor_type
    if tensor.elem_type != onnx.TensorProto.FLOAT:
        raise ConversionError(f'input {inputs[0].name}: not float32')
    dims = [_dim(d.dim_value) if d.HasField('dim_value') else None for d in tensor.shape.dim]
    if len(dims) != 4:
        raise ConversionError(
            f'input {inputs[0].name}: rank {len(dims)}, [batch, 3, h, w] is expected'
        )
    if dims[1] not in (None, 3):
        raise ConversionError(
            f'input {inputs[0].name}: {dims[1]} channels, three channels are expected'
        )
    for got, want, axis in ((dims[2], size[0], 'height'), (dims[3], size[1], 'width')):
        if got is not None and got != want:
            raise ConversionError(
                f'input {inputs[0].name}: the graph fixes the {axis} at {got}, size says {want}'
            )
    return inputs[0]


def _run(path: Path, size: tuple[int, int]) -> tuple[int, list[int]]:
    """The width of the embedding, found by running the file on batches of one and two."""
    try:
        session = onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    except Exception as exc:
        raise ConversionError(f'ONNX Runtime cannot open the graph: {exc}') from exc
    outputs = session.get_outputs()
    if len(outputs) != 1:
        raise ConversionError(f'the graph has {len(outputs)} outputs, one embedding is expected')
    feed = session.get_inputs()[0].name
    rng = np.random.default_rng(0)
    width: int | None = None
    batches = [1, 2]
    for batch in batches:
        x = rng.standard_normal((batch, 3, *size)).astype(np.float32)
        try:
            (y,) = session.run(None, {feed: x})
        except Exception as exc:
            raise ConversionError(
                f'the graph does not run at {size} with a batch of {batch}: {exc}'
            ) from exc
        if y.ndim != 2 or y.shape[0] != batch:
            raise ConversionError(
                f'the output has rank/shape {y.shape}, [batch, output_dim] is expected (rank 2)'
            )
        if not np.isfinite(y).all():
            raise ConversionError(f'the output holds a non-finite number at a batch of {batch}')
        if width not in (None, y.shape[1]):
            raise ConversionError(
                f'the output width changes with the batch: {width} and {y.shape[1]}'
            )
        width = int(y.shape[1])
    if width is None or not 1 <= width <= MAX_OUTPUT_DIM:
        raise ConversionError(f'output width {width}: not from 1 to {MAX_OUTPUT_DIM}')
    return width, batches


def convert(
    source: Path,
    out: Path,
    *,
    name: str,
    size: tuple[int, int],
    mean: tuple[float, ...],
    std: tuple[float, ...],
    url: str,
    version: int = 1,
) -> ReidManifest:
    """Write ``out/model.onnx`` and ``out/model.json`` for the ReID network ``source``.

    Raises:
        ConversionError: An argument or the graph does not fit; ``out`` is not created.
    """
    _check_arguments(name, size, mean, std)
    model = _read(source)
    _input_of(model, size)
    width, batches = _run(source, size)
    digest = sha256_file(source)
    try:
        manifest = ReidManifest(
            name=name,
            version=version,
            input_shape=[3, *size],
            mean=list(mean),
            std=list(std),
            output_dim=width,
            onnx=OnnxEntry(name=MODEL_FILE, sha256=digest, bytes=source.stat().st_size),
            source=common.SourceEntry(name=source.name, url=url, sha256=digest),
            converter=common.ConverterEntry(
                name=_CONVERTER, version=_VERSION, tools=_tool_versions()
            ),
            verification=ReidVerification(passed=True, batches=batches, finite=True),
        )
    except ValidationError as exc:
        raise ConversionError(f'the manifest is not valid: {exc}') from exc
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(dir=out.parent, prefix=f'.{out.name}-'))
    try:
        shutil.copyfile(source, scratch / MODEL_FILE)
        (scratch / common.MANIFEST_FILE).write_text(
            manifest.model_dump_json(indent=2) + '\n', encoding='utf-8'
        )
        scratch.replace(out)
    except BaseException:
        shutil.rmtree(scratch, ignore_errors=True)
        raise
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    conv = sub.add_parser('convert', help='wrap an ONNX ReID network with its manifest')
    conv.add_argument('source', type=Path, help='the ReID network (ONNX)')
    conv.add_argument('--out', required=True, type=Path)
    conv.add_argument('--name', required=True)
    conv.add_argument('--version', type=int, default=1)
    conv.add_argument('--size', required=True, type=int, nargs=2, metavar=('HEIGHT', 'WIDTH'))
    conv.add_argument('--mean', required=True, type=float, nargs=3)
    conv.add_argument('--std', required=True, type=float, nargs=3)
    conv.add_argument('--source-url', required=True, help='where the network is published')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        manifest = convert(
            args.source,
            args.out,
            name=args.name,
            size=(args.size[0], args.size[1]),
            mean=tuple(args.mean),
            std=tuple(args.std),
            url=args.source_url,
            version=args.version,
        )
    except ConversionError as exc:
        print(f'FAILED: {exc}', file=sys.stderr)
        return 1
    print(
        f'{manifest.name}: converted, {manifest.output_dim}-wide embeddings at {manifest.input_shape[1:]}'
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
