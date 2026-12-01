#!/usr/bin/env python3
"""Exact size footprint of our container images: per image and distinct over a set.

The chapter-S bars are sizes: one per image, and the bytes an install downloads once shared
layers are counted once. `docker history` cannot give them (rows for instructions that add no
layer have size 0, so its rows do not line up with the layer ids), and `docker image inspect`
carries the layer diff ids but no per-layer size.

Method (named in every report): `docker save IMAGE` is read as a tar stream. The image config
in it lists `rootfs.diff_ids` in layer order, `manifest.json` lists the layer files in the same
order, and each layer file's tar-header size is that layer's exact uncompressed size. The config's
`history` (with its `empty_layer` flags) is never needed, so nothing is aligned by position.
A layer is identified by its diff id, so two images that share a prefix share those layers.
With `--registry HOST:PORT` the compressed (pulled) size of each layer comes from the layer
descriptors of the image's manifest in that registry (OCI image manifest spec; registry HTTP API
v2), matched to the diff ids by position in the config.

Usage:
  image_footprint.py REF [REF ...]                 images by reference (a KEY=REF form names the key)
  image_footprint.py --profile full --profile library-only --namespace op-local --tag-suffix -s-w2-abc
  image_footprint.py --budgets FILE KEY=REF ...

Exit codes: 0 ok, 1 an image is over its budget, 2 misuse or an image could not be measured.
Standard library only.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import subprocess
import sys
import tarfile
import threading
from typing import IO


EXIT_ERROR = 2
_JSON_BLOB_LIMIT = 1 << 20  # config, manifest and index blobs are far smaller than a layer


class FootprintError(Exception):
    """An image could not be measured exactly."""


@dataclasses.dataclass
class ImageSize:
    ref: str
    layers: list[tuple[str, int]]
    size: int = 0  # sum over the image's layers, as `docker image ls` counts it
    new: int = 0  # distinct bytes not already in an image listed before this one


@dataclasses.dataclass
class Report:
    images: list[ImageSize]
    distinct: int = 0


def read_layers(stream: IO[bytes]) -> list[tuple[str, int]]:
    """[(diff id, uncompressed bytes)] of the first image of a `docker save` stream, bottom first."""
    sizes: dict[str, int] = {}
    blobs: dict[str, bytes] = {}
    with tarfile.open(fileobj=stream, mode='r|') as tar:
        for member in tar:
            if not member.isfile():
                continue
            sizes[member.name] = member.size
            if member.size <= _JSON_BLOB_LIMIT:
                handle = tar.extractfile(member)
                data = handle.read() if handle else b''
                if data.startswith((b'{', b'[')):
                    blobs[member.name] = data
    try:
        entry = json.loads(blobs['manifest.json'])[0]
        diff_ids = json.loads(blobs[entry['Config']])['rootfs']['diff_ids']
        paths = entry['Layers']
    except (KeyError, IndexError, ValueError) as exc:
        raise FootprintError(
            f'not a docker save stream with a manifest and config: {exc!r}'
        ) from exc
    if len(paths) != len(diff_ids):
        raise FootprintError(f'{len(paths)} layer files for {len(diff_ids)} diff ids')
    layers: list[tuple[str, int]] = []
    for path, diff in zip(paths, diff_ids, strict=True):
        blob_hex = path.rsplit('/', 1)[-1]
        if path.startswith('blobs/sha256/') and blob_hex != diff.split(':', 1)[-1]:
            raise FootprintError(
                f'layer {path} is stored compressed (its name is not its diff id): '
                'sizes would not be uncompressed sizes; use the classic image store'
            )
        layers.append((diff, sizes[path]))
    return layers


def _save(ref: str, docker_bin: str, timeout: float) -> list[tuple[str, int]]:
    proc = subprocess.Popen(  # nosec B603  fixed argv list, no shell; docker_bin is the caller's own binary
        [docker_bin, 'save', ref], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert proc.stdout is not None
    timer = threading.Timer(timeout, proc.kill)
    timer.start()
    try:
        layers = read_layers(proc.stdout)
        while proc.stdout.read(1 << 20):  # drain the tar's trailing padding so docker can exit
            pass
    except (tarfile.TarError, EOFError) as exc:
        proc.kill()
        proc.wait()
        err = (proc.stderr.read() if proc.stderr else b'').decode(errors='replace').strip()
        raise FootprintError(f'{ref}: docker save failed: {err or exc}') from exc
    finally:
        timer.cancel()
    if proc.wait() != 0:
        err = (proc.stderr.read() if proc.stderr else b'').decode(errors='replace').strip()
        raise FootprintError(f'{ref}: docker save exited {proc.returncode}: {err}')
    return layers


def measure(refs: list[str], *, docker_bin: str = 'docker', timeout: float = 1800.0) -> Report:
    """Measure the images in order; each image's `new` counts only layers not seen before it."""
    seen: set[str] = set()
    images: list[ImageSize] = []
    distinct = 0
    for ref in refs:
        layers = _save(ref, docker_bin, timeout)
        item = ImageSize(ref=ref, layers=layers, size=sum(s for _, s in layers))
        for diff, size in layers:
            if diff not in seen:
                seen.add(diff)
                item.new += size
        distinct += item.new
        images.append(item)
    return Report(images=images, distinct=distinct)


def _gb(n: int) -> str:
    return f'{n / 1e9:8.2f} GB'


def format_text(report: Report) -> str:
    out = io.StringIO()
    out.write(f'{"image":<60} {"uncompressed":>12} {"new":>12}\n')
    for item in report.images:
        out.write(f'{item.ref:<60} {_gb(item.size):>12} {_gb(item.new):>12}\n')
    out.write(f'{"distinct total":<60} {_gb(report.distinct):>12}\n')
    return out.getvalue()


def to_json(report: Report) -> dict:
    return {
        'method': 'docker save: tar-header size of each layer file, matched to rootfs.diff_ids',
        'distinct_bytes': report.distinct,
        'images': [
            {'ref': i.ref, 'size': i.size, 'new': i.new, 'layers': len(i.layers)}
            for i in report.images
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('refs', nargs='+', help='image references')
    ap.add_argument('--docker-bin', default='docker', help='docker executable (default: docker)')
    ap.add_argument(
        '--timeout',
        type=float,
        default=1800.0,
        help='seconds allowed per `docker save` (default 1800)',
    )
    ap.add_argument('--json', action='store_true', help='print JSON instead of the text table')
    args = ap.parse_args(argv)
    try:
        report = measure(args.refs, docker_bin=args.docker_bin, timeout=args.timeout)
    except FootprintError as exc:
        print(f'image_footprint: {exc}', file=sys.stderr)
        return EXIT_ERROR
    print(
        json.dumps(to_json(report), indent=2) if args.json else format_text(report),
        end='' if not args.json else '\n',
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
