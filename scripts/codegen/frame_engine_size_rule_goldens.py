"""The size rule of the frame engine, as an independent oracle, and the goldens it rewrites.

``engine/crates/frame_engine/tests/golden/jpeg_header.json`` and ``host/cases.json`` were written by the
Python engine's functions (deleted with it) and are otherwise frozen. What changed since is the size rule of
``docs/design/large_photo_decode_plan.md`` section 5, and only that: a baseline JPEG above the
frame cap is routed ``cpu_over_cap`` (it is decoded reduced on the host, no longer refused), and the
ceiling past which any JPEG is ``huge`` is 2^30 pixels or a side over 65,500.

This script re-derives the route of each ``jpeg_header.json`` case from the header fields the case
already holds, rewrites only ``route.kind`` and ``route.reason``, and adds the two ceiling cases.
For ``host/cases.json`` it rewrites only the ``status`` of the cases that say ``huge``: from the PNG
header's size, ``huge`` past the ceiling, and ``decoder`` under it (such a file holds a header and
no pixels, so the decoder refuses it once the size gates let it through). It reads the Rust code
nowhere: ``golden_jpeg_header.rs`` and ``golden_host.rs`` hold the engine to it.

  python scripts/codegen/frame_engine_size_rule_goldens.py          # rewrite the goldens
  python scripts/codegen/frame_engine_size_rule_goldens.py --check  # fail on any difference

``--check`` is run by ``tests/test_native_goldens.py``.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path


GOLDEN_DIR = (
    Path(__file__).resolve().parents[2] / 'engine' / 'crates' / 'frame_engine' / 'tests' / 'golden'
)
JPEG_HEADER = GOLDEN_DIR / 'jpeg_header.json'
HOST_DIR = GOLDEN_DIR / 'host'
HOST_CASES = HOST_DIR / 'cases.json'

#: libheif's default ``max_image_size_pixels`` (32768 squared); the ceiling for every container.
MAX_SOURCE_PIXELS = 1 << 30
#: libjpeg's ``JPEG_MAX_DIMENSION``: the longest side of a JPEG.
JPEG_MAX_SIDE = 65_500

GENERATED_BY = (
    'frozen; the size-rule fields (route kind and reason) are rewritten by '
    'scripts/codegen/frame_engine_size_rule_goldens.py'
)
#: The case the ceiling cases are copied from.
TEMPLATE = 'big_frame_over_the_limit'
#: name, width, height of the cases added past the ceiling.
CEILING_CASES = (
    ('frame_past_the_pixel_ceiling', 65_000, 20_000),
    ('frame_side_past_the_jpeg_ceiling', 65_501, 100),
)


def route_of(case: dict) -> tuple[str, str]:
    """``(kind, reason)`` of a case, from its header fields, its ``jpeg_end`` and its megapixel bounds."""
    h = case['header']
    w, ht = h['width'], h['height']
    mp = w * ht / 1e6
    # the first row whose condition holds, in the order the engine checks them
    rules = (
        (h['kind'] == 'corrupt', ('refused', 'corrupt')),
        (h['kind'] != 'jpeg', ('cpu', 'not_jpeg')),
        (h['lossless'] or h['precision'] != 8, ('cpu', 'precision')),
        (h['components'] not in (1, 3), ('cpu', 'components')),
        (h['progressive'], ('cpu', 'progressive')),
        (case['jpeg_end'] is None, ('cpu', 'truncated')),
        (w * ht > MAX_SOURCE_PIXELS or max(w, ht) > JPEG_MAX_SIDE, ('refused', 'huge')),
        (mp < case['min_megapixels'], ('cpu', 'small')),
        (mp > case['max_megapixels'], ('cpu', 'over_cap')),
    )
    return next((route for holds, route in rules if holds), ('gpu', ''))


def _ceiling_case(template: dict, name: str, width: int, height: int) -> dict:
    """A copy of the baseline template with the frame header's size patched (SOF0 at bytes 5..11)."""
    data = bytearray(base64.b64decode(template['data']))
    data[7:9] = height.to_bytes(2, 'big')
    data[9:11] = width.to_bytes(2, 'big')
    case: dict = json.loads(json.dumps(template))
    case['name'] = name
    case['data'] = base64.b64encode(bytes(data)).decode()
    for header in (case['header'], case['route']['header']):
        header['width'], header['height'] = width, height
    case['oriented_size'] = [width, height]
    return case


def regenerated(document: dict) -> dict:
    """The document with every route re-derived and the ceiling cases present."""
    cases = document['cases']
    present = {c['name'] for c in cases}
    template = next(c for c in cases if c['name'] == TEMPLATE)
    for name, width, height in CEILING_CASES:
        if name not in present:
            cases.append(_ceiling_case(template, name, width, height))
    for case in cases:
        case['route']['kind'], case['route']['reason'] = route_of(case)
    document['generated_by'] = GENERATED_BY
    return document


def png_pixels(path: Path) -> int:
    """Width times height from the IHDR chunk of a PNG file (bytes 16 to 24)."""
    ihdr = path.read_bytes()[16:24]
    return int.from_bytes(ihdr[:4], 'big') * int.from_bytes(ihdr[4:], 'big')


def regenerated_host(cases: list[dict]) -> list[dict]:
    """The host cases with the status of every ``huge`` case re-derived from its PNG header."""
    for case in cases:
        if case['status'] == 'huge':
            past = png_pixels(HOST_DIR / case['file']) > MAX_SOURCE_PIXELS
            case['status'] = 'huge' if past else 'decoder'
    return cases


def render_host(cases: list[dict]) -> str:
    """The host file's text: one-space indent, one trailing newline."""
    return json.dumps(cases, indent=1) + '\n'


def render(document: dict) -> str:
    """The file's text: compact, keys sorted, one trailing newline (how the file has always been written)."""
    return json.dumps(document, separators=(',', ':'), sort_keys=True) + '\n'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--check', action='store_true', help='fail on any difference, write nothing'
    )
    args = parser.parse_args(argv)
    wanted = {
        JPEG_HEADER: render(regenerated(json.loads(JPEG_HEADER.read_text()))),
        HOST_CASES: render_host(regenerated_host(json.loads(HOST_CASES.read_text()))),
    }
    stale = [path for path, text in wanted.items() if path.read_text() != text]
    if args.check:
        for path in stale:
            print(f'{path} differs from the size rule; run this script without --check')
        return 1 if stale else 0
    for path in stale:
        path.write_text(wanted[path])
    return 0


if __name__ == '__main__':
    sys.exit(main())
