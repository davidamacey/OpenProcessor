#!/usr/bin/env python3
"""Write the camera-RAW goldens of the frame engine: tiny DNG files and the pixels LibRaw develops from them.

    python3 scripts/codegen/frame_engine_raw_corpus.py --libraw-tarball LibRaw-0.22.3.tar.gz --work DIR [--check]

Output: ``engine/crates/frame_engine/tests/golden/raw/`` (``cases.json``, one ``*.dng`` per case and one
``*.rgb`` reference per case, interleaved 8-bit RGB). ``tests/golden_raw.rs`` decodes each DNG through
``frame_engine::host`` and requires the frame to equal the reference byte for byte.

Why it is built this way (plan 08, section 4.11):

* The DNG files are written here, by a TIFF/DNG writer of this script's own, so the encoder is not the
  decoder under test. They are 24 to 32 px wide and a few KB.
* The reference pixels come from an independent run of the same LibRaw version with the same parameters:
  LibRaw's own ``samples/dcraw_emu``, built from the release tarball and run with
  ``-w -o 1 -g 2.4 12.92 -q 3 -H 0`` (camera white balance, sRGB, the sRGB curve, AHD, clip highlights, 8 bit,
  auto-brightness on), the parameters of plan 08 section 3.2. An orientation case is run without ``-t``
  (LibRaw's own rotation from the file); the other cases run with ``-t 0`` (stored order); the half-size case
  adds ``-h``.
* The script refuses to write goldens when the tarball is not the pinned release: its SHA-256 must equal the one
  in ``engine/crates/libraw_sys/VERSION`` and its ``libraw_version.h`` must say 0.22.3.
* No rawpy: its wheel bundles an older LibRaw than the one the engine links.

``--check`` writes nothing and exits 1 when the committed files differ from what the script makes.
The tarball is untrusted download data: the script verifies its hash first and extracts under ``--work``.

Docs read: the LibRaw C API and data-structure pages (https://www.libraw.org/docs/API-C.html,
https://www.libraw.org/docs/API-datastruct.html: ``output_params`` fields and their dcraw keys) and the DNG
specification's tag list (Adobe DNG 1.6).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'engine' / 'crates' / 'frame_engine' / 'tests' / 'golden' / 'raw'
VERSION_FILE = ROOT / 'engine' / 'crates' / 'libraw_sys' / 'VERSION'
EXPECTED_VERSION = '0.22.3'

# dcraw_emu keys of plan 08 section 3.2; `-t` and `-h` are added per case.
DEVELOP = ['-w', '-o', '1', '-g', '2.4', '12.92', '-q', '3', '-H', '0']
DEFINES = ['LIBRAW_NODLL', 'USE_X3FTOOLS', 'USE_6BY9RPI']

WIDTH, HEIGHT = 32, 24
WHITE = 4095

BYTE, ASCII, SHORT, LONG, RATIONAL, SRATIONAL = 1, 2, 3, 4, 5, 10

# CFA colour codes of the DNG CFAPattern tag: 0 red, 1 green, 2 blue.
RGGB = (0, 1, 1, 2)
BGGR = (2, 1, 1, 0)


def _pixels(width: int, height: int, planes: int) -> list[int]:
    """A deterministic 12-bit picture: a smooth gradient with a small seeded noise, so demosaicing has work to do."""
    state = 0x2545F491
    values: list[int] = []
    for y in range(height):
        for x in range(width):
            for plane in range(planes):
                state = (state * 1103515245 + 12345) & 0x7FFFFFFF
                noise = (state >> 16) % 160
                base = 600 + (x * 83 + y * 131 + plane * 410) % 2600
                values.append(min(WHITE, base + noise))
    return values


def _entry(tag: int, kind: int, values: list[int] | bytes | str) -> tuple[int, int, int, bytes]:
    if isinstance(values, str):
        data = values.encode('ascii') + b'\0'
        return tag, kind, len(data), data
    if isinstance(values, bytes):
        return tag, kind, len(values), values
    fmt = {BYTE: 'B', SHORT: 'H', LONG: 'I', RATIONAL: 'I', SRATIONAL: 'i'}[kind]
    data = struct.pack(f'<{len(values)}{fmt}', *values)
    count = len(values) // 2 if kind in (RATIONAL, SRATIONAL) else len(values)
    return tag, kind, count, data


def _dng(
    *,
    width: int,
    height: int,
    orientation: int,
    cfa: tuple[int, int, int, int] | None,
    planes: int,
    model: str,
) -> bytes:
    """A little-endian DNG: header, IFD, the values that do not fit an entry, then the strip of 16-bit samples.

    The strip comes last, so a file cut short still has its IFD and opens, and the cut is found when it unpacks.
    """
    samples = _pixels(width, height, planes)
    strip = struct.pack(f'<{len(samples)}H', *samples)
    photometric = 32803 if cfa else 34892
    colours = 3 if cfa else planes

    def color_matrix() -> list[int]:
        # an identity-like XYZ -> camera matrix of one row per colour, as numerator/denominator pairs;
        # the colour step is LibRaw's own
        pairs: list[int] = []
        for row in range(colours):
            for col in range(3):
                pairs += [1 if row == col else 0, 1]
        return pairs

    entries = [
        _entry(254, LONG, [0]),
        _entry(256, SHORT, [width]),
        _entry(257, SHORT, [height]),
        _entry(258, SHORT, [16] * planes),
        _entry(259, SHORT, [1]),
        _entry(262, SHORT, [photometric]),
        _entry(271, ASCII, 'OpenProcessor'),
        _entry(272, ASCII, model),
        _entry(274, SHORT, [orientation]),
        _entry(277, SHORT, [planes]),
        _entry(278, SHORT, [height]),
        _entry(279, LONG, [len(strip)]),
        _entry(50706, BYTE, [1, 4, 0, 0]),
        _entry(50707, BYTE, [1, 1, 0, 0]),
        _entry(50708, ASCII, f'OpenProcessor {model}'),
        _entry(50717, LONG, [WHITE]),
        _entry(50721, SRATIONAL, color_matrix()),
        _entry(50728, RATIONAL, [1, 1] * colours),
        _entry(50778, SHORT, [21]),
    ]
    if cfa:
        entries += [_entry(33421, SHORT, [2, 2]), _entry(33422, BYTE, list(cfa))]
    entries.sort(key=lambda e: e[0])
    return _assemble(entries, strip)


def _assemble(
    entries: list[tuple[int, int, int, bytes]], strip: bytes, strip_offset: int | None = None
) -> bytes:
    """Lay out the file; the StripOffsets entry (273) is added here once the positions are known."""
    count = len(entries) + 1
    ifd_at = 8
    ifd_len = 2 + count * 12 + 4
    extra_at = ifd_at + ifd_len
    extra = b''
    # the strip's position depends on the size of the extra values, so size them first
    for _tag, _kind, _n, data in entries:
        if len(data) > 4:
            extra += data
    strip_at = extra_at + len(extra) if strip_offset is None else strip_offset
    full = [*entries, (273, LONG, 1, struct.pack('<I', strip_at))]
    full.sort(key=lambda e: e[0])
    ifd = struct.pack('<H', len(full))
    extra = b''
    for tag, kind, n, data in full:
        if len(data) <= 4:
            ifd += struct.pack('<HHI', tag, kind, n) + data + b'\0' * (4 - len(data))
        else:
            ifd += struct.pack('<HHII', tag, kind, n, extra_at + len(extra))
            extra += data
    ifd += b'\0\0\0\0'
    assert len(ifd) == ifd_len
    body = b'II*\0' + struct.pack('<I', ifd_at) + ifd + extra
    assert strip_offset is not None or len(body) == strip_at
    return body + strip


def _bad_offset(good: bytes) -> bytes:
    """The same file with its strip offset past the end of the file."""
    return _rewrite_offset(good, 0x00FFFFFF)


def _rewrite_offset(data: bytes, offset: int) -> bytes:
    count = struct.unpack_from('<H', data, 8)[0]
    out = bytearray(data)
    for index in range(count):
        at = 10 + index * 12
        if struct.unpack_from('<H', data, at)[0] == 273:
            struct.pack_into('<I', out, at + 8, offset)
            return bytes(out)
    raise AssertionError('no StripOffsets entry')


def _cases() -> list[dict]:
    """Every file, and how its reference is made."""
    # orientation 1 is stored order; the others use LibRaw's own rotation, which the engine must equal
    cases: list[dict] = [
        {
            'file': f'rggb_o{orientation}.dng',
            'bytes': _dng(
                width=WIDTH,
                height=HEIGHT,
                orientation=orientation,
                cfa=RGGB,
                planes=1,
                model='Test RGGB',
            ),
            'flip': 'stored' if orientation == 1 else 'file',
            'half': False,
        }
        for orientation in range(1, 9)
    ]
    cases.append(
        {
            'file': 'bggr_o1.dng',
            'bytes': _dng(
                width=WIDTH, height=HEIGHT, orientation=1, cfa=BGGR, planes=1, model='Test BGGR'
            ),
            'flip': 'stored',
            'half': False,
        }
    )
    cases.append(
        {
            'file': 'linear4_o1.dng',
            'bytes': _dng(
                width=WIDTH, height=HEIGHT, orientation=1, cfa=None, planes=4, model='Test Linear4'
            ),
            'flip': 'stored',
            'half': False,
        }
    )
    # the same RGGB file decoded at scale 1/2: LibRaw's half-size mode, a 2 x 2 superpixel with no demosaic
    cases.append(
        {
            'file': 'rggb_o1.dng',
            'bytes': None,
            'flip': 'stored',
            'half': True,
            'reference': 'rggb_o1_half.rgb',
        }
    )
    return cases


def _verify_tarball(path: Path) -> None:
    pinned = re.search(r'^sha256:\s+([0-9a-f]{64})\s*$', VERSION_FILE.read_text(), re.M)
    if pinned is None:
        raise SystemExit(f'{VERSION_FILE} carries no sha256 line')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != pinned.group(1):
        raise SystemExit(
            f'{path}: sha256 {digest} is not the pinned LibRaw {EXPECTED_VERSION} tarball'
        )


def _extract(tarball: Path, into: Path) -> Path:
    tree = into / 'LibRaw'
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    with tarfile.open(tarball) as archive:
        members = []
        for member in archive.getmembers():
            parts = Path(member.name).parts[1:]
            if (
                not parts
                or '..' in parts
                or member.name.startswith('/')
                or not (member.isfile() or member.isdir())
            ):
                continue
            member.name = str(Path(*parts))
            members.append(member)
        archive.extractall(tree, members=members, filter='data')
    header = (tree / 'libraw' / 'libraw_version.h').read_text()
    matches = [
        re.search(rf'define LIBRAW_{n}_VERSION\s+(\d+)', header)
        for n in ('MAJOR', 'MINOR', 'PATCH')
    ]
    version = '.'.join(m.group(1) for m in matches if m)
    if version != EXPECTED_VERSION:
        raise SystemExit(f'the tarball holds LibRaw {version}, the engine links {EXPECTED_VERSION}')
    return tree


def _build_reference_tool(tree: Path) -> Path:
    tool = tree / 'dcraw_emu'
    if tool.exists():
        return tool
    sources = sorted(p for p in (tree / 'src').rglob('*.cpp') if not p.name.endswith('_ph.cpp'))
    objects = tree / 'obj'
    objects.mkdir(exist_ok=True)
    flags = ['-O1', '-w', '-std=c++14', '-pthread', f'-I{tree}', *[f'-D{d}' for d in DEFINES]]

    def compile_one(source: Path) -> Path:
        obj = objects / (source.relative_to(tree).as_posix().replace('/', '_') + '.o')
        subprocess.run(  # nosec B603 B607  fixed argv, no shell; g++ from PATH
            ['g++', *flags, '-c', str(source), '-o', str(obj)], check=True
        )
        return obj

    sample = tree / 'samples' / 'dcraw_emu.cpp'
    with ThreadPoolExecutor(max_workers=6) as pool:
        objs = list(pool.map(compile_one, [*sources, sample]))
    subprocess.run(  # nosec B603 B607  fixed argv, no shell; g++ from PATH
        ['g++', '-pthread', *map(str, objs), '-o', str(tool), '-lm'], check=True
    )
    return tool


def _ppm_rgb(data: bytes) -> tuple[int, int, bytes]:
    match = re.match(rb'P6\s+(\d+)\s+(\d+)\s+255\s', data)
    if match is None:
        raise SystemExit('dcraw_emu did not write an 8-bit PPM')
    width, height = int(match.group(1)), int(match.group(2))
    pixels = data[match.end() :]
    if len(pixels) != width * height * 3:
        raise SystemExit('the PPM is the wrong length')
    return width, height, pixels


def _reference(tool: Path, dng: Path, case: dict, work: Path) -> tuple[int, int, bytes]:
    out = work / 'reference.ppm'
    args = [str(tool), *DEVELOP]
    if case['flip'] == 'stored':
        args += ['-t', '0']
    if case['half']:
        args.append('-h')
    subprocess.run(  # nosec B603  the tool this script built, paths made here, no shell
        [*args, '-Z', str(out), str(dng)], check=True, capture_output=True
    )
    return _ppm_rgb(out.read_bytes())


def build(tarball: Path, work: Path) -> dict[str, bytes]:
    """Every file of the corpus, by name."""
    _verify_tarball(tarball)
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    tool = _build_reference_tool(_extract(tarball, work))
    files: dict[str, bytes] = {}
    entries = []
    cases = _cases()
    by_name = {c['file']: c['bytes'] for c in cases if c['bytes']}
    for case in cases:
        name = case['file']
        data = case['bytes'] or by_name[name]
        dng = work / name
        dng.write_bytes(data)
        width, height, pixels = _reference(tool, dng, case, work)
        reference = case.get('reference', name.removesuffix('.dng') + '.rgb')
        if not case['half']:
            files[name] = data
        files[reference] = pixels
        entries.append(
            {
                'file': name,
                'reference': reference,
                'width': width,
                'height': height,
                'stored_order': case['flip'] == 'stored',
                'scale': [1, 2] if case['half'] else [1, 1],
            }
        )
    good = by_name['rggb_o1.dng']
    # cut inside the strip: the IFD is intact, so the file opens and the cut is met while unpacking
    files['truncated.dng'] = good[: len(good) - len(good) // 4]
    files['bad_offset.dng'] = _bad_offset(good)
    files['cases.json'] = (
        json.dumps(
            {
                'libraw': EXPECTED_VERSION,
                'generated_by': 'scripts/codegen/frame_engine_raw_corpus.py',
                'develop': 'dcraw_emu ' + ' '.join(DEVELOP),
                'cases': entries,
                'refused': [
                    {'file': 'truncated.dng', 'statuses': ['corrupt']},
                    {'file': 'bad_offset.dng', 'statuses': ['corrupt', 'decoder']},
                ],
            },
            indent=2,
        )
        + '\n'
    ).encode()
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--libraw-tarball', type=Path, required=True, help='the LibRaw 0.22.3 release tarball'
    )
    parser.add_argument(
        '--work', type=Path, required=True, help='an empty or scratch directory for the build'
    )
    parser.add_argument(
        '--check', action='store_true', help='write nothing; exit 1 when the files differ'
    )
    args = parser.parse_args(argv)
    files = build(args.libraw_tarball, args.work)
    if args.check:
        stale = sorted(
            n for n, d in files.items() if not (OUT / n).is_file() or (OUT / n).read_bytes() != d
        )
        extra = sorted(p.name for p in OUT.iterdir() if p.name not in files) if OUT.is_dir() else []
        if stale or extra:
            print(f'raw goldens differ: stale {stale}, unexpected {extra}', file=sys.stderr)
            return 1
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        old.unlink()
    for name, data in files.items():
        (OUT / name).write_bytes(data)
    print(f'wrote {len(files)} files to {OUT}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
