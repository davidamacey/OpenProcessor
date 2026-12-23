#!/usr/bin/env python3
"""Compare the iOS screen sweep's pictures with the reference pictures, or write the references.

``phone/ios/scripts/screens.sh`` and ``test.sh`` leave one PNG per screen, state, text size and orientation in
``$OP_RESULTS_DIR/screens/<device>/`` together with ``simulator.json`` (the device and runtime that took them);
``scripts/dev/mac_build.sh`` copies that folder back to the Linux host, where this script runs (the Mac needs nothing
installed). The references are not in git (about 62 MB of PNGs with the Android ones): they are a test input, the folder
named by ``$OP_PHONE_REFS_IOS`` (``--references-root``) holding ``<device>/`` with the same file names and
``reference.json`` naming the one device and runtime they were taken on. Only their checksums are committed
(``phone/ios/screens/reference.sha256``, ``sha256sum`` format); the script checks the whole folder against that list
before it compares anything and fails closed when the variable is unset, or a file is missing, changed or extra. Pictures from another device or runtime are not comparable
(layout and text rendering differ), and a run that cannot be compared fails, it never passes by default.
Every picture is compared: a state reached by scrolling a list is parked at a fixed position by the test
(``ScreenshotUITestCase.reveal``), so two runs take the same picture.

    compare_screens.py --run DIR [--references-root DIR] [--only PREFIX] [--diff-dir DIR]
    compare_screens.py --run DIR --update      write the references from a run, and the checksum list
    compare_screens.py --verify                only check the references folder against the checksum list

A picture named ``*_landscape`` must be wider than tall, one named ``*_portrait`` taller than wide, and neither may carry
an orientation tag that asks the viewer to turn it: its pixels would not be upright. Such a run fails, and ``--update``
refuses it.

Exit codes: 0 every picture is within tolerance; 1 a picture differs, is sideways, is missing or has no reference; 2 the run
cannot be compared (no ``simulator.json``, another device or runtime, no reference folder, the references do not
match the checksum list); 3 misuse.

A picture is compared pixel by pixel (Pillow ``ImageChops.difference``, the documented way to subtract two images,
https://pillow.readthedocs.io/en/stable/reference/ImageChops.html). A pixel differs when its largest channel
difference is above ``--channel-tolerance`` (anti-aliasing noise); a picture differs when more than
``--max-diff-fraction`` of its pixels do (an animated spinner is a handful of pixels, a changed colour or a moved
control is thousands). Apple's XCTest has no reference comparison (XCUIScreenshot and XCTAttachment only carry the
picture, https://developer.apple.com/documentation/xctest/xcuiscreenshot), so the check lives here. For every failing
picture the pixels that differ are written in red over the run's picture to ``--diff-dir``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from PIL import ExifTags, Image, ImageChops


_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils.http_download import sha256_file


REFERENCES_ENV: Final = 'OP_PHONE_REFS_IOS'
DEFAULT_CHECKSUMS: Final = (
    Path(__file__).resolve().parents[2] / 'phone' / 'ios' / 'screens' / 'reference.sha256'
)
DEFAULT_CHANNEL_TOLERANCE: Final = 16
DEFAULT_MAX_DIFF_FRACTION: Final = 0.002
SIM_INFO: Final = 'simulator.json'
REFERENCE_INFO: Final = 'reference.json'
_KEYS: Final = ('device', 'runtime', 'build')


class NotComparableError(Exception):
    """The run and the references do not describe the same simulator, or one of them is missing."""


@dataclass(frozen=True)
class Verdict:
    compared: int
    differing: dict[str, float]  # picture -> fraction of pixels that differ
    resized: list[str]  # pictures whose size changed
    missing: list[str]  # references with no picture in the run
    unreferenced: list[str]  # pictures in the run with no reference
    sideways: list[str]  # pictures of the run that are not upright in the shape their name says

    @property
    def ok(self) -> bool:
        return not (
            self.differing or self.resized or self.missing or self.unreferenced or self.sideways
        )


def _tree(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob('*'))
        if path.is_file()
    }


def _listed(listing: Path) -> dict[str, str]:
    if not listing.is_file():
        raise NotComparableError(f'the checksum list {listing} is missing')
    listed: dict[str, str] = {}
    for line in listing.read_text().splitlines():
        digest, _, name = line.partition('  ')
        if not digest or not name:
            raise NotComparableError(f'{listing}: not a "<sha256>  <path>" line: {line!r}')
        listed[name] = digest
    return listed


def verify_checksums(root: Path, listing: Path) -> int:
    """Check every file under ``root`` against the committed list; return how many files it names."""
    if not root.is_dir():
        raise NotComparableError(f'the references folder {root} is not there')
    listed, found = _listed(listing), _tree(root)
    missing = sorted(listed.keys() - found.keys())
    extra = sorted(found.keys() - listed.keys())
    changed = sorted(name for name in listed.keys() & found.keys() if listed[name] != found[name])
    if missing or extra or changed:
        raise NotComparableError(
            f'the references in {root} do not match {listing}: {len(missing)} missing '
            f'({", ".join(missing[:3])}), {len(changed)} changed ({", ".join(changed[:3])}), '
            f'{len(extra)} not listed ({", ".join(extra[:3])})'
        )
    return len(listed)


def write_checksums(root: Path, listing: Path) -> int:
    tree = _tree(root)
    listing.write_text(''.join(f'{digest}  {name}\n' for name, digest in sorted(tree.items())))
    return len(tree)


def _info(folder: Path, name: str) -> dict[str, str]:
    path = folder / name
    if not path.is_file():
        raise NotComparableError(f'{path} is missing')
    info = json.loads(path.read_text())
    if not all(isinstance(info.get(key), str) and info[key] for key in _KEYS):
        raise NotComparableError(f'{path} must name {", ".join(_KEYS)}')
    return {key: info[key] for key in _KEYS}


def _pictures(folder: Path, only: str) -> dict[str, Path]:
    return {p.name: p for p in sorted(folder.glob('*.png')) if p.name.startswith(only)}


def _is_sideways(path: Path) -> bool:
    with Image.open(path) as shot:
        width, height = shot.size
        turned = shot.getexif().get(ExifTags.Base.Orientation, 1) != 1
    shape = path.stem.rpartition('_')[2]
    wrong_shape = (shape == 'landscape' and width <= height) or (
        shape == 'portrait' and height <= width
    )
    return turned or wrong_shape


def differing_pixels(reference: Image.Image, shot: Image.Image, tolerance: int) -> np.ndarray:
    """Boolean mask, True where the largest channel difference of the two same-sized pictures is above tolerance."""
    delta = np.asarray(ImageChops.difference(reference.convert('RGB'), shot.convert('RGB')))
    return delta.max(axis=2) > tolerance


def _write_diff(shot: Image.Image, mask: np.ndarray, target: Path) -> None:
    marked = np.array(shot.convert('RGB'))
    marked[mask] = (255, 0, 0)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(marked).save(target, optimize=True)


def compare(
    run: Path,
    reference: Path,
    *,
    only: str = '',
    channel_tolerance: int = DEFAULT_CHANNEL_TOLERANCE,
    max_diff_fraction: float = DEFAULT_MAX_DIFF_FRACTION,
    diff_dir: Path | None = None,
) -> Verdict:
    if not reference.is_dir():
        raise NotComparableError(
            f'no reference folder {reference}; write it with --update from a run on the pinned simulator'
        )
    if _info(run, SIM_INFO) != _info(reference, REFERENCE_INFO):
        raise NotComparableError(
            f'the run was taken on {_info(run, SIM_INFO)}, the references on {_info(reference, REFERENCE_INFO)}'
        )
    wanted, taken = _pictures(reference, only), _pictures(run, only)
    differing: dict[str, float] = {}
    resized: list[str] = []
    for name in sorted(wanted.keys() & taken.keys()):
        with Image.open(wanted[name]) as expected, Image.open(taken[name]) as shot:
            if expected.size != shot.size:
                resized.append(name)
                continue
            mask = differing_pixels(expected, shot, channel_tolerance)
            fraction = float(mask.mean())
            if fraction > max_diff_fraction:
                differing[name] = fraction
                if diff_dir is not None:
                    _write_diff(shot, mask, diff_dir / name)
    return Verdict(
        compared=len(wanted.keys() & taken.keys()),
        differing=differing,
        resized=resized,
        missing=sorted(wanted.keys() - taken.keys()),
        unreferenced=sorted(taken.keys() - wanted.keys()),
        sideways=[name for name, path in taken.items() if _is_sideways(path)],
    )


def update(run: Path, reference: Path, *, only: str = '') -> int:
    """Copy the run's pictures (lossless, optimised) and its simulator info into the reference folder."""
    info = _info(run, SIM_INFO)
    pictures = _pictures(run, only)
    if not pictures:
        raise NotComparableError(f'no picture in {run}')
    sideways = [name for name, path in pictures.items() if _is_sideways(path)]
    if sideways:
        raise NotComparableError(
            f'{len(sideways)} pictures are not upright in the shape their name says ({", ".join(sideways[:3])})'
        )
    reference.mkdir(parents=True, exist_ok=True)
    if not only:
        for stale in reference.glob('*.png'):
            stale.unlink()
    elif (reference / REFERENCE_INFO).is_file() and _info(reference, REFERENCE_INFO) != info:
        raise NotComparableError(
            '--only would mix pictures of two simulators in one reference folder'
        )
    for name, path in pictures.items():
        with Image.open(path) as shot:
            shot.save(reference / name, optimize=True)
    (reference / REFERENCE_INFO).write_text(json.dumps(info, indent=2) + '\n')
    return len(pictures)


def _report(verdict: Verdict) -> None:
    print(f'compared {verdict.compared} pictures')
    for name, fraction in sorted(verdict.differing.items()):
        print(f'DIFFERS    {name}: {fraction:.3%} of the pixels')
    for name in verdict.resized:
        print(f'RESIZED    {name}')
    for name in verdict.sideways:
        print(f'SIDEWAYS   {name}: not upright in the shape its name says')
    for name in verdict.missing:
        print(f'MISSING    {name}: a reference with no picture in the run')
    for name in verdict.unreferenced:
        print(
            f'NO REFERENCE {name}: a picture the references do not have (run with --update to add it)'
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--run', type=Path, help='the sweep folder: PNGs and simulator.json (not with --verify)'
    )
    parser.add_argument('--verify', action='store_true', help='only check the references')
    parser.add_argument(
        '--references-root',
        type=Path,
        help=f'the references input, <device>/ folders (default: ${REFERENCES_ENV})',
    )
    parser.add_argument(
        '--checksums',
        type=Path,
        default=DEFAULT_CHECKSUMS,
        help='the committed checksum list of the references folder',
    )
    parser.add_argument('--only', default='', help='only the pictures whose name starts with this')
    parser.add_argument(
        '--diff-dir',
        type=Path,
        help='where the pictures of the differences go (default: <run>/diff)',
    )
    parser.add_argument('--channel-tolerance', type=int, default=DEFAULT_CHANNEL_TOLERANCE)
    parser.add_argument('--max-diff-fraction', type=float, default=DEFAULT_MAX_DIFF_FRACTION)
    parser.add_argument('--update', action='store_true', help='write the references from the run')
    args = parser.parse_args(argv)
    root = args.references_root or (
        Path(os.environ[REFERENCES_ENV]) if os.environ.get(REFERENCES_ENV) else None
    )
    if root is None:
        print(
            f'NOT COMPARABLE: {REFERENCES_ENV} is not set (the folder of the reference pictures)',
            file=sys.stderr,
        )
        return 2
    if args.run is None and not args.verify:
        parser.error('--run is required unless --verify')
    try:
        if args.verify:
            print(f'{verify_checksums(root, args.checksums)} references match {args.checksums}')
            return 0
        reference = root / args.run.resolve().name
        if args.update:
            count = update(args.run, reference, only=args.only)
            print(
                f'wrote {count} references to {reference} and {write_checksums(root, args.checksums)} checksums to {args.checksums}'
            )
            return 0
        verify_checksums(root, args.checksums)
        verdict = compare(
            args.run,
            reference,
            only=args.only,
            channel_tolerance=args.channel_tolerance,
            max_diff_fraction=args.max_diff_fraction,
            diff_dir=args.diff_dir or args.run / 'diff',
        )
    except NotComparableError as why:
        print(f'NOT COMPARABLE: {why}', file=sys.stderr)
        return 2
    _report(verdict)
    if verdict.compared == 0:
        print('NOT MEASURED: no picture was compared', file=sys.stderr)
        return 2
    return 0 if verdict.ok else 1


if __name__ == '__main__':
    sys.exit(main())
