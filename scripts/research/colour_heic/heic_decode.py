"""Run R6: decode every HEIC file with pillow-heif, compare with a reference decode, time per megapixel.

Prints and writes counts, rates and timings only; a file name appears only in a raised error.
The reference is ImageMagick ``convert`` on the system libheif (``heif-convert`` is not installed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


REPEATS = 3
CONVERT_TIMEOUT_S = 120


def list_heic(folder: Path) -> list[Path]:
    """The HEIC files of ``folder``, sorted; a missing folder or file is an error naming it."""
    if not folder.is_dir():
        raise FileNotFoundError(f'no such folder: {folder}')
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.heic', '.heif'))
    for p in files:
        if not p.is_file():
            raise FileNotFoundError(f'not a file: {p}')
    return files


def pixel_digest(rgb: np.ndarray) -> str:
    """SHA-256 of the 8-bit RGB pixel bytes."""
    return hashlib.sha256(np.ascontiguousarray(rgb, np.uint8).tobytes()).hexdigest()


def decode(path: Path) -> np.ndarray:
    """The oriented 8-bit RGB pixels as pillow-heif decodes them."""
    if not path.is_file():
        raise FileNotFoundError(f'missing HEIC file: {path}')
    import pillow_heif  # only in the run's venv (requirements.txt)

    pillow_heif.register_heif_opener()
    with Image.open(path) as img:
        return np.asarray(img.convert('RGB'))


def reference(path: Path, width: int, height: int) -> np.ndarray:
    """The pixels ImageMagick decodes, read as raw RGB of the given size."""
    out = subprocess.run(  # nosec B603 B607  fixed argv, no shell, convert from PATH
        ['convert', f'{path}[0]', '-depth', '8', 'rgb:-'],
        capture_output=True,
        check=True,
        timeout=CONVERT_TIMEOUT_S,
    ).stdout
    if len(out) != width * height * 3:
        return np.zeros(0, np.uint8)
    return np.frombuffer(out, np.uint8).reshape(height, width, 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folder', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=0, help='0 = every file')
    ap.add_argument('--no-timing', action='store_true')
    args = ap.parse_args()
    import pillow_heif

    files = list_heic(args.folder)
    if args.limit:
        files = files[: args.limit]
    failures: Counter[str] = Counter()
    n_ok = size_match = exact = 0
    diffs: list[float] = []
    mp_total = 0.0
    for path in files:
        try:
            rgb = decode(path)
        except (OSError, ValueError, EOFError, SyntaxError) as exc:
            failures[type(exc).__name__] += 1
            continue
        n_ok += 1
        h, w = rgb.shape[:2]
        mp_total += w * h / 1e6
        ref = reference(path, w, h)
        if ref.size == 0:
            continue
        size_match += 1
        if pixel_digest(rgb) == pixel_digest(ref):
            exact += 1
        else:
            diffs.append(float(np.abs(rgb.astype(np.int16) - ref.astype(np.int16)).mean()))
    timing = []
    if not args.no_timing and n_ok:
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            for path in files:
                decode(path)
            secs = time.perf_counter() - t0
            timing.append({'ms_per_megapixel': secs * 1000 / mp_total, 'load1': os.getloadavg()[0]})
    result = {
        'files': len(files),
        'decoded': n_ok,
        'failed': len(files) - n_ok,
        'failures_by_class': dict(failures),
        'size_match': size_match,
        'checksum_exact': exact,
        'checksum_differs': len(diffs),
        'mean_abs_diff_of_differing': float(np.mean(diffs)) if diffs else 0.0,
        'max_mean_abs_diff': float(max(diffs)) if diffs else 0.0,
        'megapixels': mp_total,
        'timing': timing,
        'libheif_wheel': pillow_heif.libheif_version(),
        'pillow_heif': pillow_heif.__version__,
    }
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
