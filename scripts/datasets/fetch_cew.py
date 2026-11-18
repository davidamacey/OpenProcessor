#!/usr/bin/env python3
"""Fetch Closed Eyes in the Wild (CEW): 2,423 face photos, eyes closed or open.

Source: https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/ClosedEyeDatabases.html
(copyright 2014 Xiaoyang Tan, research use only, not commercial: local only, only numbers leave it).
The page links three downloads on Google Drive; this takes the second, "face images warped" (100 x 100
pixels, 8.8 MB, a RAR file). It holds ``ClosedFace`` (1,192 faces from the web) and ``OpenFace``
(1,231 faces from LFW) plus two eye-coordinate files. The first download (original resolution) holds
only the closed faces, in sizes from 32 to 1,800 pixels, so it would make the size tell the class.

The first run pins the archive's SHA-256 in ``--manifest``; a later run checks it. The archive is
unpacked with ``unrar`` (``-o-``: never overwrite) into a fresh ``--out``.

    fetch_cew.py --out DIR --manifest PIN.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import FetchError, load_pinned_manifest
from scripts.datasets.fetch_openalpr_endtoend import download_pinned, require_licence


DRIVE_ID = '1FcRw251WxGKwT6Dt9ncP-1TbW6h445W5'
URL = f'https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t'
LICENCE = 'research use only, not commercial (copyright 2014 Xiaoyang Tan); local only'
ROOT = 'dataset_B_FacialImages'
EXPECTED = {'ClosedFace': 1192, 'OpenFace': 1231}
UNRAR_TIMEOUT_S = 300


def count_faces(names: list[str]) -> dict[str, int]:
    """JPEG faces per class folder, from archive-relative paths.

    Raises:
        FetchError: a folder has a different number of faces than the page states.
    """
    counts = {
        c: sum(1 for n in names if n.startswith(f'{ROOT}/{c}/') and n.endswith('.jpg'))
        for c in EXPECTED
    }
    for folder, want in EXPECTED.items():
        if counts[folder] != want:
            raise FetchError(f'{ROOT}/{folder}: {counts[folder]} faces, expected {want}')
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args(argv)
    pin = load_pinned_manifest(args.manifest)
    entries = pin or [{'path': 'cew_faces_100.rar', 'url': URL}]
    done = download_pinned(entries, args.out / '_download', args.manifest, pinned=pin is not None)
    unrar = shutil.which('unrar')
    if unrar is None:
        raise FetchError('unrar is not installed (needed to unpack the CEW archive)')
    subprocess.run(  # nosec B603  fixed argv, archive checked by SHA-256
        [
            unrar,
            'x',
            '-inul',
            '-o-',
            str(args.out / '_download' / done[0]['path']),
            f'{args.out}/',
        ],
        check=True,
        timeout=UNRAR_TIMEOUT_S,
    )
    names = [p.relative_to(args.out).as_posix() for p in args.out.rglob('*') if p.is_file()]
    print(json.dumps({**count_faces(names), 'licence': require_licence(LICENCE)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
