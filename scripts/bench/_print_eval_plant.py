"""The photos the print kit adds to the memories kit's library at ``--prepare``, so the rows have what they need.

One set is planted into ``manifest.json`` (and the photo files of the library folder), once; the marker
``manifest['prints_kit']`` makes a second call change nothing:

- ``add_hires``: a few high-resolution public photos (the ``commons_hires`` folder) as one extra series. The ``prints``
  row needs ``PRINT_PHOTOS`` photos whose long side reaches ``PRINT_LONG_SIDE_MIN`` px (the size ladder), and the
  memories kit's sets (``commons_faces``, COCO, utility) hold none. ``plan_of`` puts them into the album.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING, Any

from scripts.bench import library_eval_memories as mem
from scripts.bench._eval_api import refuse, write_exif_time
from scripts.bench._print_eval_rows_files import PRINT_PHOTOS


if TYPE_CHECKING:
    from pathlib import Path


MARKER = 'prints_kit'
HIRES_KIND = 'hires'


def hires_files(folder: Path) -> list[Path]:
    """The ``.jpg`` files of ``folder`` in name order; fewer than ``PRINT_PHOTOS`` stops the run."""
    found = sorted(folder.glob('*.jpg'))
    if len(found) < PRINT_PHOTOS:
        refuse(
            f'{folder} holds {len(found)} photos, the prints row needs {PRINT_PHOTOS} high-resolution ones'
        )
    return found


def add_hires(manifest: dict[str, Any], library: Path, folder: Path) -> None:
    """Copy the high-resolution photos into ``library`` as one new series, each with its own capture time."""
    series = max(p['series'] for p in manifest['photos']) + 1
    for slot, source in enumerate(hires_files(folder)):
        name = f'hires_{slot:03d}.jpg'
        shutil.copyfile(source, library / name)
        write_exif_time(library / name, mem.taken(series, slot))
        manifest['photos'].append(
            {
                'file': name, 'series': series, 'kind': HIRES_KIND, 'identity': None,
                'excluded': False, 'main_box': None, 'path': None,
            }
        )  # fmt: skip


def plant(manifest: dict[str, Any], library: Path, folder: Path) -> bool:
    """Add both sets unless the manifest already carries the marker; whether anything was added."""
    if MARKER in manifest:
        return False
    add_hires(manifest, library, folder)
    manifest[MARKER] = {'hires': len(hires_files(folder))}
    return True
