"""The photos the print kit adds to the memories kit's library at ``--prepare``, so the rows have what they need.

Two sets are planted into ``manifest.json`` (and the photo files of the library folder), once; the marker
``manifest['prints_kit']`` makes a second call change nothing:

- ``add_hires``: a few high-resolution public photos (the ``commons_hires`` folder) as one extra series. The ``prints``
  row needs ``PRINT_PHOTOS`` photos whose long side reaches ``PRINT_LONG_SIDE_MIN`` px (the size ladder), and the
  memories kit's sets (``commons_faces``, COCO, utility) hold none. ``plan_of`` puts them into the album.
- ``plant_person``: the ``eligibility`` row needs a person with ``PERSON_PHOTOS`` photos in one memory (the row finds
  that memory by the person, whatever its size rank). The identity with the most photos gets ``PERSON_PHOTOS`` of them capture times inside the largest series
  (``mem.taken`` places a series), so they land in that series' memory.
"""

from __future__ import annotations

import shutil
from collections import Counter
from typing import TYPE_CHECKING, Any

from scripts.bench import library_eval_memories as mem
from scripts.bench._eval_api import refuse, write_exif_time
from scripts.bench._print_eval_rows_eligibility import PERSON_PHOTOS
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


def plant_person(manifest: dict[str, Any], library: Path) -> str:
    """Give ``PERSON_PHOTOS`` photos of one identity capture times inside the largest series; the identity."""
    photos = manifest['photos']
    in_series = Counter(p['series'] for p in photos if p['kind'] != HIRES_KIND)
    target = max(in_series, key=lambda s: (in_series[s], -s))
    faces = [p for p in photos if p['kind'] == 'face' and not p['excluded']]
    counts = Counter(p['identity'] for p in faces)
    if not counts or counts.most_common(1)[0][1] < PERSON_PHOTOS:
        refuse(
            f'no identity has {PERSON_PHOTOS} photos: the eligibility row cannot plant its person'
        )
    identity = max(counts, key=lambda i: (counts[i], str(i)))
    theirs = sorted(
        (p for p in faces if p['identity'] == identity), key=lambda p: p['series'] != target
    )
    slot = in_series[target]
    for photo in theirs[:PERSON_PHOTOS]:
        if photo['series'] == target:
            continue
        photo['series'] = target
        write_exif_time(library / photo['file'], mem.taken(target, slot))
        slot += 1
    return str(identity)


def plant(manifest: dict[str, Any], library: Path, folder: Path) -> bool:
    """Add both sets unless the manifest already carries the marker; whether anything was added."""
    if MARKER in manifest:
        return False
    add_hires(manifest, library, folder)
    manifest[MARKER] = {
        'person': plant_person(manifest, library),
        'hires': len(hires_files(folder)),
    }
    return True
