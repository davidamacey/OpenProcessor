"""A public Apple-format sample: an iCloud Photos data copy over public photos, with its truth (lane EK11).

The layout and column names below are the ones note RN11 (the Apple Photos research note) labels with
their sources: Apple publishes how to request the copy but not its columns, so they rest on the reports of tool
authors. Every name is a constant here and nowhere else; the coordinator re-checks each against the note when RN11
merges. Descriptions are not in the data copy: they ride in an XMP sidecar next to the photo in a second tree, the
export of a Mac library as ``osxphotos export --sidecar xmp --directory "{folder_album}"`` writes it (one folder
per album, ``_`` for a photo in none; ``dc:description``, standard XMP).
"""

from __future__ import annotations

import csv
import io
import random
from datetime import UTC, datetime
from html import escape
from typing import TYPE_CHECKING, Any

from scripts.bench._eval_sets_import import plan_truth


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from scripts.bench._eval_sets_ch9 import WorkTree

PART_FOLDER = 'iCloud Photos Part 1 of 1'
PHOTOS_FOLDER = 'Photos'
DETAILS_FILE = 'Photo Details-1.csv'  # RN11: next to the media, in Photos/
ALBUMS_FOLDER = 'Albums'
MAC_FOLDER = 'apple_mac'
UNFILED_FOLDER = '_'
DETAIL_COLUMNS = (
    'imgName', 'fileChecksum', 'favorite', 'hidden', 'deleted', 'originalCreationDate', 'viewCount', 'importDate',
)  # fmt: skip
ALBUM_COLUMN = 'imgName'  # RN11: only a CSV whose header has imgName is read as an album
DATE_FORMAT = '%A %B %d,%Y %I:%M %p GMT'
YES, NO = 'yes', 'no'
XMP = (
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:description><rdf:Alt>'
    '<rdf:li xml:lang="x-default">{text}</rdf:li></rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>'
)


def details_csv(truth: dict[str, dict[str, Any]], checksums: dict[str, str]) -> str:
    """``Photo Details.csv``: one row per photo, the capture time as the export writes it."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=DETAIL_COLUMNS, lineterminator='\n')
    writer.writeheader()
    for name, t in truth.items():
        taken = datetime.strptime(t['taken_local'], '%Y-%m-%dT%H:%M:%S').replace(tzinfo=UTC)
        writer.writerow({
            'imgName': name, 'fileChecksum': checksums[name], 'favorite': YES if t['favourite'] else NO,
            'hidden': NO, 'deleted': NO, 'originalCreationDate': taken.strftime(DATE_FORMAT),
            'viewCount': 0, 'importDate': taken.strftime(DATE_FORMAT),
        })  # fmt: skip
    return out.getvalue()


def album_csv(names: Sequence[str]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow([ALBUM_COLUMN])
    writer.writerows([[n] for n in names])
    return out.getvalue()


def make_apple_sample(
    tree: WorkTree, photos: Sequence[Path], seed: int
) -> dict[str, dict[str, Any]]:
    """Write the sample under ``<work>/apple`` (the data copy) and ``<work>/apple_mac`` (the Mac export) and return the truth per photo name (time, albums, favourite, text)."""
    truth = plan_truth(random.Random(seed), [p.name for p in photos])
    checksums = {}
    for photo in photos:
        tree.copy(photo, 'apple', PART_FOLDER, PHOTOS_FOLDER, photo.name)
        checksums[photo.name] = (
            photo.stat().st_size.to_bytes(8, 'big').hex()
        )  # Apple's own hash, not SHA-256
        text = truth[photo.name]['description']
        for album in (truth[photo.name]['albums'] or [UNFILED_FOLDER]) if text else ():
            tree.copy(photo, MAC_FOLDER, album, photo.name)
            tree.write(
                XMP.format(text=escape(text)).encode(), MAC_FOLDER, album, f'{photo.name}.xmp'
            )
    tree.write(
        details_csv(truth, checksums).encode(), 'apple', PART_FOLDER, PHOTOS_FOLDER, DETAILS_FILE
    )
    albums = sorted({a for t in truth.values() for a in t['albums']})
    for album in albums:
        members = [n for n, t in truth.items() if album in t['albums']]
        tree.write(album_csv(members).encode(), 'apple', PART_FOLDER, ALBUMS_FOLDER, f'{album}.csv')
    return truth
