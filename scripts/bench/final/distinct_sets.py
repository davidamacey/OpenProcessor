"""Make the 100,000-photo folder of the final benchmark: distinct public COCO photos.

The row "100,000 distinct public photos" (chapter 6 run B1) uses the first 100,000 ``.jpg`` names,
sorted, of the COCO ``train2017.zip`` (dataset ``coco_train2017``, restored with
``artifacts_local/datasets/tools/restore.sh coco_train2017``). This script unpacks exactly those
members, flat, into a new empty folder (it must lie under the install's source root, so the API can read it) and
writes ``SHA256SUMS`` and
``distinct_sets.json`` (counts and any byte-identical pairs) beside them.

    distinct_sets.py --zip $DATA/coco_train2017/train2017.zip \\
        --out $DATA/coco_train2017_100k --count 100000

Rules it keeps: a name is taken once (the archive is read as a set of names); only the file name of
a member is used, never a path from the archive (an archive is untrusted); the target must not
exist or must be empty, so a half-made folder is never extended; the free disk is checked first
(the sum of the members' sizes plus 5 %) and the script stops, naming the size, when it does not
fit. Byte-identical files are counted and listed, not hidden: a byte copy is never a new photo, so
the ingest report states the server's ``duplicates`` count beside them. Exit 0 done, 2 refused.
Runbook of the whole benchmark: ``scripts/bench/final/report.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Final


DEFAULT_COUNT: Final = 100_000
IMAGE_SUFFIX: Final = '.jpg'
DISK_MARGIN: Final = 1.05
COPY_BLOCK: Final = 1 << 20


class SetError(RuntimeError):
    """The folder cannot be made as asked; the message says what to change."""


def first_names(names: list[str], count: int) -> list[str]:
    """The first ``count`` distinct ``.jpg`` members of an archive, sorted by name.

    Directory entries and other file types are skipped. Two members with the same file name (in
    different archive folders) are one name: it is taken once.
    """
    seen: dict[str, str] = {}
    for member in sorted(names):
        base = PurePosixPath(member).name
        if not base or not base.lower().endswith(IMAGE_SUFFIX) or member.endswith('/'):
            continue
        seen.setdefault(base, member)
    chosen = sorted(seen.items())[:count]
    if len(chosen) < count:
        raise SetError(
            f'the archive holds only {len(chosen)} distinct {IMAGE_SUFFIX} names, {count} asked'
        )
    return [member for _, member in chosen]


def check_target(out: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SetError(f'{out} exists and is not an empty folder; give a new path')


def check_disk(archive: zipfile.ZipFile, members: list[str], out: Path) -> int:
    """The bytes the members take; refuses when the free space under ``out`` does not hold them."""
    need = sum(archive.getinfo(m).file_size for m in members)
    probe = out if out.exists() else out.parent
    free = shutil.disk_usage(probe).free
    if free < need * DISK_MARGIN:
        raise SetError(
            f'{need / 1e9:.1f} GB needed (plus 5 %), {free / 1e9:.1f} GB free under {probe}; '
            'stop and let the owner decide what to remove'
        )
    return need


def unpack(archive: zipfile.ZipFile, members: list[str], out: Path) -> dict[str, object]:
    """Write the members flat into ``out`` by file name; hash each while it is written."""
    out.mkdir(parents=True, exist_ok=True)
    by_hash: dict[str, list[str]] = {}
    lines: list[str] = []
    for member in members:
        name = PurePosixPath(member).name
        digest = hashlib.sha256()
        with archive.open(member) as src, (out / name).open('wb') as dst:
            while block := src.read(COPY_BLOCK):
                digest.update(block)
                dst.write(block)
        hexdigest = digest.hexdigest()
        by_hash.setdefault(hexdigest, []).append(name)
        lines.append(f'{hexdigest}  {name}\n')
    (out / 'SHA256SUMS').write_text(''.join(lines))
    twins = sorted(sorted(names) for names in by_hash.values() if len(names) > 1)
    summary: dict[str, object] = {
        'files': len(members),
        'distinct_names': len({PurePosixPath(m).name for m in members}),
        'distinct_content': len(by_hash),
        'byte_identical_groups': twins,
    }
    (out / 'distinct_sets.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def make(zip_path: Path, out: Path, count: int) -> dict[str, object]:
    check_target(out)
    with zipfile.ZipFile(zip_path) as archive:
        members = first_names(archive.namelist(), count)
        check_disk(archive, members, out)
        return unpack(archive, members, out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--zip', type=Path, required=True, help='the COCO train2017.zip')
    parser.add_argument('--out', type=Path, required=True, help='a new, empty folder')
    parser.add_argument('--count', type=int, default=DEFAULT_COUNT)
    args = parser.parse_args(argv)
    try:
        summary = make(args.zip, args.out, args.count)
    except (SetError, zipfile.BadZipFile, OSError) as exc:
        sys.stderr.write(f'distinct_sets: {exc}\n')
        return 2
    sys.stdout.write(json.dumps(summary, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
