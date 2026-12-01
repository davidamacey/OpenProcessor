"""Video set V: manifest verification and the coverage checks."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, Final

from scripts.datasets._common import sha256_file
from scripts.datasets._video_set_v_core import (
    LIVE_COLLISIONS,
    LIVE_PAIRS,
    MIN_COMMONS_CLIPS,
    MOTION_GOOD_TOTAL,
    load_manifest,
    validate_manifest,
)
from scripts.datasets._video_set_v_crafted import CRAFTED_VIDEOS, MOTION_CASE_REFUSAL, crafted_holds
from scripts.datasets._video_set_v_truth import MIN_MOMENT_QUERIES


if TYPE_CHECKING:
    import argparse
    from pathlib import Path


def verify(doc: dict[str, Any], root: Path, *, quick: bool) -> list[str]:
    """Problems of the manifest and of the files under ``root`` (sizes always, SHA-256 unless ``quick``)."""
    errors = validate_manifest(doc)
    for entry in doc['files']:
        path = root / entry['path']
        if not path.is_file():
            errors.append(f'{entry["id"]}: {entry["path"]} is missing')
        elif path.stat().st_size != entry['size']:
            errors.append(f'{entry["id"]}: size differs from the manifest')
        elif not quick and sha256_file(path) != entry['sha256']:
            errors.append(f'{entry["id"]}: sha256 differs from the manifest')
    return errors


def cmd_verify(args: argparse.Namespace) -> int:
    doc = load_manifest(args.manifest)
    errors = verify(doc, args.data_root, quick=args.quick) + coverage_errors(doc, args.stage)
    if args.stage != 'fetch':
        errors += crafted_disk_errors(doc, args.data_root)
    for line in errors:
        print(f'FAIL {line}')
    print(f'{len(doc["files"])} files, {len(errors)} problems')
    return 1 if errors else 0


DERIVE_MINIMA: Final = {
    'phone_h264': 150, 'phone_hevc': 60, 'av1_1080p': 10, 'rot90': 20, 'fps60': 10, 'uhd4k': 10,
    'hdr10_excerpt': 2, 'text_h264': 30, 'mov_text': 20, 'sidecar_video': 20, 'speech': 30,
}  # fmt: skip


def live_pairing_errors(files: list[dict[str, Any]]) -> list[str]:
    """A pair shares its ``ContentIdentifier``; a stem collision does not; the counts are the card's."""
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    for e in files:
        if e['kind'] in {'live_still', 'live_clip'}:
            groups.setdefault(e['live_group'], {})[e['kind']] = e
    errors = []
    for name, both in sorted(groups.items()):
        if set(both) != {'live_still', 'live_clip'}:
            errors.append(f'{name}: a Live group needs its still and its clip')
            continue
        same = both['live_still']['content_identifier'] == both['live_clip']['content_identifier']
        if same == both['live_still']['stem_collision']:
            errors.append(
                f'{name}: identifiers {"match" if same else "differ"} but the group is a {"collision" if same else "pair"}'
            )
    pairs = sum(
        1 for g in groups.values() if g.get('live_still', {}).get('stem_collision') is False
    )
    if pairs < LIVE_PAIRS or len(groups) - pairs < LIVE_COLLISIONS:
        errors.append(
            f'{pairs} Live pairs and {len(groups) - pairs} collisions, {LIVE_PAIRS} and {LIVE_COLLISIONS} are needed'
        )
    return errors


def coverage_errors(doc: dict[str, Any], stage: str = 'all') -> list[str]:
    """What the card counts, checked on the manifest: clips, derives, crafted, motion, Live, queries."""
    files = doc['files']
    commons = [e for e in files if e['source_id'] == 'commons' and e['kind'] == 'source']
    errors = (
        [f'only {len(commons)} Commons clips, {MIN_COMMONS_CLIPS} are needed']
        if len(commons) < MIN_COMMONS_CLIPS
        else []
    )
    if stage == 'fetch':
        return errors
    ops = Counter(e.get('derive', {}).get('op') for e in files)
    errors += [f'{op}: {ops[op]} of {n} derives' for op, n in DERIVE_MINIMA.items() if ops[op] < n]
    kinds = Counter(e['kind'] for e in files)
    minima = {'video_crafted': len(CRAFTED_VIDEOS), 'live_still': LIVE_PAIRS + LIVE_COLLISIONS}
    errors += [
        f'{kind}: {kinds[kind]} of {n} files' for kind, n in minima.items() if kinds[kind] < n
    ]
    good = sum(1 for e in files if e['kind'] == 'motion' and e.get('form') != 'micro')
    if good < MOTION_GOOD_TOTAL:
        errors.append(f'motion: {good} of {MOTION_GOOD_TOTAL} good photos')
    cases = {e.get('case') for e in files if e['kind'] == 'motion_crafted'}
    errors += [
        f'motion: crafted case {c} is missing' for c in sorted(set(MOTION_CASE_REFUSAL) - cases)
    ]
    if len(doc.get('moment_queries') or []) < MIN_MOMENT_QUERIES and 'moment_queries' in doc:
        errors.append(f'fewer than {MIN_MOMENT_QUERIES} moment queries')
    return errors + live_pairing_errors(files)


def crafted_disk_errors(doc: dict[str, Any], root: Path) -> list[str]:
    """Each crafted video still shows the property its case promises (read back from its bytes)."""
    return [
        f'{e["id"]}: the file does not show the property of case {e["case"]}'
        for e in doc['files']
        if e['kind'] == 'video_crafted' and (root / e['path']).is_file()
        and not crafted_holds(e['case'], (root / e['path']).read_bytes())
    ]  # fmt: skip
