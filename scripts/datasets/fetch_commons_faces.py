#!/usr/bin/env python3
"""Build the Wikimedia Commons face set for the people evaluation if it is absent (local only).

    fetch_commons_faces.py --out <dir> --cache <json>

Source: Wikimedia Commons (MediaWiki API, Wikidata for the person list). Terms: each file keeps its own
licence (CC0, public domain, CC BY, CC BY-SA); ``manifest.json`` lists author, licence and description page
per file. Images are never committed; the pinned manifest and the identity list under ``manifests/`` are.

The work is ``commons_faces.py fetch`` on the committed identity list and pin. When ``--out`` already
verifies against its own manifest nothing is downloaded. Group photos stay in the set; the evaluation takes
the face nearest the centre of each photo, and ``filter_one_face.py`` can narrow it first (needs the stack).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets import commons_faces as cf
from scripts.datasets._common import FetchError
from scripts.datasets.proxy_manifest import MANIFEST_NAME, verify_dataset_dir


logger = logging.getLogger('fetch_commons_faces')

MANIFESTS = Path(__file__).resolve().parent / 'manifests'
IDENTITIES = MANIFESTS / 'commons_faces_identities.json'
PIN = MANIFESTS / 'commons_faces.pin.json'


def is_present(out: Path) -> bool:
    """True when ``out`` holds a manifest and every listed file matches it."""
    if not (out / MANIFEST_NAME).is_file():
        return False
    report = verify_dataset_dir(out)
    for line in report.problems()[:10]:
        logger.warning('%s', line)
    return bool(report.ok)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        '--out', type=Path, required=True, help='dataset directory (local only, never tracked)'
    )
    ap.add_argument(
        '--cache', type=Path, required=True, help='candidate listing cache, outside --out'
    )
    args = ap.parse_args(argv)
    try:
        if is_present(args.out):
            logger.info('%s is present and verifies; nothing to fetch', args.out)
            return 0
        return cf.main(
            ['fetch', '--identities', str(IDENTITIES), '--out', str(args.out),
             '--cache', str(args.cache), '--pin', str(PIN)]
        )  # fmt: skip
    except FetchError as exc:
        logger.error('%s', exc)
        return 1


if __name__ == '__main__':
    sys.exit(main())
