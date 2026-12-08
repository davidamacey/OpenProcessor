#!/usr/bin/env python3
"""The sidecar round trip of the chapter gate (row 4): build the import folder from library A's export.

A library imports an OpenProcessor sidecar only into ANOTHER library, from a folder of its own that
holds the photo and its sidecar side by side (``photo.jpg`` and ``photo.jpg.xmp``); the source folders of
library A are never written. The three steps, each a command:

    select  the first N photos of library A under ``--root``: ``{relative path: image id}``
    export  start A's sidecar export for exactly those photos and wait for the job
    stage   copy each photo and its exported sidecar into a NEW folder (the import folder)

The gate then loads the import folder into a fresh library and scores
``library_metadata_parity.py roundtrip`` (see its header). Nothing here reads or writes a database.

    library_roundtrip.py select --api-base URL --project A --root DIR --source-root DIR --out files.json
    library_roundtrip.py export --api-base URL --project A --files files.json
    library_roundtrip.py stage  --files files.json --root DIR --sidecars DIR --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:  # `python -I` puts neither the cwd nor PYTHONPATH on the path
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.library_parity_api import ApiParityError, ApiSource, SourceHosts
from scripts.curation._project_worker_utils import curation_api_prefix
from scripts.lib import api_auth
from scripts.validation.ch4_live_api import ApiError, LiveApi
from scripts.validation.ch4_load_library import jobs_of_kind, wait_for_job


EXPORT_KIND = 'library_sidecar_export'
SIDECAR_JOB_WAIT_S = 1800.0
XMP_SUFFIX = '.xmp'


class RoundtripError(RuntimeError):
    """A step that cannot go on (named, never worked around)."""


def select_files(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    if not args.source_root:
        raise RoundtripError('give --source-root (or set OP_SOURCE_ROOT_HOST)')
    hosts = SourceHosts(args.source_root, SourceHosts.parse_aliases(args.source_alias))
    source = ApiSource.connect(
        args.api_base,
        args.project,
        [],
        hosts,
        root,
        headers=api_auth.headers_for(args.api_base, args),
    )
    index = source.photo_index(args.count)
    if len(index) < args.count:
        raise RoundtripError(f'library {args.project} serves {len(index)} photos under {root}')
    args.out.write_text(json.dumps(index, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(f'{len(index)} photos selected -> {args.out}')
    return 0


def export_sidecars(args: argparse.Namespace) -> int:
    files: dict[str, str] = json.loads(args.files.read_text(encoding='utf-8'))
    api = LiveApi(args.api_base, headers=api_auth.headers_for(args.api_base, args))
    prefix = f'{curation_api_prefix()}/projects/{args.project}'
    known = {j['id'] for j in jobs_of_kind(api, prefix, EXPORT_KIND)}
    api.post(
        f'{prefix}/library/sidecars/export', {'selection': {'media_ids': sorted(files.values())}}
    )
    job = wait_for_job(api, prefix, EXPORT_KIND, known, SIDECAR_JOB_WAIT_S)
    print(json.dumps(job, sort_keys=True))
    if job is None or job['timed_out'] or job['status'] != 'completed':
        raise RoundtripError('the sidecar export did not complete')
    written = int((job['result'] or {}).get('written', 0))
    if written != len(files):
        raise RoundtripError(f'{written} sidecars written for {len(files)} photos')
    return 0


def stage_folder(args: argparse.Namespace) -> int:
    files: dict[str, str] = json.loads(args.files.read_text(encoding='utf-8'))
    root, out = args.root.resolve(), args.out.resolve()
    if root == out or root in out.parents:
        raise RoundtripError(f'{out} is inside the source folder {root}: sources are never written')
    if out.exists() and any(out.iterdir()):
        raise RoundtripError(f'{out} is not empty: stage into a new folder')
    missing = [rel for rel in files if not (args.sidecars / f'{rel}{XMP_SUFFIX}').is_file()]
    if missing:
        raise RoundtripError(f'{len(missing)} photos have no exported sidecar, e.g. {missing[:3]}')
    for rel in sorted(files):
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, target)
        shutil.copy2(
            args.sidecars / f'{rel}{XMP_SUFFIX}', target.with_name(target.name + XMP_SUFFIX)
        )
    print(f'{len(files)} photos and sidecars staged in {out}')
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='step', required=True)
    sel = sub.add_parser('select')
    sel.add_argument('--api-base', required=True)
    api_auth.add_api_key_argument(sel)
    sel.add_argument('--project', required=True)
    sel.add_argument('--root', type=Path, required=True)
    sel.add_argument(
        '--source-root',
        type=Path,
        default=Path(os.environ['OP_SOURCE_ROOT_HOST'])
        if os.environ.get('OP_SOURCE_ROOT_HOST')
        else None,
    )
    sel.add_argument('--source-alias', action='append', default=[], metavar='NAME=DIR')
    sel.add_argument('--count', type=int, default=200)
    sel.add_argument('--out', type=Path, required=True)
    exp = sub.add_parser('export')
    exp.add_argument('--api-base', required=True)
    api_auth.add_api_key_argument(exp)
    exp.add_argument('--project', required=True)
    exp.add_argument('--files', type=Path, required=True)
    stg = sub.add_parser('stage')
    stg.add_argument('--files', type=Path, required=True)
    stg.add_argument('--root', type=Path, required=True)
    stg.add_argument(
        '--sidecars', type=Path, required=True, help='the exported sidecars of the root'
    )
    stg.add_argument('--out', type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    steps: dict[str, Any] = {
        'select': select_files,
        'export': export_sidecars,
        'stage': stage_folder,
    }
    try:
        return int(steps[args.step](args))
    except (RoundtripError, ApiParityError, ApiError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
