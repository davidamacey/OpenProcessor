"""G5 sub-bars of an encoder switch, through the product's HTTP API only (chapter 6 gate).

The gate switches the install's encoder itself (the installer re-run, the re-embed; see ``core_encoder_check.py``
for the core routes). This tool is called around that switch:

    library_eval_encoder_switch.py --api URL --project SLUG prepare --profile NAME --state FILE --source-dir DIR [--api-folder PATH]
    library_eval_encoder_switch.py --api URL --project SLUG verify  --state FILE [--expect promoted|blocked]

``prepare`` (before the switch) activates the stored region profile ``--profile`` on the workspace (unless it is
already active), then edits the class of one box of the library (``PUT /crops/{crop_id}/label``, a
class other than its own), records the edit in ``--state``, writes one unreadable ``.jpg`` into ``--source-dir`` and runs
the library's folder source whose ``folder`` is ``--api-folder`` (default ``--source-dir``; the path the API sees)
through ``POST /ingest/sources/{id}/run``. It fails when that run reports no unreadable or failed file.

``verify`` (after the switch and re-embed) with ``--expect promoted`` (default) checks, from ``GET {L}/encoder``,
``GET /embedding/spaces``, ``GET {L}/`` and ``GET /regions``: the state is ``ready`` on the install's encoder; the
edited box keeps its class and its item has the state ``embedded`` in every primary item space; the primary frame space
holds a vector for every photo and the primary box space holds some (a promote is complete). With ``--expect blocked`` it
checks the other outcome of a build that had a failed photo: the state is ``failed``, the library still answers
with its old encoder, and the served reason names the cause. Per-box vectors are served only as a count per space
(``docs_with_vector``) and the item's state per space (``embedding_states``): no route serves one box's vector.

Exit codes: 0 every bar held, 1 a bar failed (each printed), 8 a state the test needs is missing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_api import (
    EXIT_BARS_MISSED,
    EXIT_PRECONDITION,
    TERMINAL,
    HttpApi,
    paged,
    refuse,
)
from scripts.lib import api_auth


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from scripts.bench._eval_api import Api, Reader

UNREADABLE_NAME: Final = 'unreadable_g5.jpg'
UNREADABLE_BYTES: Final = b'not a jpeg: injected by library_eval_encoder_switch.py\n'
SOURCE_NAME: Final = 'g5-unreadable'
RUN_TIMEOUT_S: Final = 600.0
RUN_POLL_S: Final = 2.0
LOOKUP_PAGE: Final = 100


class PreconditionError(RuntimeError):
    """The library lacks what the test needs (a labelled box, a second class, a source)."""


def pick_edit(
    rows: Sequence[Mapping[str, Any]], classes: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The first row with a class and a class of the project other than it: what to edit, as recorded."""
    for row in rows:
        current = row.get('class_name')
        if not current or not row.get('crop_id'):
            continue
        other = next((c for c in classes if c['class_name'] != current), None)
        if other is not None:
            return {
                'crop_id': row['crop_id'],
                'image_id': row['image_id'],
                'class_name': other['class_name'],
                'class_id': other['class_id'],
            }
    raise PreconditionError('no box with a class and a second class to move it to: nothing to edit')


def unreadable_failures(run: Mapping[str, Any]) -> list[str]:
    """The failures of the scan bar: the run must report the injected file as unreadable or failed."""
    progress = run['progress']
    if progress.get('unreadable') or progress.get('failed'):
        return []
    return [f'the scan (status {run["status"]}) reported no unreadable or failed file: {progress}']


def _primary(spaces: Sequence[Mapping[str, Any]], target: str) -> list[Mapping[str, Any]]:
    return [s for s in spaces if s['target'] == target and s['role'] == 'primary']


def promoted_failures(
    encoder: Mapping[str, Any],
    spaces: Sequence[Mapping[str, Any]],
    photos: int,
    record: Mapping[str, Any],
    row: Mapping[str, Any] | None,
) -> list[str]:
    """The failures of the promoted outcome (empty when every sub-bar holds)."""
    found: list[str] = []
    if encoder['state'] != 'ready' or encoder['encoder'] != encoder['install_encoder']:
        found.append(
            f'library is {encoder["encoder"]!r} in state {encoder["state"]!r}, install serves '
            f'{encoder["install_encoder"]!r}: {encoder["reason"]}'
        )
    frame = _primary(spaces, 'frame')
    if not frame or any((s['docs_with_vector'] or 0) != photos for s in frame):
        found.append(
            f'a primary frame space does not hold a vector for all {photos} photos: {frame}'
        )
    box = _primary(spaces, 'box')
    if not box or any(not s['docs_with_vector'] for s in box):
        found.append(f'a primary box space holds no vector: {box}')
    if row is None:
        return [*found, f'the edited box {record["crop_id"]} is not in the library any more']
    if row.get('class_name') != record['class_name']:
        found.append(
            f'edited box has class {row.get("class_name")!r}, was set to {record["class_name"]!r}'
        )
    items = _primary(spaces, 'item')
    states = row.get('embedding_states') or {}
    missing = [s['space_key'] for s in items if states.get(s['space_key']) != 'embedded']
    if not items or missing:
        found.append(
            f'edited box has no vector in item space(s) {missing or "(none primary)"}: {states}'
        )
    return found


def blocked_failures(encoder: Mapping[str, Any]) -> list[str]:
    """The failures of the blocked outcome: failed, still on the old encoder, with a served reason."""
    found: list[str] = []
    if encoder['state'] != 'failed':
        found.append(f'state is {encoder["state"]!r}, not "failed": the promote was not blocked')
    if encoder['encoder'] == encoder['install_encoder']:
        found.append(f'library already answers with the install encoder {encoder["encoder"]!r}')
    if not str(encoder.get('reason') or '').strip():
        found.append('no reason is served for the blocked promote')
    return found


def _classes(api: Reader) -> list[dict[str, Any]]:
    return list(api.get('/classes')['classes'])


def activate_profile(api: Any, name: str) -> None:
    """Activate the stored region profile ``name`` on the workspace unless it is already active; a box
    edit needs an active profile (``PUT /region_profiles/{name}/activate``, optimistic on the old one)."""
    current = api.get('/region_profiles/active')
    active = current['active'] if current.get('source') == 'stored' else None
    if active is not None and active['name'] == name:
        return
    api.post(
        f'/region_profiles/{name}/activate',
        {'revision': api.get(f'/region_profiles/{name}')['revision'], 'expected_active': active},
    )


def prepare_edit(api: Any) -> dict[str, Any]:
    """Move one box to another class by the label route and return what was set."""
    rows = list(paged(api, '/regions', 'items', limit=LOOKUP_PAGE, max_pages=3))
    record = pick_edit(rows, _classes(api))
    api.put(
        f'/crops/{record["crop_id"]}/label',
        {'class_id': record['class_id'], 'label_source': 'human'},
    )
    return record


def _source(api: Api, folder: str) -> dict[str, Any]:
    listed = api.get('/ingest/sources')['items']
    found = next((s for s in listed if s.get('folder') == folder), None)
    if found is not None:
        return dict(found)
    created: dict[str, Any] = api.post(
        '/ingest/sources', {'name': SOURCE_NAME, 'backend': 'folder', 'folder': folder}
    )
    return created


def scan_run(api: Any, folder: str, timeout_s: float = RUN_TIMEOUT_S) -> dict[str, Any]:
    """Run the folder's source and wait (bounded) for its bulk run to end; return the run."""
    started = api.post(f'/ingest/sources/{_source(api, folder)["source_id"]}/run', {})
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        run: dict[str, Any] = api.get(f'/ingest/bulk/{started["run_id"]}')
        if run['status'] in TERMINAL:
            return run
        time.sleep(RUN_POLL_S)
    raise SystemExit(f'the scan did not end within {timeout_s:.0f} s')


def find_row(api: Reader, record: Mapping[str, Any]) -> dict[str, Any] | None:
    """The region row of the recorded box (looked up by its photo)."""
    for row in paged(api, '/regions', 'items', limit=LOOKUP_PAGE, image_id=record['image_id']):
        if row['crop_id'] == record['crop_id']:
            return dict(row)
    return None


def run_prepare(api: Any, state: Path, source_dir: Path, api_folder: str, profile: str) -> int:
    activate_profile(api, profile)
    record = prepare_edit(api)
    (source_dir / UNREADABLE_NAME).write_bytes(UNREADABLE_BYTES)
    run = scan_run(api, api_folder)
    state.write_text(json.dumps({'edit': record, 'scan': run['progress']}, indent=2))
    print(
        f'edited box {record["crop_id"]} to {record["class_name"]!r}; scan progress {run["progress"]}'
    )
    failures = unreadable_failures(run)
    for line in failures:
        print(f'FAIL {line}')
    return EXIT_BARS_MISSED if failures else 0


def run_verify(api: Any, state: Path, expect: str) -> int:
    encoder = api.get('/library/encoder')
    if expect == 'blocked':
        failures = blocked_failures(encoder)
    else:
        record = json.loads(state.read_text())['edit']
        spaces = api.get('/embedding/spaces')['spaces']
        photos = api.get('/library')['photos_total']
        failures = promoted_failures(encoder, spaces, photos, record, find_row(api, record))
    print(
        f'encoder {encoder["encoder"]} state {encoder["state"]} (install {encoder["install_encoder"]})'
    )
    for line in failures:
        print(f'FAIL {line}')
    return EXIT_BARS_MISSED if failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--api', default='http://127.0.0.1:4603')
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--project', required=True)
    sub = ap.add_subparsers(dest='cmd', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--state', type=Path, required=True)
    prep.add_argument('--source-dir', type=Path, required=True)
    prep.add_argument('--profile', required=True, help='stored region profile to activate first')
    prep.add_argument('--api-folder', help='the folder as the API sees it (default: --source-dir)')
    ver = sub.add_parser('verify')
    ver.add_argument('--state', type=Path, required=True)
    ver.add_argument('--expect', choices=('promoted', 'blocked'), default='promoted')
    args = ap.parse_args(argv)
    api = HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args))
    try:
        if args.cmd == 'prepare':
            return run_prepare(
                api,
                args.state,
                args.source_dir,
                args.api_folder or str(args.source_dir),
                args.profile,
            )
        return run_verify(api, args.state, args.expect)
    except PreconditionError as exc:
        refuse(str(exc))
    except httpx.HTTPError as exc:
        print(f'API error: {exc}', file=sys.stderr)
        return EXIT_PRECONDITION


if __name__ == '__main__':
    sys.exit(main())
