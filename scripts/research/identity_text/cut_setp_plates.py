"""Cut the plate crops of set P from the region boxes a stack stored for a project, and write the
transcription instruction (run R7).

    python -I cut_setp_plates.py <api_base_url> <project> <out_dir> [--max 1000] [--box-state STATE]

Reads ``GET /curation/projects/{project}/regions`` (pages of items with their ``region_boxes``) and cuts each
box with ``GET /curation/projects/{project}/crops/{crop_id}/region_thumbnail?box_id=...`` (the box at its own
size). Writes ``crops/<ref>.jpg``, ``manifest.jsonl`` (``ref``, ``file``, ``taken_utc``) and ``TRANSCRIBE.md``
into ``<out_dir>``, which must lie under ``artifacts_local/research/R7/``. No crop, ref or id is tracked or
printed; only counts are.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.curation._project_worker_utils import curation_api_prefix
from scripts.research.identity_text import score


if TYPE_CHECKING:
    from collections.abc import Iterator

PAGE_LIMIT = 200
TIMEOUT_S = 60.0
MAX_PAGES = 1000

INSTRUCTION = """\
# Transcribe the plate crops (run R7)

You get a folder of small pictures, each a vehicle registration plate cut from a photo, and a file
`manifest.jsonl` whose rows have a `ref` and a `file`. For every row, read the picture and write one JSON
line to your output file:

    {"ref": "<the ref>", "text": "<the plate characters>", "legible": true}

Rules:
- Copy the characters exactly as printed: letters A to Z and digits 0 to 9 only. Leave out spaces, dashes,
  dots, stickers, state or country names and any other small print. Use capital letters.
- Two-line plates: the top line first, then the bottom line, joined without a space.
- Do not guess. If a character cannot be read, or the picture holds no plate, write
  `{"ref": "<the ref>", "text": "", "legible": false}`.
- Work each picture on its own. Do not look at another transcription, a model reading or a file name.
- One output line per manifest row, in manifest order, and nothing else in the file.
"""


def region_boxes(
    client: httpx.Client, base: str, project: str, box_state: str | None
) -> Iterator[tuple[str, str, str | None]]:
    """(crop_id, box_id, taken_utc) of every region box of the project, page by page."""
    cursor: str | None = None
    for _ in range(MAX_PAGES):
        params: dict[str, Any] = {'limit': PAGE_LIMIT}
        if cursor:
            params['cursor'] = cursor
        if box_state:
            params['box_state'] = box_state
        resp = client.get(
            f'{base}{curation_api_prefix()}/projects/{project}/regions', params=params
        )
        resp.raise_for_status()
        page = resp.json()
        for row in page['items']:
            taken = (row.get('capture') or {}).get('taken_utc')
            for box in row.get('region_boxes') or []:
                if box.get('box_id'):
                    yield row['crop_id'], box['box_id'], taken
        cursor = page.get('next_cursor')
        if not cursor:
            return
    raise RuntimeError(f'more than {MAX_PAGES} pages: refused')


def cut(
    client: httpx.Client,
    base: str,
    project: str,
    out: Path,
    boxes: list[tuple[str, str, str | None]],
) -> int:
    (out / 'crops').mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, (crop_id, box_id, taken) in enumerate(boxes):
        resp = client.get(
            f'{base}{curation_api_prefix()}/projects/{project}/crops/{crop_id}/region_thumbnail',
            params={'box_id': box_id},
        )
        resp.raise_for_status()
        ref = f'p{i:06d}'
        (out / 'crops' / f'{ref}.jpg').write_bytes(resp.content)
        manifest.append({'ref': ref, 'file': f'crops/{ref}.jpg', 'taken_utc': taken})
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in manifest))
    (out / 'TRANSCRIBE.md').write_text(INSTRUCTION)
    return len(manifest)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('base_url')
    ap.add_argument('project')
    ap.add_argument('out_dir')
    ap.add_argument('--max', type=int, default=1000, dest='max_boxes')
    ap.add_argument('--box-state', default=None)
    args = ap.parse_args(argv)
    out = score.ensure_output_path(Path(args.out_dir))
    with httpx.Client(timeout=TIMEOUT_S) as client:
        boxes = sorted(
            set(region_boxes(client, args.base_url.rstrip('/'), args.project, args.box_state))
        )
        if len(boxes) > args.max_boxes:
            boxes = sorted(random.Random(score.SEED).sample(boxes, args.max_boxes))
        n = cut(client, args.base_url.rstrip('/'), args.project, out, boxes)
    print(f'boxes found {len(boxes)}, crops written {n}')


if __name__ == '__main__':
    main()
