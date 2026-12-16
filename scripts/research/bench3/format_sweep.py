"""The format sweep against v0.7.0 (plan 08 part B, sections 5.2 to 5.5): collect each stack's answers, then judge them.

    format_sweep.py dump    --stack B|C --api-url URL --set-dir DIR --records OUT.json   (level 1: POST /analyze)
    format_sweep.py detail  --stack B|C --api-url URL --project SLUG --ids IDS.json --records OUT.json
                            [--observed OBS.json]                                      (level 2: photo detail + preview)
    format_sweep.py fullres --api-url URL --engine-metrics-url URL --project SLUG --ids IDS.json --manifest M.json
                            --records OUT.json                                         (level 3, C only: max_dim=8192)
    format_sweep.py compare --manifest M.json --b B.json --c C.json --b-previews DIR --c-previews DIR [--out R.json]
    format_sweep.py compare --dry-run                  (the report shape from canned answers; no stack, no files)

Each collector merges its part into the stack's records file (``{"stack": ..., "records": {file: record}}``); the record
layout is documented in ``format_bars``. The bars are fixed there before any run. The last stdout line of ``compare`` is
the bed's result line (``{"value": passed_files, "unit": "files", "raw": {...}}``); the exit status is 1 when any file
fails. Outputs go under ``artifacts_local/`` only (``paths.require_private_dir``). Every HTTP call has a timeout; no
stack is started or changed here (``docker/bench/three_stacks/up.sh --models full`` brings the stacks up).

Level 1 reads each answer's class by NAME (``class_name``); the class index of a stack is never carried on. An answer
the stack refused (a non-200) becomes ``{"ok": false, "status": N}``, so the bar F1 names it instead of the run dying.
The ids file maps a set file name to the image id its ingest got (the bed's L2 client, ``clients/ingest.py``); the
observed file maps a RAW's name to ``{"path", "reason", "route"}`` read from the ingest report and C's
``op_frame_engine_images_total`` / ``op_raw_decode_source_total`` counters.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx
from PIL import Image
from prometheus_client.parser import text_string_to_metric_families

from scripts.bench.api_shape import Work, analyze_params
from scripts.lib import api_auth
from scripts.research.bench3 import format_bars, paths


TIMEOUT_S = 300.0
CONFIDENCE = '0.25'
FACE_CONFIDENCE = '0.5'
MAX_DIM = format_bars.MAX_DIM
API_PREFIX = '/curation/projects'


class SweepError(RuntimeError):
    """An answer that is not usable: nothing is guessed and no record is written."""


def analyze(client: httpx.Client, photo: Path) -> dict[str, Any]:
    """Level 1: ``POST /analyze`` with the card's query; the stack's own class index is never read."""
    done = client.post(
        '/analyze',
        params={
            **analyze_params('0.8', Work(crop_vectors=True, face_vectors=True, ocr=True)),
            'confidence': CONFIDENCE,
            'face_confidence': FACE_CONFIDENCE,
        },
        files={'image': (photo.name, photo.read_bytes())},
    )
    if done.status_code != 200:
        return {'ok': False, 'status': done.status_code}
    body = done.json()
    size = body.get('image')
    if body.get('status') != 'success' or not size:
        raise SweepError(f'{photo.name}: status {body.get("status")!r}, image {size!r}')
    detections = []
    for d in body.get('detections', []):
        if not d.get('class_name'):
            raise SweepError(f'{photo.name}: a detection has no class_name')
        detections.append({'class': d['class_name'], 'box': d['box'], 'score': d['confidence']})
    ocr = body.get('ocr')
    return {
        'ok': True,
        'width': size['width'],
        'height': size['height'],
        'detections': detections,
        'faces': [
            {k: f[k] for k in ('box', 'score') if k in f}
            | ({'embedding': f['embedding']} if f.get('embedding') is not None else {})
            for f in body.get('faces', [])
        ],
        'embedding': body.get('global_embedding'),
        'ocr': None if ocr is None else list(ocr.get('texts', [])),
    }


def photo_level2(
    client: httpx.Client, project: str, image_id: str, previews: Path, name: str
) -> dict[str, Any]:
    """Level 2: the photo detail after ingest and its preview picture, kept as ``<name>.preview`` under ``previews``."""
    done = client.get(f'{API_PREFIX}/{project}/library/photos/{image_id}')
    if done.status_code != 200:
        return {'ok': False, 'status': done.status_code}
    detail = done.json()
    shot = client.get(detail['preview_url'])
    if shot.status_code != 200:
        return {'ok': False, 'status': shot.status_code, 'detail': 'preview'}
    file = f'{name}.preview'
    (previews / file).write_bytes(shot.content)
    with Image.open(io.BytesIO(shot.content)) as img:
        width, height = img.size
    ocr = detail.get('text', {})
    return {
        'ok': True,
        'width': detail['width'],
        'height': detail['height'],
        'signals': {k: {'value': v['value']} for k, v in detail['signals'].items()},
        'objects': {o['class_name']: o['count'] for o in detail['objects']},
        'face_count': len(detail['faces']),
        'ocr': [x for x in ocr.get('ocr', '').splitlines() if x] if ocr.get('available') else None,
        'preview': {'width': width, 'height': height, 'file': file},
    }


def cpu_raw_count(metrics_text: str) -> int:
    """``op_frame_engine_images{decode_route="cpu_raw"}`` summed over its other labels (plan 08 section 5.2, level 3)."""
    total = 0.0
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if (
                sample.name == 'op_frame_engine_images_total'
                and sample.labels.get('decode_route') == 'cpu_raw'
            ):
                total += sample.value
    return int(total)


def full_resolution(
    api: httpx.Client, engine: httpx.Client, project: str, image_id: str
) -> dict[str, Any]:
    """Level 3: ``max_dim=8192`` twice; the served long side and how many full decodes each request caused."""
    url = f'{API_PREFIX}/{project}/images/{image_id}/file'
    counts = [cpu_raw_count(engine.get('/metrics').text)]
    long_side = 0
    for _ in range(2):
        done = api.get(url, params={'max_dim': MAX_DIM})
        if done.status_code != 200:
            raise SweepError(f'{url} answered {done.status_code}')
        with Image.open(io.BytesIO(done.content)) as img:
            long_side = max(img.size)
        counts.append(cpu_raw_count(engine.get('/metrics').text))
    return {
        'long_side': long_side,
        'decodes_first': counts[1] - counts[0],
        'decodes_repeat': counts[2] - counts[1],
    }


def canned() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Two canned files: one equal on both stacks, one with a changed OCR line (the report shows a failed row)."""

    def side(ocr: list[str]) -> dict[str, Any]:
        return {
            'l1': {
                'ok': True,
                'width': 96,
                'height': 64,
                'detections': [{'class': 'person', 'box': [0.1, 0.1, 0.5, 0.9], 'score': 0.9}],
                'faces': [{'box': [0.2, 0.1, 0.3, 0.2], 'score': 0.9, 'embedding': [1.0, 0.0]}],
                'embedding': [0.0, 1.0],
                'ocr': ocr,
            },
            'l2': {
                'ok': True,
                'width': 96,
                'height': 64,
                'signals': {'sharpness': {'value': 0.8}},
                'preview': {'width': 96, 'height': 64, 'file': 'canned.png'},
            },
        }

    rows = [
        {'file': 'canned_ok.jpg', 'format': 'JPEG'},
        {'file': 'canned_bad.jpg', 'format': 'JPEG'},
    ]
    b = {'canned_ok.jpg': side(['STOP']), 'canned_bad.jpg': side(['STOP'])}
    c = {'canned_ok.jpg': side(['STOP']), 'canned_bad.jpg': side(['STAP'])}
    return rows, b, c


def _merge_records(path: Path, stack: str, part: dict[str, dict[str, Any]]) -> None:
    doc: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {'records': {}}
    doc['stack'] = stack
    for name, values in part.items():
        doc['records'].setdefault(name, {'file': name}).update(values)
    path.write_text(json.dumps(doc))


def _client(
    args: argparse.Namespace, url: str, transport: httpx.BaseTransport | None
) -> httpx.Client:
    return httpx.Client(
        base_url=url,
        headers=api_auth.headers_for(url, args),
        timeout=TIMEOUT_S,
        transport=transport,
    )


def _compare(args: argparse.Namespace) -> int:
    if args.dry_run:
        rows, b, c = canned()
        report = _dry_report(rows, b, c)
    else:
        rows = json.loads(args.manifest.read_text())['files']
        b = json.loads(args.b.read_text())['records']
        c = json.loads(args.c.read_text())['records']
        report = format_bars.build_report(rows, b, c, args.b_previews, args.c_previews)
    sys.stdout.write(json.dumps(report) + '\n')
    if args.out:
        paths.require_private_dir(args.out)
        args.out.write_text(json.dumps(report))
    return 1 if report['raw']['failed'] and not args.dry_run else 0


def _dry_report(rows: list[dict[str, Any]], b: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
    """The same report on canned answers, with the one canned picture written to a throwaway folder."""
    with tempfile.TemporaryDirectory(prefix='format_sweep_dry_') as tmp:
        Image.new('RGB', (96, 64), (5, 5, 5)).save(Path(tmp) / 'canned.png')
        return format_bars.build_report(rows, b, c, Path(tmp), Path(tmp))


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='what', required=True)
    for name in ('dump', 'detail', 'fullres'):
        p = sub.add_parser(name)
        p.add_argument('--api-url', required=True)
        p.add_argument('--records', type=Path, required=True)
        p.add_argument('--stack', choices=['B', 'C'], default='C')
        api_auth.add_api_key_argument(p)
        if name == 'dump':
            p.add_argument('--set-dir', type=Path, required=True)
        else:
            p.add_argument('--project', required=True)
            p.add_argument('--ids', type=Path, required=True)
        if name == 'detail':
            p.add_argument('--observed', type=Path)
        if name == 'fullres':
            p.add_argument('--engine-metrics-url', required=True)
            p.add_argument('--manifest', type=Path, required=True)
    cmp_ = sub.add_parser('compare')
    cmp_.add_argument('--dry-run', action='store_true')
    cmp_.add_argument('--manifest', type=Path)
    cmp_.add_argument('--b', type=Path)
    cmp_.add_argument('--c', type=Path)
    cmp_.add_argument('--b-previews', type=Path)
    cmp_.add_argument('--c-previews', type=Path)
    cmp_.add_argument('--out', type=Path)
    args = ap.parse_args(argv)
    if args.what == 'compare':
        needed = ('manifest', 'b', 'c', 'b_previews', 'c_previews')
        if not args.dry_run and any(getattr(args, k) is None for k in needed):
            ap.error('compare needs --manifest --b --c --b-previews --c-previews (or --dry-run)')
        return _compare(args)
    paths.require_private_dir(args.records)
    part: dict[str, dict[str, Any]] = {}
    with _client(args, args.api_url, transport) as client:
        if args.what == 'dump':
            for photo in sorted(p for p in args.set_dir.iterdir() if p.is_file()):
                part[photo.name] = {'l1': analyze(client, photo)}
        else:
            ids: dict[str, str] = json.loads(args.ids.read_text())
            if args.what == 'detail':
                observed = json.loads(args.observed.read_text()) if args.observed else {}
                for name, image_id in ids.items():
                    part[name] = {
                        'l2': photo_level2(
                            client, args.project, image_id, args.records.parent, name
                        )
                    }
                    if name in observed:
                        part[name]['hybrid'] = observed[name]
            else:
                expected = {
                    r['file']
                    for r in json.loads(args.manifest.read_text())['files']
                    if r.get('expected_path') == 'preview'
                }
                with _client(args, args.engine_metrics_url, transport) as engine:
                    for name in sorted(expected & set(ids)):
                        part[name] = {
                            'full': full_resolution(client, engine, args.project, ids[name])
                        }
    _merge_records(args.records, args.stack, part)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
