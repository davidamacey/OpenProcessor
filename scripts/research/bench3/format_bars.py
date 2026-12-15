"""The bars of the format sweep (plan 08 section 5.3), as pure functions over per-file records.

No stack, no HTTP and no clock here: ``format_sweep.py`` collects the records, this module judges them. A record of one
stack for one file holds (every key but ``file`` and ``l1`` is optional):

- ``l1``: the ``POST /analyze`` answer reduced to ``ok``, ``width``, ``height``, ``detections`` (``class`` NAME, normalised
  ``box``, ``score``), ``faces`` (``box``, ``score``, ``embedding``), the frame ``embedding`` and the OCR line texts;
- ``l2``: the photo detail after ingest: ``ok``, ``width``, ``height``, ``signals`` (``{key: {"value": ...}}``), the
  ``preview`` picture (``width``, ``height``, ``file``), and for the informational row ``objects`` (class name to count),
  ``face_count`` and ``ocr`` lines;
- C only, RAW only: ``hybrid`` (``path``, ``reason``, ``route``) and ``full`` (the level 3 ``long_side`` and the number
  of full decodes the first and the repeated request caused).

The manifest row of a file gives the expectation of a RAW: ``expected_path``, ``expected_reason``, ``developed_size``.
Class identity is the NAME; no index is read. A field one tag lacks is dropped from the comparison and named in the report
(plan 08 section 5.2, "Compatibility first").
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from scripts.research.bench3 import accuracy_equal as ae


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

Record = dict[str, Any]
Bar = dict[str, Any]

OPERATING_CONF = 0.25
FACE_MIN_SCORE = 0.55
COSINE_MIN = 0.999
SIGNAL_ABS = 0.01
SIGNAL_REL = 0.01
PSNR_MIN_DB = 40.0
MAX_DIM = 8192

BARS: dict[str, Any] = {
    'F1': 'decode: ok, same width and height',
    'F2': {'iou_min': ae.IOU_AGREE, 'conf': OPERATING_CONF, 'margin': ae.BORDERLINE},
    'F3': {'face_min_score': FACE_MIN_SCORE, 'iou_min': ae.IOU_AGREE, 'cosine_min': COSINE_MIN},
    'F4': {'cosine_min': COSINE_MIN},
    'F5': 'same multiset of OCR line texts',
    'F6': {'abs': SIGNAL_ABS, 'rel': SIGNAL_REL},
    'F7': {'psnr_min_db': PSNR_MIN_DB},
    'F9': 'RAW takes the manifest path and reason',
    'F10': {'max_dim': MAX_DIM},
}


def _result(passed: bool, detail: str = '', **extra: Any) -> Bar:
    return {'pass': passed, 'detail': detail, **extra}


def cosine(a: list[float], b: list[float]) -> float | None:
    if len(a) != len(b):
        return None
    u, v = np.asarray(a, float), np.asarray(b, float)
    norm = float(np.linalg.norm(u) * np.linalg.norm(v))
    return float(u @ v / norm) if norm else None


def psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal to noise ratio of two 8-bit pictures of the same shape; infinity when they are equal."""
    err = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float('inf') if err == 0 else 10 * float(np.log10(255.0**2 / err))


def _picture(directory: Path, name: str) -> np.ndarray:
    with Image.open(directory / name) as img:
        return np.asarray(img.convert('RGB'))


def _f1(b: Record, c: Record) -> Bar:
    lb, lc = b['l1'], c['l1']
    if not lc.get('ok'):
        return _result(False, 'C refused the decode')
    if not lb.get('ok'):
        return _result(False, 'B refused the decode')
    if (lb['width'], lb['height']) != (lc['width'], lc['height']):
        return _result(
            False, f'size {lb["width"]}x{lb["height"]} (B) against {lc["width"]}x{lc["height"]} (C)'
        )
    return _result(True)


def _f2(b: Record, c: Record) -> Bar:
    ok = ae.photo_agrees(
        b['l1']['detections'],
        c['l1']['detections'],
        ae.IOU_AGREE,
        OPERATING_CONF,
        ae.BORDERLINE,
    )
    return _result(ok, '' if ok else 'a box does not pair one to one at IoU 0.9 by class name')


def _strong_faces(side: Record) -> list[dict[str, Any]]:
    return [f for f in side['l1']['faces'] if f['score'] >= FACE_MIN_SCORE]


def _f3(b: Record, c: Record, dropped: set[str]) -> Bar:
    fb, fc = _strong_faces(b), _strong_faces(c)
    if len(fb) != len(fc):
        return _result(False, f'{len(fb)} faces (B) against {len(fc)} (C)')
    pairs = ae.match_faces(fb, fc, ae.IOU_AGREE)
    if len(pairs) != len(fb):
        return _result(False, 'a face does not match by IoU 0.9')
    worst = 1.0
    for i, j in pairs:
        eb, ec = fb[i].get('embedding'), fc[j].get('embedding')
        if eb is None or ec is None:
            dropped.add('faces.embedding')
            continue
        value = cosine(eb, ec)
        if value is None:
            return _result(False, 'the face embeddings differ in length')
        worst = min(worst, value)
    if worst < COSINE_MIN:
        return _result(False, f'face cosine {worst:.5f} is below {COSINE_MIN}', min_cosine=worst)
    return _result(True, min_cosine=worst)


def _f4(b: Record, c: Record, dropped: set[str]) -> Bar | None:
    eb, ec = b['l1'].get('embedding'), c['l1'].get('embedding')
    if eb is None or ec is None:
        dropped.add('embedding')
        return None
    value = cosine(eb, ec)
    if value is None:
        return _result(False, 'the frame embeddings differ in length')
    return _result(value >= COSINE_MIN, f'cosine {value:.5f}', cosine=value)


def _f5(b: Record, c: Record, dropped: set[str]) -> Bar | None:
    ob, oc = b['l1'].get('ocr'), c['l1'].get('ocr')
    if ob is None or oc is None:
        dropped.add('ocr')
        return None
    ok = Counter(ob) == Counter(oc)
    return _result(ok, '' if ok else 'the OCR line texts differ')


def _signal_equal(x: Any, y: Any) -> bool:
    if isinstance(x, int | float) and isinstance(y, int | float) and not isinstance(x, bool):
        return abs(x - y) <= max(SIGNAL_ABS, SIGNAL_REL * max(abs(x), abs(y)))
    return bool(x == y)


def _f6(b: Record, c: Record, dropped: set[str]) -> Bar | None:
    sb, sc = b['l2'].get('signals'), c['l2'].get('signals')
    if sb is None or sc is None:
        dropped.add('signals')
        return None
    if set(sb) != set(sc):
        return _result(False, f'signal keys differ: {sorted(set(sb) ^ set(sc))}')
    off = sorted(k for k in sb if not _signal_equal(sb[k]['value'], sc[k]['value']))
    return _result(not off, f'signals off: {off}' if off else '')


def _f7(b: Record, c: Record, b_dir: Path, c_dir: Path) -> Bar:
    pb, pc = b['l2'].get('preview'), c['l2'].get('preview')
    if pb is None or pc is None:
        return _result(False, 'a stack has no preview picture')
    if (pb['width'], pb['height']) != (pc['width'], pc['height']):
        return _result(False, 'the preview sizes differ')
    arr_b, arr_c = _picture(b_dir, pb['file']), _picture(c_dir, pc['file'])
    if arr_b.shape != arr_c.shape:
        return _result(False, 'the preview pictures differ in size')
    value = psnr_db(arr_b, arr_c)
    # JSON has no infinity: identical pictures report null
    return _result(
        value >= PSNR_MIN_DB,
        'identical' if value == float('inf') else f'PSNR {value:.2f} dB',
        psnr_db=None if value == float('inf') else value,
    )


def _f9(row: dict[str, Any], c: Record) -> Bar:
    hybrid = c.get('hybrid')
    if hybrid is None:
        return _result(False, 'C reports no hybrid path')
    want = row['expected_path']
    if hybrid['path'] != want:
        return _result(False, f'path {hybrid["path"]!r}, expected {want!r}')
    if row.get('expected_reason') is not None and hybrid['reason'] != row['expected_reason']:
        return _result(False, f'reason {hybrid["reason"]!r}, expected {row["expected_reason"]!r}')
    if want == 'preview':
        if hybrid['route'] == 'cpu_raw':
            return _result(False, 'a preview-path photo took the cpu_raw route')
        size = list(row['developed_size'])
        if [c['l2']['width'], c['l2']['height']] != size:
            return _result(False, f'width and height are not the developed size {size}')
    elif hybrid['route'] != 'cpu_raw':
        return _result(False, f'a full-decode photo took route {hybrid["route"]!r}, not cpu_raw')
    return _result(True)


def _f10(row: dict[str, Any], c: Record) -> Bar:
    full = c.get('full')
    if full is None:
        return _result(False, 'no level 3 answer')
    want = min(MAX_DIM, max(row['developed_size']))
    if full['long_side'] != want:
        return _result(False, f'served long side {full["long_side"]}, expected {want}')
    if full['decodes_first'] != 1:
        return _result(False, f'{full["decodes_first"]} full decodes on the first request, not 1')
    if full['decodes_repeat'] != 0:
        return _result(False, f'{full["decodes_repeat"]} full decodes on the repeat, not 0')
    return _result(True)


def compare_file(
    row: dict[str, Any], b: Record, c: Record, b_dir: Path, c_dir: Path
) -> dict[str, Any]:
    """Every bar that applies to one file; the file passes only when each of them passes."""
    dropped: set[str] = set()
    bars: dict[str, Bar] = {'F1': _f1(b, c)}
    if bars['F1']['pass']:
        bars['F2'] = _f2(b, c)
        bars['F3'] = _f3(b, c, dropped)
        optional = {'F4': _f4(b, c, dropped), 'F5': _f5(b, c, dropped)}
        bars |= {name: bar for name, bar in optional.items() if bar is not None}
    if b.get('l2', {}).get('ok') and c.get('l2', {}).get('ok'):
        f6 = _f6(b, c, dropped)
        if f6 is not None:
            bars['F6'] = f6
        bars['F7'] = _f7(b, c, b_dir, c_dir)
    else:
        bars['F7'] = _result(False, 'ingest did not store the photo on both stacks')
    if row.get('expected_path') is not None:
        bars['F9'] = _f9(row, c)
        if row['expected_path'] == 'preview':
            bars['F10'] = _f10(row, c)
    return {
        'file': row['file'],
        'format': row.get('format'),
        'bars': bars,
        'dropped': sorted(dropped),
        'passed': all(v['pass'] for v in bars.values()),
    }


def preview_cost(c: Record) -> dict[str, Any]:
    """Informational row (no bar): C's level 1 (full decode of the RAW) against level 2 (the embedded preview)."""
    l1, l2 = c['l1'], c['l2']
    sure = Counter(
        d['class'] for d in l1['detections'] if d['score'] >= OPERATING_CONF + ae.BORDERLINE
    )
    objects = l2.get('objects')
    ocr = l2.get('ocr')
    return {
        'objects_equal': None if objects is None else dict(sure) == objects,
        'face_count_equal': None
        if l2.get('face_count') is None
        else l2['face_count'] == len(_strong_faces(c)),
        'ocr_identical': None if ocr is None else Counter(ocr) == Counter(l1['ocr']),
        'frame_embedding_cosine': None
        if l2.get('embedding') is None or l1.get('embedding') is None
        else cosine(l1['embedding'], l2['embedding']),
    }


def build_report(
    rows: list[dict[str, Any]],
    b: dict[str, Record],
    c: dict[str, Record],
    b_dir: Path,
    c_dir: Path,
    on_file: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """The bed's result line: ``value`` is the number of passed files; ``raw`` keeps every row as evidence."""
    results: list[dict[str, Any]] = []
    info: dict[str, Any] = {}
    for row in rows:
        name = row['file']
        if name not in b or name not in c:
            missing = 'B' if name not in b else 'C'
            results.append(
                {
                    'file': name,
                    'format': row.get('format'),
                    'bars': {'present': _result(False, f'no record from stack {missing}')},
                    'dropped': [],
                    'passed': False,
                }
            )
            continue
        result = compare_file(row, b[name], c[name], b_dir, c_dir)
        results.append(result)
        if row.get('expected_path') == 'preview' and 'objects' in c[name].get('l2', {}):
            info[name] = preview_cost(c[name])
        if on_file:
            on_file(result)
    failed = [
        {'file': r['file'], 'bars': sorted(k for k, v in r['bars'].items() if not v['pass'])}
        for r in results
        if not r['passed']
    ]
    return {
        'value': sum(r['passed'] for r in results),
        'unit': 'files',
        'raw': {
            'files': len(results),
            'failed': failed,
            'bars': BARS,
            'dropped_fields': sorted({d for r in results for d in r['dropped']}),
            'rows': results,
            'preview_cost': info,
        },
    }
