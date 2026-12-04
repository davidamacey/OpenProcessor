"""What a perfect reader scores on the copy-text kit, and how often a label says what the photo does not (plan 4).

For each TextOCR set (``truth.json`` from ``sets.py``) and the raw TextOCR annotations it rebuilds the kit's
labelled lines with the kit's own ``group_lines``/``found`` (loaded by path through ``score.py``). The perfect
reader reads every TextOCR word exactly, short ones included, skips only the illegible ``.`` and serves lines
joined at a gap of g word heights (g = 1.0 is the kit's own join rule). A labelled line has a *mismatch* when a
word the set maker dropped (under three characters, or illegible) sits inside its span: the label then reads
something the photo does not say.

Run: ``python3 -I scripts/research/copy_text_ocr/kit_ceiling.py --textocr <val.json> --set T100=<dir> --set T300=<dir>``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import score


GAPS = (0.0, 0.3, 0.5, 0.75, 1.0)
SHARE = 0.5  # a word shares a line when it overlaps this much of the shorter height (the kit's SAME_LINE_OVERLAP)


def group_with_gap(words: list[dict[str, Any]], gap: float) -> list[dict[str, Any]]:
    """The kit's ``group_lines`` with another join gap (in word heights); same rule otherwise."""
    lines: list[dict[str, Any]] = []
    for word in sorted(words, key=lambda w: w['box'][0]):
        x1, y1, x2, y2 = word['box']
        for line in lines:
            lx1, ly1, lx2, ly2 = line['box']
            shared = min(y2, ly2) - max(y1, ly1)
            shorter = min(y2 - y1, ly2 - ly1)
            if shared >= SHARE * shorter and x1 - lx2 <= gap * (y2 - y1):
                line['box'] = [min(lx1, x1), min(ly1, y1), max(lx2, x2), max(ly2, y2)]
                line['text'] += f' {word["text"]}'
                break
        else:
            lines.append({'text': word['text'], 'box': list(word['box'])})
    return lines


def ceiling(truth: dict[str, list[dict]], raw: dict[str, Any]) -> dict[str, Any]:
    perfect = dict.fromkeys(GAPS, 0)
    lines_total = gapped = illegible_gapped = dropped = 0
    for file, words in truth.items():
        image_id = file[:-4]
        img = raw['imgs'][image_id]
        w_px, h_px = img['width'], img['height']
        every = []
        for ann_id in raw['imgToAnns'][image_id]:
            a = raw['anns'][ann_id]
            x, y, w, h = a['bbox']
            every.append(
                {
                    'text': a['utf8_string'],
                    'box': [x / w_px, y / h_px, (x + w) / w_px, (y + h) / h_px],
                    'kept': a['utf8_string'] != '.' and len(a['utf8_string']) >= 3,
                }
            )
        labelled = score.group_lines(words)
        lines_total += len(labelled)
        gone = [w for w in every if not w['kept']]
        dropped += len(gone)
        for line in labelled:
            lx1, ly1, lx2, ly2 = line['box']
            inside = [
                d
                for d in gone
                if d['box'][0] >= lx1 - 1e-6
                and d['box'][2] <= lx2 + 1e-6
                and min(d['box'][3], ly2) - max(d['box'][1], ly1)
                >= 0.5 * (d['box'][3] - d['box'][1])
            ]
            if inside:
                gapped += 1
                illegible_gapped += any(d['text'] == '.' for d in inside)
        readable = [{'text': w['text'], 'box': w['box']} for w in every if w['text'] != '.']
        for gap in GAPS:
            served = group_with_gap(readable, gap)
            perfect[gap] += sum(score.found(item, served) for item in labelled)
    return {
        'photos': len(truth),
        'lines': lines_total,
        'perfect_reader': {
            str(g): [perfect[g], lines_total, perfect[g] / lines_total] for g in GAPS
        },
        'label_mismatch_lines': gapped,
        'label_mismatch_rate': gapped / lines_total,
        'label_mismatch_by_illegible': illegible_gapped,
        'dropped_words': dropped,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--textocr', type=Path, required=True)
    ap.add_argument('--set', action='append', required=True, help='NAME=<set dir with truth.json>')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()

    raw = json.loads(args.textocr.read_text())
    result = {}
    for item in args.set:
        name, _, folder = item.partition('=')
        truth = json.loads((Path(folder) / 'truth.json').read_text())
        result[name] = ceiling(truth, raw)
        r = result[name]
        print(f'{name}: {r["photos"]} photos, {r["lines"]} labelled lines')
        for g, (hit, tot, share) in r['perfect_reader'].items():
            print(f'  perfect reader, join gap {g}: {hit}/{tot} = {share:.3f}')
        print(
            f'  labels that say something the photo does not: {r["label_mismatch_lines"]} '
            f'= {r["label_mismatch_rate"]:.3f} (illegible word inside: {r["label_mismatch_by_illegible"]})'
        )
    if args.out:
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
