"""Write the three research sets (T100, T300, C400) as ``<out>/<set>/{photos/, truth.json}``.

Documentation read: TextOCR annotations (CC BY 4.0) and Open Images V7 (images CC BY 2.0, the licence filter of
``scripts/bench/_eval_fetch_ch9.py::fetch_text``); COCO-Text v1.3 (annotations CC BY 4.0, ``legibility``,
``language``, ``utf8_string``, ``bbox`` in pixels).

``truth.json`` is ``{photo file: [{text, box}]}`` with boxes as fractions, the format of the kit's truth. T100 is
the kit's own 100 photos (its manifest); T300 is 300 more TextOCR validation photos picked by the kit's rule
(``pick_text_photos``, same seed) and disjoint from T100; C400 is the COCO-Text set ``ocr_text``.

Standard library only, so it runs under ``python3 -I``. Downloads send a generic client name and wait between
requests.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import score


PHOTO_URL = 'https://open-images-dataset.s3.amazonaws.com/train/{image_id}.jpg'
LICENCE = '/by/2.0/'
MIN_CHARS = 3
DELAY_S = 0.5
SEED = 0


def link_photos(src: dict[str, Path], dest: Path) -> None:
    (dest / 'photos').mkdir(parents=True, exist_ok=True)
    for name, path in src.items():
        link = dest / 'photos' / name
        if not link.exists():
            link.symlink_to(path)


def download(image_id: str, dest: Path) -> bool:
    if dest.exists():
        return True
    request = urllib.request.Request(
        PHOTO_URL.format(image_id=image_id),
        headers={'User-Agent': 'dataset-fetcher/1.0 (research)'},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:  # nosec B310  hardcoded https host
            dest.write_bytes(reply.read())
    except OSError as exc:
        print(f'skip {image_id}: {exc}', file=sys.stderr)
        return False
    time.sleep(DELAY_S)
    return True


def build_text_sets(args: argparse.Namespace, out: Path) -> None:

    people = score.load_defs(
        args.repo / 'scripts/bench/_eval_sets_people_text.py',
        {'TEXT_PHOTOS', 'MIN_WORDS', 'MIN_WORD_CHARS', 'ILLEGIBLE', 'pick_text_photos'},
        DEFAULT_SEED=SEED,
    )
    annotations = json.loads(args.textocr.read_text())
    wanted = set(annotations['imgs'])
    with args.oi_images_csv.open(newline='') as handle:
        available = {
            r['ImageID']
            for r in csv.DictReader(handle)
            if r['ImageID'] in wanted and LICENCE in r['License']
        }
    manifest = json.loads((args.t100 / 'manifest.json').read_text())['truth']['photos']
    t100 = {f[:-4] for f in manifest}
    first = people['pick_text_photos'](annotations, count=100, seed=SEED, available=available)
    same = set(first) == t100
    print(f'T100 re-picked from the available set: identical={same} ({len(set(first) & t100)}/100)')
    picked = people['pick_text_photos'](annotations, count=400, seed=SEED, available=available)
    rest = {i: w for i, w in picked.items() if i not in t100}
    t300 = dict(sorted(rest.items())[:300])
    # T100: the kit's manifest as is
    link_photos({f: args.t100 / 'photos' / f for f in manifest}, out / 'T100')
    (out / 'T100' / 'truth.json').write_text(json.dumps(manifest))
    # T300: download what is missing
    photo_dir = out / 'T300_files'
    photo_dir.mkdir(parents=True, exist_ok=True)
    got: dict[str, Path] = {}
    for image_id in t300:
        if download(image_id, photo_dir / f'{image_id}.jpg'):
            got[f'{image_id}.jpg'] = photo_dir / f'{image_id}.jpg'
    link_photos(got, out / 'T300')
    truth = {f'{i}.jpg': t300[i] for i in t300 if f'{i}.jpg' in got}
    (out / 'T300' / 'truth.json').write_text(json.dumps(truth))
    print(f'T100 {len(manifest)} photos, T300 {len(truth)} photos')


def build_coco(args: argparse.Namespace, out: Path) -> None:
    raw = json.loads((args.coco_text / 'raw' / 'COCO_Text.json').read_text())
    files = sorted(p.name for p in (args.coco_text / 'images').glob('*.jpg'))
    truth: dict[str, list[dict]] = {}
    for name in files:
        image_id = str(int(name[:-4]))
        img = raw['imgs'][image_id]
        words = []
        for ann_id in raw['imgToAnns'].get(image_id, []):
            ann = raw['anns'][str(ann_id)] if str(ann_id) in raw['anns'] else raw['anns'][ann_id]
            text = ann.get('utf8_string', '')
            if (
                ann['legibility'] != 'legible'
                or ann['language'] != 'english'
                or len(text) < MIN_CHARS
            ):
                continue
            x, y, w, h = ann['bbox']
            box = [
                x / img['width'],
                y / img['height'],
                (x + w) / img['width'],
                (y + h) / img['height'],
            ]
            words.append({'text': text, 'box': [round(v, 5) for v in box]})
        if words:
            truth[name] = words
    link_photos({f: args.coco_text / 'images' / f for f in truth}, out / 'C400')
    (out / 'C400' / 'truth.json').write_text(json.dumps(truth))
    print(f'C400 {len(truth)} photos, {sum(map(len, truth.values()))} words')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--textocr', type=Path, required=True)
    ap.add_argument('--oi-images-csv', type=Path, required=True)
    ap.add_argument('--coco-text', type=Path, required=True)
    ap.add_argument(
        '--t100', type=Path, required=True, help='the kit text set (manifest.json, photos/)'
    )
    ap.add_argument('--repo', type=Path, default=HERE.parents[2])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only', choices=['text', 'coco'], default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.only in (None, 'text'):
        build_text_sets(args, args.out)
    if args.only in (None, 'coco'):
        build_coco(args, args.out)


if __name__ == '__main__':
    main()
