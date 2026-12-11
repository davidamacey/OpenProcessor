#!/usr/bin/env python3
"""Quality probes of the Immich comparison, the same queries against both apps (T3, T4, T5, T7).

    PY=<repo>/.venv/bin/python
    export OP_CMP_DATA_ROOT=<public sets> OP_CMP_WORK_DIR=<scratch of immich_cmp.py>
    # Immich (stack of immich_cmp.py, processed and kept up):
    $PY -m scripts.bench.immich_compare.quality t5 --app immich --set s2 --out runs/q_immich_t5.jsonl
    # ours (a processed comparison project):
    $PY -m scripts.bench.immich_compare.quality t5 --app op --set s2 --base-url URL --key-file FILE \
        --project cmp-s2-r1 --folder <the set as the API sees it> --out runs/q_op_t5.jsonl
    # also: t3 (thumbnail and preview bytes and SSIM on 200 photos), t7 (OCR words, set s6),
    #       t4 (people against LFW identities, set s4); --limit N for a short dry run

T5 (COCO val2017, official ``captions_val2017.json`` and ``instances_val2017.json``): one query per photo, its
first caption (lowest annotation id), recall@1/5/10; the 80 classes as "a photo of a {class}", precision@10
against the instances; latency per query at 1 client (every query) and at 8 clients (the first 400).
T7 (COCO-Text C400 truth, the rule of ``scripts/research/copy_text_ocr/sets.py``: legible, English, 3+
characters): 100 words (seed 0, letters only, 4+ characters), hit@10, recall@20 and precision@10 by
case-insensitive substring of the photo's truth words. T4 (LFW ``labels.jsonl``): every photo takes the person
with the most photos among the people it is in; pairwise precision, recall and F1, B-cubed, people per identity
(identities with 3+ photos, and all), photos in no person.
T3: 200 photos (seed 0): bytes, size and SSIM (Gaussian window, Wang et al. 2004, on luma) of each app's
thumbnail and preview against a Lanczos resize of the original to the same size.
Rows: one per query or photo in ``--out``, then one ``summary`` row; the summary is printed.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.immich_compare import cmpkit
from scripts.curation._project_worker_utils import curation_api_prefix
from scripts.lib import api_auth


#: Truth files, under the data root.
COCO_ANN_SUB = 'coco_val2017/annotations'
COCO_TEXT_SUB = 'ocr_text/raw/COCO_Text.json'
LFW_LABELS_SUB = 'eval_faces/lfw/labels.jsonl'
IMMICH_BASE = 'http://127.0.0.1:2383/api'
IMMICH_PROJECT = 'immich-cmp'
TOP_K = 20
CONCURRENT_CLIENTS = 8
CONCURRENT_QUERIES = 400
OCR_WORDS = 100
THUMB_SAMPLE = 200
SEED = 0


class Immich:
    name = 'immich'

    def __init__(self, set_name: str, stack_dir: Path) -> None:
        self.prefix = f'/mnt/bench/{set_name}/'
        key = (stack_dir / 'key').read_text().strip()
        self.http = httpx.Client(base_url=IMMICH_BASE, headers={'x-api-key': key}, timeout=120)
        self.db = cmpkit.container_of(IMMICH_PROJECT, 'database')
        rows = cmpkit.psql(
            self.db, 'select id, "originalPath" from asset where "deletedAt" is null;'
        )
        self.rel = {i: p.removeprefix(self.prefix) for i, p in rows}
        self.ids = {r: i for i, r in self.rel.items()}

    def _items(self, reply: httpx.Response) -> list[str]:
        items = reply.raise_for_status().json()['assets']['items']
        return [a['originalPath'].removeprefix(self.prefix) for a in items]

    def search(self, text: str, k: int) -> list[str]:
        return self._items(self.http.post('/search/smart', json={'query': text, 'size': k}))

    def ocr(self, word: str, k: int) -> list[str]:
        body = {'filter': {'ocr': {'matches': word}}, 'size': k}
        return self._items(self.http.post('/search/metadata', json=body))

    def rendition(self, rel: str, kind: str) -> bytes:
        size = 'thumbnail' if kind == 'thumbnail' else 'preview'
        reply = self.http.get(f'/assets/{self.ids[rel]}/thumbnail', params={'size': size})
        return reply.raise_for_status().content

    def people(self) -> list[tuple[str, str | None]]:
        rows = cmpkit.psql(
            self.db,
            'select a."originalPath", coalesce(f."personGroupId"::text, \'\') from asset_face f '
            'join asset a on a.id = f."assetId" where f."deletedAt" is null and a."deletedAt" is null;',
        )
        return [(p.removeprefix(self.prefix), person or None) for p, person in rows]


class Op:
    name = 'openprocessor'

    def __init__(self, args: argparse.Namespace) -> None:
        key = args.key_file.read_text().strip()
        self.http = httpx.Client(
            base_url=args.base_url,
            headers=api_auth.auth_headers(api_auth.ApiKey(key), args.base_url),
            timeout=120,
        )
        self.base = f'{curation_api_prefix()}/projects/{args.project}'
        # Every photo of the project (a filter-only search lists the grid; a search with no words and no filter
        # ranks nothing), then each photo's file name (``PhotoDetail.file_name``) mapped to its path in the set.
        # ``POST .../ingest/path_lookup`` does not know folder-ingested photos (their key is a store key).
        host = args.hosts[args.set]
        by_name = {
            p.name: str(p.relative_to(host))
            for p in host.rglob('*')
            if p.suffix.lower() in cmpkit.PHOTO_EXTENSIONS
        }
        tiles = self._paged(
            f'{self.base}/library/search', 'photos', {'media_kind': 'photo', 'limit': 200}
        )
        ids = [t['image_id'] for t in tiles]

        def name_of(image_id: str) -> tuple[str, str]:
            detail = (
                self.http.get(f'{self.base}/library/photos/{image_id}').raise_for_status().json()
            )
            return image_id, detail['file_name']

        with ThreadPoolExecutor(CONCURRENT_CLIENTS) as pool:
            names = list(pool.map(name_of, ids))
        self.rel = {i: by_name.get(n, f'?{n}') for i, n in names}
        if not self.rel:
            raise SystemExit(f'project {args.project} lists no photos')
        self.ids = {r: i for i, r in self.rel.items()}

    def _tiles(self, params: dict[str, Any]) -> list[str]:
        reply = self.http.get(f'{self.base}/library/search', params=params).raise_for_status()
        return [self.rel.get(t['image_id'], f'?{t["image_id"]}') for t in reply.json()['photos']]

    def search(self, text: str, k: int) -> list[str]:
        return self._tiles({'q': text, 'limit': k})

    def ocr(self, word: str, k: int) -> list[str]:
        return self._tiles({'text': word, 'limit': k})

    def rendition(self, rel: str, kind: str) -> bytes:
        image_id = self.ids[rel]
        path = (
            f'{self.base}/images/{image_id}/thumbnail'
            if kind == 'thumbnail'
            else f'{self.base}/library/photos/{image_id}/preview'
        )
        return self.http.get(path).raise_for_status().content

    def _paged(self, path: str, field: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cursor = None
        for _ in range(10_000):
            page = self.http.get(path, params={**params, **({'cursor': cursor} if cursor else {})})
            body = page.raise_for_status().json()
            out += body[field]
            cursor = body.get('next_cursor')
            if not cursor:
                return out
        raise SystemExit(f'{path}: more than 10,000 pages')

    def grouping(self) -> dict[str, Any]:
        """The app's own grouping state (faces, unheld faces, last full run, thresholds, face model). T4 starts
        no grouping: the bulk run's end starts the full run itself (``people.chain.start_after_run``) and
        ``op_cmp`` T2 waits for it, as Immich's facialRecognition queue runs inside its T2."""
        return cmpkit.json_object(
            self.http.get(f'{self.base}/library/people/grouping/status').raise_for_status()
        )

    def people(self) -> list[tuple[str, str | None]]:
        people = self._paged(
            f'{self.base}/library/people', 'people', {'limit': 200, 'include_hidden': True}
        )
        pairs = []
        for person in people:
            photos = self._paged(
                f'{self.base}/library/people/{person["person_id"]}/photos', 'photos', {'limit': 200}
            )
            pairs += [
                (self.rel.get(p['image_id'], p['image_id']), person['person_id']) for p in photos
            ]
        return pairs


def latency_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {'median_ms': None, 'p95_ms': None}
    ordered = sorted(values)
    return {
        'median_ms': round(statistics.median(ordered) * 1000, 1),
        'p95_ms': round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] * 1000, 1),
    }


def timed(fn: Any, *a: Any) -> tuple[list[str], float]:
    started = time.perf_counter()
    result = fn(*a)
    return result, time.perf_counter() - started


def t5(app: Any, args: argparse.Namespace, out: cmpkit.Jsonl) -> dict[str, Any]:
    captions = json.loads((args.data_root / COCO_ANN_SUB / 'captions_val2017.json').read_text())
    instances = json.loads((args.data_root / COCO_ANN_SUB / 'instances_val2017.json').read_text())
    files = {img['id']: img['file_name'] for img in captions['images']}
    first: dict[int, tuple[int, str]] = {}
    for ann in captions['annotations']:
        if ann['image_id'] not in first or ann['id'] < first[ann['image_id']][0]:
            first[ann['image_id']] = (ann['id'], ann['caption'].strip())
    queries = sorted((files[i], text) for i, (_a, text) in first.items())[: args.limit]
    warm_s = timed(app.search, 'a photo', TOP_K)[
        1
    ]  # model load and graph build, not a query's latency
    hits: Counter[int] = Counter()
    lat1 = []
    for truth, text in queries:
        got, seconds = timed(app.search, text, TOP_K)
        lat1.append(seconds)
        rank = got.index(truth) + 1 if truth in got else None
        for k in (1, 5, 10, 20):
            hits[k] += rank is not None and rank <= k
        out.write({'measure': 'T5', 'kind': 'caption', 'query': text, 'truth': truth, 'rank': rank,
                   'top': got, 'latency_s': round(seconds, 4)})  # fmt: skip
    names = {c['id']: c['name'] for c in instances['categories']}
    holders: dict[str, set[str]] = defaultdict(set)
    for ann in instances['annotations']:
        holders[names[ann['category_id']]].add(files[ann['image_id']])
    precision = []
    for name in sorted(names.values())[: args.limit]:
        got, seconds = timed(app.search, f'a photo of a {name}', TOP_K)
        p10 = sum(g in holders[name] for g in got[:10]) / 10
        precision.append(p10)
        out.write({'measure': 'T5', 'kind': 'class', 'query': name, 'p_at_10': p10, 'returned': len(got),
                   'top': got, 'latency_s': round(seconds, 4)})  # fmt: skip
    sample = [text for _t, text in queries[:CONCURRENT_QUERIES]]
    with ThreadPoolExecutor(CONCURRENT_CLIENTS) as pool:
        lat8 = [s for _r, s in pool.map(lambda q: timed(app.search, q, TOP_K), sample)]
    n = len(queries)
    return {
        'measure': 'T5', 'kind': 'summary', 'app': app.name, 'queries': n,
        **{f'recall_at_{k}': round(hits[k] / n, 4) for k in (1, 5, 10, 20)},
        'class_queries': len(precision),
        'class_p_at_10_mean': round(sum(precision) / len(precision), 4) if precision else None,
        'latency_1_client': latency_stats(lat1), 'latency_8_clients': latency_stats(lat8),
        'warmup_query_s': round(warm_s, 3),
    }  # fmt: skip


def coco_text_truth(args: argparse.Namespace) -> dict[str, list[str]]:
    raw = json.loads((args.data_root / COCO_TEXT_SUB).read_text())
    truth: dict[str, list[str]] = {}
    for path in sorted(args.hosts['s6'].glob('*.jpg')):
        image_id = str(int(path.stem))
        words = []
        for ann_id in raw['imgToAnns'].get(image_id, []):
            ann = raw['anns'][str(ann_id)]
            text = ann.get('utf8_string', '')
            if ann['legibility'] == 'legible' and ann['language'] == 'english' and len(text) >= 3:
                words.append(text)
        if words:
            truth[path.name] = words
    return truth


def t7(app: Any, args: argparse.Namespace, out: cmpkit.Jsonl) -> dict[str, Any]:
    truth = coco_text_truth(args)
    vocab = sorted(
        {w.lower() for words in truth.values() for w in words if re.fullmatch(r'[A-Za-z]{4,}', w)}
    )
    words = sorted(random.Random(SEED).sample(vocab, min(OCR_WORDS, len(vocab))))[: args.limit]
    lower = {photo: ' '.join(ws).lower() for photo, ws in truth.items()}
    warm_s = timed(app.ocr, 'the', TOP_K)[1]
    hit10 = recall20 = p10 = 0.0
    lat = []
    for word in words:
        holders = {photo for photo, text in lower.items() if word in text}
        got, seconds = timed(app.ocr, word, TOP_K)
        lat.append(seconds)
        h = any(g in holders for g in got[:10])
        r = len(holders & set(got)) / len(holders)
        p = sum(g in holders for g in got[:10]) / max(1, min(10, len(got))) if got else 0.0
        hit10 += h
        recall20 += r
        p10 += p
        out.write({'measure': 'T7', 'word': word, 'holders': sorted(holders), 'top': got, 'hit_at_10': h,
                   'recall_at_20': round(r, 4), 'precision_at_10': round(p, 4), 'latency_s': round(seconds, 4)})  # fmt: skip
    n = len(words)
    return {
        'measure': 'T7', 'kind': 'summary', 'app': app.name, 'words': n, 'photos_with_truth': len(truth),
        'hit_at_10': round(hit10 / n, 4), 'recall_at_20': round(recall20 / n, 4),
        'precision_at_10': round(p10 / n, 4), 'latency_1_client': latency_stats(lat), 'warmup_query_s': round(warm_s, 3),
    }  # fmt: skip


def pair_scores(pred: dict[str, str], gold: dict[str, str]) -> dict[str, float | None]:
    """Pairwise precision, recall, F1 and B-cubed over the photos both maps hold."""
    items = [i for i in pred if i in gold]
    by_pred: dict[str, set[str]] = defaultdict(set)
    by_gold: dict[str, set[str]] = defaultdict(set)
    for i in items:
        by_pred[pred[i]].add(i)
        by_gold[gold[i]].add(i)

    def pairs(groups: dict[str, set[str]]) -> int:
        return sum(len(g) * (len(g) - 1) // 2 for g in groups.values())

    together = Counter((pred[i], gold[i]) for i in items)
    tp = sum(c * (c - 1) // 2 for c in together.values())
    pp, gp = pairs(by_pred), pairs(by_gold)
    precision = tp / pp if pp else 0.0
    recall = tp / gp if gp else 0.0
    bp = (
        sum(together[(pred[i], gold[i])] / len(by_pred[pred[i]]) for i in items) / len(items)
        if items
        else 0
    )
    br = (
        sum(together[(pred[i], gold[i])] / len(by_gold[gold[i]]) for i in items) / len(items)
        if items
        else 0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        'photos': len(items), 'pair_precision': round(precision, 4), 'pair_recall': round(recall, 4),
        'pair_f1': round(f1, 4), 'bcubed_precision': round(bp, 4), 'bcubed_recall': round(br, 4),
        'people_per_identity': round(
            statistics.mean(len({pred[i] for i in g}) for g in by_gold.values()), 3
        ) if by_gold else None,
    }  # fmt: skip


def t4(app: Any, args: argparse.Namespace, out: cmpkit.Jsonl) -> dict[str, Any]:
    gold_all = {}
    for line in (args.data_root / LFW_LABELS_SUB).read_text().splitlines():
        row = json.loads(line)
        gold_all[row['path'].removeprefix('images/')] = row['identity']
    pairs = app.people()
    size = Counter(person for _p, person in pairs if person)
    members: dict[str, list[str]] = defaultdict(list)
    for photo, person in pairs:
        if person:
            members[photo].append(person)
    pred = {photo: max(people, key=lambda p: (size[p], p)) for photo, people in members.items()}
    counts = Counter(gold_all.values())
    gold3 = {p: i for p, i in gold_all.items() if counts[i] >= 3}
    summary = {
        'measure': 'T4', 'kind': 'summary', 'app': app.name, 'photos': len(gold_all),
        'faces_listed': len(pairs), 'people': len(size), 'people_3plus': sum(1 for v in size.values() if v >= 3),
        'photos_in_a_person': len(pred), 'photos_in_no_person': len(set(gold_all) - set(pred)),
        'all_identities': pair_scores(pred, gold_all), 'identities_3plus': pair_scores(pred, gold3),
    }  # fmt: skip
    if hasattr(app, 'grouping'):
        summary['grouping_status'] = app.grouping()
    out.write({'measure': 'T4', 'kind': 'assignments', 'pred': pred})
    return summary


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2, sigma = (0.01 * 255) ** 2, (0.03 * 255) ** 2, 1.5
    mu_a, mu_b = gaussian_filter(a, sigma), gaussian_filter(b, sigma)
    var_a = gaussian_filter(a * a, sigma) - mu_a**2
    var_b = gaussian_filter(b * b, sigma) - mu_b**2
    cov = gaussian_filter(a * b, sigma) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    return float((num / den).mean())


def t3(app: Any, args: argparse.Namespace, out: cmpkit.Jsonl) -> dict[str, Any]:
    host = args.hosts[args.set]
    rels = sorted(app.ids)
    sample = sorted(random.Random(SEED).sample(rels, min(THUMB_SAMPLE, len(rels))))[: args.limit]
    agg: dict[str, dict[str, list[float]]] = {
        k: defaultdict(list) for k in ('thumbnail', 'preview')
    }
    for rel in sample:
        with Image.open(host / rel) as opened:
            original = ImageOps.exif_transpose(opened).convert('L')
            for kind in ('thumbnail', 'preview'):
                data = app.rendition(rel, kind)
                with Image.open(io.BytesIO(data)) as made:
                    luma = made.convert('L')
                    ref = original.resize(luma.size, Image.Resampling.LANCZOS)
                    score = ssim(np.asarray(luma), np.asarray(ref))
                    row = {'measure': 'T3', 'photo': rel, 'kind': kind, 'bytes': len(data),
                           'format': made.format, 'size': list(luma.size), 'ssim': round(score, 4)}  # fmt: skip
                out.write(row)
                agg[kind]['bytes'].append(len(data))
                agg[kind]['ssim'].append(score)
                agg[kind]['long_edge'].append(max(luma.size))
    return {
        'measure': 'T3', 'kind': 'summary', 'app': app.name, 'photos': len(sample),
        **{kind: {'bytes_mean': round(statistics.mean(v['bytes'])), 'ssim_mean': round(statistics.mean(v['ssim']), 4),
                  'long_edge_median': statistics.median(v['long_edge'])} for kind, v in agg.items() if v['bytes']},
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('measure', choices=['t3', 't4', 't5', 't7'])
    parser.add_argument('--app', required=True, choices=['immich', 'op'])
    parser.add_argument('--set', required=True, choices=sorted(cmpkit.SET_NAMES))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, help='only the first N queries or photos (dry runs)')
    parser.add_argument('--base-url', help='op: the API root')
    parser.add_argument('--key-file', type=Path, help='op: the API key file')
    parser.add_argument('--project', help='op: the comparison project slug')
    parser.add_argument('--folder', help='op: the set folder as the API sees it')
    cmpkit.add_location_arguments(parser, work=True)
    args = parser.parse_args(argv)
    args.data_root = cmpkit.location(args.data_root, '--data-root')
    work = cmpkit.location(args.work_dir, '--work-dir')
    args.hosts = cmpkit.set_dirs(args.data_root, work)
    if args.app == 'op' and not all((args.base_url, args.key_file, args.project, args.folder)):
        parser.error('--app op needs --base-url, --key-file, --project and --folder')
    app = Immich(args.set, work / 'stack') if args.app == 'immich' else Op(args)
    out = cmpkit.Jsonl(args.out)
    summary = {'t3': t3, 't4': t4, 't5': t5, 't7': t7}[args.measure](app, args, out)
    summary.update(set=args.set, at=cmpkit.now_iso(), project=getattr(args, 'project', None))
    out.write(summary)
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    sys.exit(main())
