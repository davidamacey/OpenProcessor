"""Run RQ12: data, split, reply parsing, judge sheets, judge merge and rates for the look-up question.

Pure functions plus a small CLI (``score.py --help``). No model is called here; ``ask.py`` sends the pictures.
Definitions (registered in docs/research/lookup_eval.md before any scoring):
  right        the judges' verdict says the reply names the set's label (a "not sure" reply can still be right
               when its name is);
  wrong-sure   the reply is a valid object, says ``sure`` true and was judged not right;
  unusable     not one JSON object or no ``name``: counted as not right, never wrong-sure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import urllib.parse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.judge_stats import wilson_interval


SEED = 20261129
SETS = ('plantnet', 'landmark', 'cub')
N_TUNE = 100
BAR_RIGHT = 0.70
BAR_WRONG_SURE = 0.10
CUB_SPECIES = 20
CUB_PER_SPECIES = 5
NOT_SURE_WORDS = ('not sure', 'unsure', 'unknown', 'cannot tell', "can't tell")

DATA_ROOT_ARGS = ('plantnet_root', 'gldv2_root', 'cub_root')  # folders given on the command line


@dataclass(frozen=True)
class Item:
    key: str
    set: str
    path: Path
    label: str  # the set's label as the judge sees it
    genus: str | None = None


def _pretty(text: str) -> str:
    return text.replace('_', ' ').strip()


def plantnet_items(manifest: dict[str, Any], root: Path) -> list[Item]:
    out: list[Item] = []
    for p in manifest['photos']:
        species = _pretty(p['species'])
        file = Path(p['member']).name
        out.append(
            Item(
                f'plantnet/{p["species_id"]}/{file}',
                'plantnet',
                root / 'images' / str(p['species_id']) / file,
                species,
                species.split()[0],
            )
        )
    return out


def landmark_items(manifest: dict[str, Any], root: Path) -> list[Item]:
    out: list[Item] = []
    for lm in manifest['landmarks']:
        name = _pretty(urllib.parse.unquote(lm['category'].rsplit('Category:', 1)[-1]))
        out.extend(
            Item(
                f'landmark/{lm["landmark_id"]}/{p["id"]}',
                'landmark',
                root / 'images' / str(lm['landmark_id']) / f'{p["id"]}.jpg',
                name,
            )
            for p in lm['photos']
        )
    return out


def cub_items(root: Path, seed: int = SEED) -> list[Item]:
    """20 species chosen by the seed, 5 photos each (sorted names, then a seeded draw)."""
    classes = {}
    for line in (root / 'classes.txt').read_text().splitlines():
        num, name = line.split(maxsplit=1)
        classes[num] = name
    images = dict(line.split(maxsplit=1) for line in (root / 'images.txt').read_text().splitlines())
    by_class: dict[str, list[str]] = defaultdict(list)
    for line in (root / 'image_class_labels.txt').read_text().splitlines():
        img, cls = line.split()
        by_class[cls].append(images[img])
    rng = random.Random(f'{seed}:cub')
    out: list[Item] = []
    for cls in sorted(rng.sample(sorted(by_class), CUB_SPECIES), key=int):
        label = _pretty(classes[cls].split('.', 1)[1])
        picked = sorted(rng.sample(sorted(by_class[cls]), CUB_PER_SPECIES))
        out.extend(Item(f'cub/{rel}', 'cub', root / 'images' / rel, label) for rel in picked)
    return out


def load_items(
    plantnet_manifest: Path,
    plantnet_root: Path,
    gldv2_manifest: Path,
    gldv2_root: Path,
    cub_root: Path,
) -> list[Item]:
    return (
        plantnet_items(json.loads(plantnet_manifest.read_text()), plantnet_root)
        + landmark_items(json.loads(gldv2_manifest.read_text()), gldv2_root)
        + cub_items(cub_root)
    )


def stratified_split(
    items: list[Item], seed: int = SEED, n_tune: int = N_TUNE
) -> tuple[list[Item], list[Item]]:
    """Seeded split into ``n_tune`` tune and the rest held-out, each set keeping its share in both halves."""
    by_set: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_set[it.set].append(it)
    total = len(items)
    quotas = {s: n_tune * len(v) / total for s, v in by_set.items()}
    take = {s: int(q) for s, q in quotas.items()}
    for s in sorted(quotas, key=lambda s: (take[s] - quotas[s], s))[: n_tune - sum(take.values())]:
        take[s] += 1
    tune: list[Item] = []
    held: list[Item] = []
    for s in sorted(by_set):
        pool = sorted(by_set[s], key=lambda i: i.key)
        random.Random(f'{seed}:split:{s}').shuffle(pool)
        tune += pool[: take[s]]
        held += pool[take[s] :]
    return sorted(tune, key=lambda i: i.key), sorted(held, key=lambda i: i.key)


@dataclass(frozen=True)
class Reply:
    name: str
    scientific_name: str
    sure: bool


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith('```'):
        t = t.split('\n', 1)[-1].rsplit('```', 1)[0]
    return t.strip()


def parse_reply(text: str | None) -> Reply | None:
    """One JSON object with a non-empty ``name``; anything else is None (unusable)."""
    if not text:
        return None
    try:
        doc = json.loads(_strip_fences(text))
    except ValueError:
        return None
    if not isinstance(doc, dict):
        return None
    name = doc.get('name')
    if not isinstance(name, str) or not name.strip():
        return None
    sci = doc.get('scientific_name')
    sure = doc.get('sure')
    if isinstance(sure, str):
        sure = sure.strip().lower() == 'true'
    said_unsure = any(w in name.lower() for w in NOT_SURE_WORDS)
    return Reply(
        name.strip(), sci.strip() if isinstance(sci, str) else '', bool(sure) and not said_unsure
    )


def outcome(reply: Reply | None, right: bool | None) -> str:
    """``right`` / ``wrong_sure`` / ``wrong_unsure`` / ``unusable`` / ``unjudged`` for one photo."""
    if reply is None:
        return 'unusable'
    if right is None:
        return 'unjudged'
    if right:
        return 'right'
    return 'wrong_sure' if reply.sure else 'wrong_unsure'


def case_id(model: str, form: str, key: str) -> str:
    return hashlib.sha256(f'{model}|{form}|{key}'.encode()).hexdigest()[:12]


JUDGE_PROMPT = (
    'For each case, say whether the answer names the same thing as the label. For a plant the genus must match '
    '(species is not needed); for a bird the species or its genus; for a landmark its name (a local-language '
    'name, an older name or a part of the same site counts). Common and scientific names of the same organism '
    'match. Reply with a JSON list of {"case": id, "right": true|false}, one entry per case, nothing else.'
)


def write_judge_sheets(cases: list[dict[str, Any]], out_dir: Path, chunk: int = 50) -> list[Path]:
    """Blind sheets: no model, form or ``sure`` flag, cases shuffled by their opaque id."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = sorted(cases, key=lambda c: c['case'])
    paths = []
    for n, start in enumerate(range(0, len(cases), chunk)):
        p = out_dir / f'sheet_{n:03d}.json'
        p.write_text(
            json.dumps({'prompt': JUDGE_PROMPT, 'cases': cases[start : start + chunk]}, indent=1)
            + '\n'
        )
        paths.append(p)
    return paths


def judge_case(row: dict[str, Any], reply: Reply) -> dict[str, Any]:
    return {
        'case': case_id(row['model'], row['form'], row['key']),
        'set': row['set'],
        'label': row['label'],
        'answer': reply.name,
        'scientific_name': reply.scientific_name,
    }


def merge_judges(
    a: dict[str, bool], b: dict[str, bool], settled: dict[str, bool] | None = None
) -> tuple[dict[str, bool], list[str]]:
    """Agreeing verdicts stand; a disagreement takes the coordinator's settlement, else it is left out.

    Returns (verdicts, unsettled case ids). A case a judge skipped counts as a disagreement.
    """
    settled = settled or {}
    out: dict[str, bool] = {}
    open_cases: list[str] = []
    for cid in sorted(set(a) | set(b) | set(settled)):
        if cid in settled:
            out[cid] = settled[cid]
        elif cid in a and cid in b and a[cid] == b[cid]:
            out[cid] = a[cid]
        else:
            open_cases.append(cid)
    return out, open_cases


def rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_interval(k, n)
    return {'k': k, 'n': n, 'rate': (k / n) if n else None, 'wilson95': [lo, hi]}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rows hold ``outcome`` and ``set``. Unjudged rows are counted apart and left out of the rates."""
    counts = Counter(r['outcome'] for r in rows)
    judged = [r for r in rows if r['outcome'] != 'unjudged']
    n = len(judged)
    right = sum(r['outcome'] == 'right' for r in judged)
    wrong_sure = sum(r['outcome'] == 'wrong_sure' for r in judged)
    res: dict[str, Any] = {
        'right': rate(right, n),
        'wrong_sure': rate(wrong_sure, n),
        'counts': dict(counts),
    }
    res['by_set'] = {
        s: {
            'right': rate(
                sum(r['outcome'] == 'right' for r in judged if r['set'] == s),
                sum(r['set'] == s for r in judged),
            ),
            'wrong_sure': rate(
                sum(r['outcome'] == 'wrong_sure' for r in judged if r['set'] == s),
                sum(r['set'] == s for r in judged),
            ),
        }
        for s in SETS
    }
    return res


def bar_met(summary: dict[str, Any]) -> bool:
    """The card's bar on the held-out photos: right at least 0.70 and wrong-sure at most 0.10."""
    r, w = summary['right']['rate'], summary['wrong_sure']['rate']
    return r is not None and r >= BAR_RIGHT and w is not None and w <= BAR_WRONG_SURE


def _args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sp = sub.add_parser('split', help='print the 400-photo split (counts per set and half)')
    sp.add_argument(
        '--plantnet-manifest',
        type=Path,
        default=_REPO_ROOT / 'scripts/datasets/manifests/plantnet_subset.json',
    )
    sp.add_argument(
        '--gldv2-manifest',
        type=Path,
        default=_REPO_ROOT / 'scripts/datasets/manifests/gldv2_subset.json',
    )
    for k in DATA_ROOT_ARGS:
        sp.add_argument(f'--{k.replace("_", "-")}', type=Path, required=True)
    sj = sub.add_parser('sheets', help='write blind judge sheets from the raw replies of ask.py')
    sj.add_argument('--raw', type=Path, nargs='+', required=True)
    sj.add_argument('--out', type=Path, required=True)
    sm = sub.add_parser('merge', help='merge two judges, report rates per model, form and set')
    sm.add_argument('--raw', type=Path, nargs='+', required=True)
    sm.add_argument('--judge-a', type=Path, required=True)
    sm.add_argument('--judge-b', type=Path, required=True)
    sm.add_argument('--settled', type=Path)
    return ap.parse_args(argv)


def _load_items(a: argparse.Namespace) -> list[Item]:
    return load_items(
        a.plantnet_manifest, a.plantnet_root, a.gldv2_manifest, a.gldv2_root, a.cub_root
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def read_verdicts(path: Path) -> dict[str, bool]:
    """Judge files are JSON lists (or {"verdicts": [...]}) of {"case", "right"}; sheets may be concatenated."""
    doc = json.loads(path.read_text())
    entries = doc['verdicts'] if isinstance(doc, dict) else doc
    return {e['case']: bool(e['right']) for e in entries}


def main(argv: list[str] | None = None) -> int:
    a = _args(argv)
    if a.cmd == 'split':
        tune, held = stratified_split(_load_items(a))
        print(
            json.dumps(
                {'tune': Counter(i.set for i in tune), 'held_out': Counter(i.set for i in held)}
            )
        )
        return 0
    rows = [r for p in a.raw for r in _read_jsonl(p) if not r.get('error')]
    cases = []
    for r in rows:
        reply = parse_reply(r.get('content'))
        if reply is not None:
            cases.append(judge_case(r, reply))
    if a.cmd == 'sheets':
        paths = write_judge_sheets(cases, a.out)
        print(f'{len(cases)} cases, {len(paths)} sheets in {a.out}')
        return 0
    settled = read_verdicts(a.settled) if a.settled else None
    verdicts, open_cases = merge_judges(read_verdicts(a.judge_a), read_verdicts(a.judge_b), settled)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        reply = parse_reply(r.get('content'))
        cid = case_id(r['model'], r['form'], r['key'])
        groups[(r['model'], r['form'], r['phase'])].append(
            {'set': r['set'], 'outcome': outcome(reply, verdicts.get(cid) if reply else None)}
        )
    report = {
        f'{m}|{f}|{p}': summarise(g) | {'bar_met': bar_met(summarise(g))}
        for (m, f, p), g in sorted(groups.items())
    }
    print(json.dumps({'unsettled_disagreements': open_cases, 'results': report}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
