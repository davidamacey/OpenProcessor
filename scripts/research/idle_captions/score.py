"""Run RQ6: queries, words lists in PostgreSQL, fusion and the paired gain, for the idle-caption question.

Stages (``score.py <stage> --help``): ``prepare`` (CPU: the photo list and the two query sets), ``embed`` (vectors of
one encoder from a running product API), ``load`` (research database: photos, captions, queries, the word shapes),
``rank`` (the words lists, ``websearch_to_tsquery`` + ``ts_rank_cd`` as the product reads them), ``score`` (CPU:
meaning lists, reciprocal-rank fusion, recall, the paired interval, the bar). Registered in
docs/research/idle_captions_eval.md before any scoring.

Reused: the research-database plumbing of run R3 (``scripts/research/hybrid_search``), the Wilson
interval of ``judge_stats``. The interval of a gain is ``scipy.stats.bootstrap`` (paired, percentile, 10,000
resamples): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html . The words lists are
PostgreSQL 18 text search: https://www.postgresql.org/docs/18/textsearch-controls.html (``websearch_to_tsquery``,
``ts_rank_cd``, ``setweight``; an unlabelled lexeme has weight D).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.hybrid_search.load_postgres import _copy_text, run_psql
from scripts.research.judge_stats import wilson_interval


SEED = 20261129
RRF_K = 60
DEPTH = 100
KS = (1, 5, 10)
RESAMPLES = 10_000
BAR_GAIN = 0.05
PHRASE_MIN, PHRASE_MAX = 2, 4
CAPTIONS_MEMBER = 'captions.jsonl'
_WORD = re.compile(r'[a-z0-9]+')
_CONFIG = re.compile(r'^[a-z_][a-z0-9_]*$')
_SOURCE = re.compile(r'^[A-Za-z0-9_.:-]+$')

# Words that end a noun phrase: articles, prepositions, pronouns, auxiliaries, conjunctions, determiners.
FUNCTION_WORDS = frozenset(
    [
        'a',
        'an',
        'the',
        'this',
        'that',
        'these',
        'those',
        'his',
        'her',
        'its',
        'their',
        'our',
        'your',
        'my',
        'some',
        'any',
        'each',
        'every',
        'all',
        'both',
        'of',
        'in',
        'on',
        'at',
        'by',
        'for',
        'with',
        'without',
        'from',
        'to',
        'into',
        'onto',
        'over',
        'under',
        'above',
        'below',
        'near',
        'beside',
        'behind',
        'between',
        'among',
        'across',
        'along',
        'around',
        'through',
        'toward',
        'towards',
        'up',
        'down',
        'out',
        'off',
        'than',
        'as',
        'like',
        'about',
        'during',
        'before',
        'after',
        'against',
        'inside',
        'outside',
        'upon',
        'within',
        'is',
        'are',
        'was',
        'were',
        'be',
        'been',
        'being',
        'am',
        'has',
        'have',
        'had',
        'do',
        'does',
        'did',
        'will',
        'would',
        'can',
        'could',
        'should',
        'may',
        'might',
        'must',
        'and',
        'or',
        'but',
        'nor',
        'so',
        'yet',
        'if',
        'while',
        'when',
        'where',
        'which',
        'who',
        'whom',
        'whose',
        'what',
        'it',
        'he',
        'she',
        'they',
        'them',
        'we',
        'you',
        'i',
        'there',
        'here',
        'not',
        'no',
        'very',
        'too',
        'also',
        'just',
        'only',
        'then',
        'one',
    ]
)


def rrf_fuse(lists: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """The product's fusion (``fuse_ranked`` of ``src/services/library/search.py``): reciprocal rank, constant 60,
    ties by the larger key (newest first). Run R3's ``rrf_fuse`` breaks ties the other way, so it is not reused;
    a test pins this one to the product's function."""
    scores: dict[int, float] = {}
    for ranked in lists:
        for rank, key in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda key: (-scores[key], -key))


def tokens(text: str) -> list[str]:
    """Lower-case words as the ``simple`` text search configuration splits them."""
    return _WORD.findall(text.lower())


def noun_phrases(caption: str) -> list[list[str]]:
    """Runs of 2 to 4 consecutive content words between function words; a longer run is cut to its first 4."""
    runs: list[list[str]] = []
    cur: list[str] = []
    for t in [*tokens(caption), '']:
        if t and t not in FUNCTION_WORDS:
            cur.append(t)
            continue
        if len(cur) >= PHRASE_MIN:
            runs.append(cur[:PHRASE_MAX])
        cur = []
    return runs


def build_phrase_queries(
    human: dict[str, list[str]], order: Sequence[str], seed: int
) -> list[dict[str, Any]]:
    """Set (b): per photo one human caption (drawn with the seed among those holding a phrase) and one phrase of it.

    Reads only human captions; ``truth`` is the photo's index in ``order``. Each photo has its own generator, so
    the result does not depend on the order of ``human``.
    """
    out: list[dict[str, Any]] = []
    for idx, image_id in enumerate(order):
        pool = [runs for c in human.get(image_id, []) if (runs := noun_phrases(c))]
        if not pool:
            continue
        rng = random.Random(f'{seed}:{image_id}')
        phrase = rng.choice(rng.choice(pool))
        out.append({'kind': 'b', 'text': ' '.join(phrase), 'truth': [idx], 'image_id': image_id})
    return out


def build_sentence_queries(
    sentences: list[dict[str, Any]], human: dict[str, list[str]], order: Sequence[str]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Set (a): the leftover words of each sentence; right photos hold every word in one human caption."""
    caption_tokens = {i: [set(tokens(c)) for c in human.get(i, [])] for i in order}
    out: list[dict[str, Any]] = []
    counts = {'sentences_without_words': 0, 'sentences_not_applicable': 0}
    for s in sentences:
        words = [t for x in s.get('words', []) for t in tokens(x)]
        if not words:
            counts['sentences_without_words'] += 1
            continue
        truth = [
            idx
            for idx, i in enumerate(order)
            if any(set(words) <= toks for toks in caption_tokens[i])
        ]
        if not truth:
            counts['sentences_not_applicable'] += 1
            continue
        out.append({'kind': 'a', 'text': ' '.join(words), 'truth': truth, 'sentence': s['id']})
    return out, counts


def load_human_captions(zip_path: Path, wanted: set[str]) -> dict[str, list[str]]:
    """English XM3600 captions of the wanted photos, read line by line from the pinned captions file."""
    out: dict[str, list[str]] = {}
    with zipfile.ZipFile(zip_path) as zf, zf.open(CAPTIONS_MEMBER) as f:
        for line in f:
            row = json.loads(line)
            if row['image/key'] in wanted:
                out[row['image/key']] = [' '.join(c.split()) for c in row['en']['caption']]
    return out


def write_queries(
    manifest: Path, human: dict[str, list[str]], sentences: Path, out: Path, seed: int
) -> dict[str, Any]:
    """Write ``queries.json``: the present photos, set (a) then set (b), and every count a note quotes."""
    pin = json.loads(manifest.read_text())
    order = sorted(p['image_id'] for p in pin['photos'] if p['source'] != 'missing')
    sents = [json.loads(x) for x in sentences.read_text().splitlines() if x.strip()]
    qa, counts = build_sentence_queries(sents, human, order)
    qb = build_phrase_queries(human, order, seed)
    queries = [{'qid': i, **q} for i, q in enumerate([*qa, *qb])]
    meta = {
        'seed': seed,
        'photos': order,
        'queries': queries,
        'counts': {
            'pinned': len(pin['photos']),
            'missing_photos': len(pin['photos']) - len(order),
            'photos': len(order),
            'sentences': len(sents),
            **counts,
            'queries_a': len(qa),
            'queries_b': len(qb),
            'photos_without_phrase': len(order) - len(qb),
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'queries.json').write_text(json.dumps(meta))
    return meta


# ---- research database ------------------------------------------------------------------------------------------


def _config(cfg: str) -> str:
    if not _CONFIG.match(cfg):
        raise ValueError(f'search config {cfg!r} is not a plain name')
    return cfg


def schema_sql(cfg: str) -> str:
    cfg = _config(cfg)
    return f"""
DROP SCHEMA IF EXISTS rq6 CASCADE;
CREATE SCHEMA rq6;
CREATE TABLE rq6.photo (idx int PRIMARY KEY, base_text text NOT NULL,
  base tsvector GENERATED ALWAYS AS (to_tsvector('{cfg}', base_text)) STORED);
CREATE TABLE rq6.caption (source text NOT NULL, idx int NOT NULL, caption text NOT NULL,
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('{cfg}', caption)) STORED, PRIMARY KEY (source, idx));
CREATE TABLE rq6.query (qid int PRIMARY KEY, text text NOT NULL);
CREATE TABLE rq6.words (arm text NOT NULL, idx int NOT NULL, tsv tsvector NOT NULL);
"""


def copy_sql(
    base: dict[int, str], captions: dict[str, dict[int, str]], queries: list[dict[str, Any]]
) -> str:
    lines = ['COPY rq6.photo (idx, base_text) FROM STDIN;']
    lines += [f'{i}\t{_copy_text(t)}' for i, t in sorted(base.items())]
    lines += ['\\.', 'COPY rq6.caption (source, idx, caption) FROM STDIN;']
    for source, rows in captions.items():
        lines += [f'{source}\t{i}\t{_copy_text(t)}' for i, t in sorted(rows.items())]
    lines += ['\\.', 'COPY rq6.query (qid, text) FROM STDIN;']
    lines += [f'{q["qid"]}\t{_copy_text(q["text"])}' for q in queries]
    return '\n'.join([*lines, '\\.', ''])


_BASE_SELECT = "SELECT 'base', p.idx, p.base FROM rq6.photo p"
_JOIN_CAPTION = "JOIN rq6.caption c ON c.idx = p.idx AND c.source = '@S@'"
_SOURCE_SELECTS = (
    "SELECT 'caps:@S@', c.idx, c.tsv FROM rq6.caption c WHERE c.source = '@S@'",
    (
        "SELECT 'doc_low:@S@', p.idx, setweight(p.base, 'A') || setweight(c.tsv, 'D') "
        'FROM rq6.photo p @JOIN@'
    ),
    "SELECT 'doc_equal:@S@', p.idx, p.base || c.tsv FROM rq6.photo p @JOIN@",
)
_WORDS_INSERT = (
    'INSERT INTO rq6.words (arm, idx, tsv)\n@PARTS@;\n'
    'CREATE INDEX words_tsv_gin ON rq6.words USING gin (tsv);\nANALYZE rq6.words;\n'
)


def words_sql(cfg: str, sources: Sequence[str], *, with_base: bool = False) -> str:
    """The word shapes: ``base`` (the baseline text), per source ``caps`` (shape 1) and ``doc_low`` / ``doc_equal``
    (shape 2: the caption appended to the baseline text, at weight D against A, or unweighted)."""
    _config(cfg)
    parts = [_BASE_SELECT] if with_base else []
    for s in sources:
        if not _SOURCE.match(s):
            raise ValueError(f'source name {s!r} is not a plain name')
        parts += [t.replace('@JOIN@', _JOIN_CAPTION).replace('@S@', s) for t in _SOURCE_SELECTS]
    return _WORDS_INSERT.replace('@PARTS@', '\nUNION ALL\n'.join(parts))


_RANK = """
SELECT json_build_object('arm', a.arm, 'qid', q.qid, 'ids', COALESCE(ids.a, '{}'))
FROM rq6.query q CROSS JOIN (SELECT DISTINCT arm FROM rq6.words) a
LEFT JOIN LATERAL (
  SELECT array_agg(s.idx ORDER BY s.r DESC, s.idx) a FROM (
    SELECT w.idx, ts_rank_cd(w.tsv, tq.t) r
    FROM rq6.words w, (SELECT websearch_to_tsquery('@CFG@', q.text) AS t) tq
    WHERE w.arm = a.arm AND w.tsv @@ tq.t ORDER BY r DESC, w.idx LIMIT @DEPTH@) s) ids ON true
ORDER BY a.arm, q.qid;
"""


def rank_sql(cfg: str, depth: int) -> str:
    """One JSON row per (arm, query): the right-ranked photo indexes, ``ts_rank_cd`` best first."""
    return _RANK.replace('@CFG@', _config(cfg)).replace('@DEPTH@', str(int(depth)))


# ---- fusion, recall, the interval -------------------------------------------------------------------------------


def meaning_lists(photos: np.ndarray, queries: np.ndarray, depth: int = DEPTH) -> list[list[int]]:
    """Exact cosine ranking, best first, ties by the smaller index (the meaning list's order)."""
    p = photos / np.linalg.norm(photos, axis=1, keepdims=True)
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    sims = q @ p.T
    order = np.argsort(-sims, axis=1, kind='stable')[:, :depth]
    return [row.tolist() for row in order]


def _fuse(lists: list[list[int]]) -> list[int]:
    return list(lists[0]) if len(lists) == 1 else rrf_fuse(lists)


def fuse_arms(
    meaning: list[list[int]], words: dict[str, list[list[int]]], sources: Sequence[str]
) -> dict[str, list[list[int]]]:
    """Today's fusion and, per caption source, the three arms; no ``base`` list means the baseline is the
    meaning list only."""
    n = len(meaning)
    base = [words['base'][i] for i in range(n)] if 'base' in words else None

    def arm(*lists: list[list[int]]) -> list[list[int]]:
        return [_fuse([lst[i] for lst in lists]) for i in range(n)]

    lead = [base] if base is not None else []
    out = {'today': arm(*lead, meaning)}
    for s in sources:
        out[f'shape1:{s}'] = arm(*lead, words[f'caps:{s}'], meaning)
        out[f'shape2_low:{s}'] = arm(words[f'doc_low:{s}'], meaning)
        out[f'shape2_equal:{s}'] = arm(words[f'doc_equal:{s}'], meaning)
    return out


def recall_at(
    ranked: Sequence[Sequence[int]], truth: Sequence[Sequence[int]], k: int
) -> np.ndarray:
    """1.0 where a right photo is in the first k of that query's answer."""
    return np.array(
        [1.0 if set(r[:k]) & set(t) else 0.0 for r, t in zip(ranked, truth, strict=True)]
    )


def paired_gain(a: np.ndarray, b: np.ndarray, seed: int) -> dict[str, float]:
    """Mean of a - b per query and its paired percentile 95 percent interval (10,000 resamples)."""
    delta = float(np.mean(a - b))
    res = stats.bootstrap(
        (a, b),
        lambda x, y, axis: np.mean(x - y, axis=axis),
        paired=True,
        vectorized=True,
        n_resamples=RESAMPLES,
        confidence_level=0.95,
        method='percentile',
        rng=np.random.default_rng(seed),
    )
    return {
        'delta': delta,
        'lo': float(res.confidence_interval.low),
        'hi': float(res.confidence_interval.high),
    }


def meets_bar(gain: dict[str, float]) -> bool:
    return gain['delta'] >= BAR_GAIN and gain['lo'] > 0.0


def summarise(
    arms: dict[str, list[list[int]]], truth: list[list[int]], kinds: list[str], seed: int
) -> dict[str, Any]:
    """Recall at 1, 5, 10 per arm (pooled, a, b) and each arm's gain over ``today`` at 10."""
    masks = {
        'pooled': np.ones(len(kinds), bool),
        'a': np.array([k == 'a' for k in kinds]),
        'b': np.array([k == 'b' for k in kinds]),
    }
    hits = {name: {k: recall_at(r, truth, k) for k in KS} for name, r in arms.items()}
    report: dict[str, Any] = {}
    for name in arms:
        row: dict[str, Any] = {}
        for part, m in masks.items():
            n = int(m.sum())
            if n == 0:
                continue
            row[part] = {'n': n}
            for k in KS:
                h = int(hits[name][k][m].sum())
                lo, hi = wilson_interval(h, n)
                row[part][f'recall@{k}'] = {'value': h / n, 'hits': h, 'ci95': [lo, hi]}
            if name != 'today':
                g = paired_gain(hits[name][10][m], hits['today'][10][m], seed)
                row[part]['gain@10'] = g
                row[part]['meets_bar'] = meets_bar(g)
        report[name] = row
    return report


# ---- stages -----------------------------------------------------------------------------------------------------


def cmd_prepare(a: argparse.Namespace) -> int:
    pin = json.loads(a.manifest.read_text())
    wanted = {p['image_id'] for p in pin['photos'] if p['source'] != 'missing'}
    human = load_human_captions(a.captions_zip, wanted)
    meta = write_queries(a.manifest, human, a.sentences, a.out, a.seed)
    print(json.dumps(meta['counts'], indent=1))
    return 0


def cmd_embed(a: argparse.Namespace) -> int:
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    meta = json.loads((a.out / 'queries.json').read_text())

    def vector(item: tuple[str, str]) -> list[float]:
        kind, value = item
        with httpx.Client(timeout=a.timeout) as c:
            if kind == 'image':
                r = c.post(
                    f'{a.api}/embed/image',
                    files={
                        'image': (
                            f'{value}.jpg',
                            (a.images_dir / f'{value}.jpg').read_bytes(),
                            'image/jpeg',
                        )
                    },
                )
            else:
                r = c.post(f'{a.api}/embed/text', json={'text': value})
            r.raise_for_status()
            return [float(x) for x in r.json()['embedding']]

    with ThreadPoolExecutor(a.workers) as pool:
        photos = np.asarray(
            list(pool.map(vector, [('image', i) for i in meta['photos']])), np.float32
        )
        queries = np.asarray(
            list(pool.map(vector, [('text', q['text']) for q in meta['queries']])), np.float32
        )
    d = a.out / f'vectors_{a.encoder}'
    d.mkdir(exist_ok=True)
    np.save(d / 'photos.npy', photos)
    np.save(d / 'queries.npy', queries)
    print(f'{a.encoder}: {photos.shape} photo vectors, {queries.shape} query vectors in {d}')
    return 0


def _captions_by_index(path: Path, order: list[str]) -> dict[int, str]:
    from scripts.research.idle_captions.caption import load_captions

    pos = {i: n for n, i in enumerate(order)}
    return {pos[k]: v for k, v in load_captions(path).items() if k in pos}


def cmd_load(a: argparse.Namespace) -> int:
    meta = json.loads((a.out / 'queries.json').read_text())
    order = meta['photos']
    pos = {i: n for n, i in enumerate(order)}
    base: dict[int, str] = dict.fromkeys(range(len(order)), '')
    if a.baseline_docs:
        for line in a.baseline_docs.read_text().splitlines():
            r = json.loads(line)
            if r['image_id'] in pos:
                base[pos[r['image_id']]] = r['text']
    captions = {}
    for spec in a.captions:
        source, _, path = spec.partition('=')
        captions[source] = _captions_by_index(Path(path), order)
        print(f'{source}: {len(captions[source])} of {len(order)} photos have a caption')
    sql = schema_sql(a.search_config) + copy_sql(base, captions, meta['queries'])
    sql += words_sql(a.search_config, list(captions), with_base=bool(a.baseline_docs))
    run_psql(sql, a.compose_dir, a.timeout)
    (a.out / 'load.json').write_text(
        json.dumps(
            {
                'baseline_docs': bool(a.baseline_docs),
                'sources': list(captions),
                'config': a.search_config,
            }
        )
    )
    return 0


def cmd_rank(a: argparse.Namespace) -> int:
    ranked: dict[str, dict[str, list[int]]] = {}
    for line in run_psql(rank_sql(a.search_config, DEPTH), a.compose_dir, a.timeout).splitlines():
        if line.startswith('{'):
            row = json.loads(line)
            ranked.setdefault(row['arm'], {})[str(row['qid'])] = row['ids']
    if not ranked:
        raise SystemExit('no rows: is the rq6 schema loaded?')
    (a.out / 'ranked_words.json').write_text(json.dumps(ranked))
    print(f'ranked {len(ranked)} word shapes: {sorted(ranked)}')
    return 0


def cmd_score(a: argparse.Namespace) -> int:
    meta = json.loads((a.out / 'queries.json').read_text())
    load = json.loads((a.out / 'load.json').read_text())
    ranked = json.loads((a.out / 'ranked_words.json').read_text())
    qs = meta['queries']
    words = {arm: [rows.get(str(q['qid']), []) for q in qs] for arm, rows in ranked.items()}
    truth = [q['truth'] for q in qs]
    kinds = [q['kind'] for q in qs]
    report: dict[str, Any] = {
        'seed': meta['seed'],
        'counts': meta['counts'],
        'baseline': 'photo_search text + meaning list'
        if load['baseline_docs']
        else 'meaning list only',
        'encoders': {},
    }
    for spec in a.encoders:
        name, _, folder = spec.partition('=')
        photos, queries = (
            np.load(Path(folder) / 'photos.npy'),
            np.load(Path(folder) / 'queries.npy'),
        )
        arms = fuse_arms(meaning_lists(photos, queries), words, load['sources'])
        report['encoders'][name] = summarise(arms, truth, kinds, meta['seed'])
    (a.out / 'results.json').write_text(json.dumps(report, indent=1))
    for enc, arms in report['encoders'].items():
        print(f'\n{enc} (baseline: {report["baseline"]})')
        for arm, row in arms.items():
            p = row['pooled']
            g = p.get('gain@10')
            tail = (
                f'  gain@10 {g["delta"]:+.3f} [{g["lo"]:+.3f}, {g["hi"]:+.3f}] bar {p["meets_bar"]}'
                if g
                else ''
            )
            print(
                f'  {arm:34s} r@1 {p["recall@1"]["value"]:.3f} r@5 {p["recall@5"]["value"]:.3f} r@10 {p["recall@10"]["value"]:.3f}{tail}'
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    def stage(name: str, func: Any, help_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        p.add_argument('--out', type=Path, required=True, help='the run folder')
        p.set_defaults(func=func)
        return p

    p = stage('prepare', cmd_prepare, 'the photo list and query sets (CPU)')
    p.add_argument(
        '--manifest', type=Path, default=_REPO_ROOT / 'scripts/datasets/manifests/xm3600.json'
    )
    p.add_argument('--captions-zip', type=Path, required=True)
    p.add_argument(
        '--sentences',
        type=Path,
        default=_REPO_ROOT / 'scripts/research/sentence_parser/sets/sentences_heldout.jsonl',
    )
    p.add_argument('--seed', type=int, default=SEED)
    p = stage('embed', cmd_embed, 'vectors of one encoder from a running product API')
    p.add_argument('--api', default='http://127.0.0.1:4603')
    p.add_argument(
        '--encoder', required=True, help='a name for the output folder, e.g. pe or mobileclip'
    )
    p.add_argument('--images-dir', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--timeout', type=float, default=120.0)
    for name, func, help_ in (
        ('load', cmd_load, 'load photos, captions and queries into the research database'),
        ('rank', cmd_rank, 'the words lists of every shape and query'),
    ):
        p = stage(name, func, help_)
        p.add_argument(
            '--compose-dir', type=Path, required=True, help='folder with docker-compose.yml'
        )
        p.add_argument('--search-config', default='simple')
        p.add_argument('--timeout', type=int, default=1800)
        if name == 'load':
            p.add_argument('--captions', action='append', required=True, metavar='SOURCE=FILE')
            p.add_argument(
                '--baseline-docs', type=Path, help='JSONL {image_id, text} from the product ingest'
            )
    p = stage('score', cmd_score, 'fusion, recall, paired gain and the bar (CPU)')
    p.add_argument('--encoders', nargs='+', required=True, metavar='NAME=VECTORS_DIR')
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == '__main__':
    raise SystemExit(main())
