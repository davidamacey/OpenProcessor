"""Run R3: get the vectors from the product, load text and vectors into PostgreSQL, query them.

Two steps, both bounded:

* ``embed``: frame vectors of the 5,000 photos (``POST /embed/image``) and text vectors of the 550
  queries (``POST /embed/text``) from a running product API; written as ``.npy`` files. Nothing is
  stored by the product.
* ``load``: the ``r3`` schema of the research database (``op-research``, started by the coordinator):
  ``halfvec(1024)`` with an HNSW index (m 16, ef_construction 128, ``halfvec_ip_ops``) and a
  ``tsvector`` column with a GIN index. SQL goes through
  ``docker compose -p op-research exec -T postgres psql`` (the service publishes no port).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.lib import api_auth
from scripts.research.hybrid_search import queries as qs


SEED = qs.SEED
DIM = 1024
EF_SEARCH = 160
DEPTH = 100
_PSQL = [
    'docker', 'compose', '-p', 'op-research', '-f', 'docker-compose.yml', 'exec', '-T', 'postgres',
    'psql', '-U', 'op_super', '-d', 'openprocessor', '-v', 'ON_ERROR_STOP=1', '-q', '-A', '-t',
    '-f', '-',
]  # fmt: skip

SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;
DROP SCHEMA IF EXISTS r3 CASCADE;
CREATE SCHEMA r3;
CREATE TABLE r3.photo (
  coco_id bigint PRIMARY KEY,
  doc text NOT NULL,
  vec halfvec({DIM}) NOT NULL,
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', doc)) STORED
);
CREATE TABLE r3.query (
  qid int PRIMARY KEY,
  kind text NOT NULL,
  text text NOT NULL,
  vec halfvec({DIM}) NOT NULL
);
"""
INDEX_SQL = """
CREATE INDEX photo_vec_hnsw ON r3.photo USING hnsw (vec halfvec_ip_ops)
  WITH (m = 16, ef_construction = 128);
CREATE INDEX photo_tsv_gin ON r3.photo USING gin (tsv);
ANALYZE r3.photo;
ANALYZE r3.query;
"""

# One statement per arm; each prints one JSON object per query: {"qid": n, "ids": [coco ids]}.
_VECTOR_SQL = """
SET hnsw.ef_search = 160;
SELECT json_build_object('arm', 'vector', 'qid', q.qid, 'ids', COALESCE(ids.a, '{}'))
FROM r3.query q LEFT JOIN LATERAL (
  SELECT array_agg(s.coco_id ORDER BY s.d, s.coco_id) a FROM (
    SELECT p.coco_id, p.vec <#> q.vec AS d FROM r3.photo p
    ORDER BY p.vec <#> q.vec, p.coco_id LIMIT 100) s) ids ON true
ORDER BY q.qid;
"""
_TEXT_SQL = """
SELECT json_build_object('arm', '{arm}', 'qid', q.qid, 'ids', COALESCE(ids.a, '{{}}'))
FROM r3.query q LEFT JOIN LATERAL (
  SELECT array_agg(s.coco_id ORDER BY s.r DESC, s.coco_id) a FROM (
    SELECT p.coco_id, ts_rank_cd(p.tsv, tq.t) r
    FROM r3.photo p, (SELECT {tsquery} AS t) tq
    WHERE p.tsv @@ tq.t ORDER BY r DESC, p.coco_id LIMIT %(depth)d) s) ids ON true
ORDER BY q.qid;
"""
_AND = "websearch_to_tsquery('english', q.text)"
_OR = "replace(websearch_to_tsquery('english', q.text)::text, ' & ', ' | ')::tsquery"


def run_psql(sql: str, compose_dir: Path, timeout: int) -> str:
    """Send SQL on stdin to the research database; raises on any error or after ``timeout`` s."""
    done = subprocess.run(  # nosec B603 - fixed argv, no shell
        _PSQL, input=sql, capture_output=True, text=True, cwd=compose_dir, timeout=timeout,
        check=False,
    )  # fmt: skip
    if done.returncode != 0:
        raise RuntimeError(f'psql failed ({done.returncode}): {done.stderr.strip()[:500]}')
    return done.stdout


def _copy_text(value: str) -> str:
    return value.replace('\\', '\\\\').replace('\t', ' ').replace('\n', ' ').replace('\r', ' ')


def _vec_literal(vec: np.ndarray) -> str:
    return '[' + ','.join(f'{x:.7g}' for x in vec.tolist()) + ']'


def copy_sql(
    photo_ids: list[int], docs: dict[int, str], photo_vecs: np.ndarray, queries: list[dict[str, Any]],
    query_vecs: np.ndarray,
) -> str:  # fmt: skip
    """COPY statements with inline data for both tables."""
    lines = ['COPY r3.photo (coco_id, doc, vec) FROM STDIN;']
    lines += [
        f'{pid}\t{_copy_text(docs[pid])}\t{_vec_literal(v)}'
        for pid, v in zip(photo_ids, photo_vecs, strict=True)
    ]
    lines += ['\\.', 'COPY r3.query (qid, kind, text, vec) FROM STDIN;']
    lines += [
        f'{q["qid"]}\t{q["kind"]}\t{_copy_text(q["text"])}\t{_vec_literal(v)}'
        for q, v in zip(queries, query_vecs, strict=True)
    ]
    lines += ['\\.', '']
    return '\n'.join(lines)


def ranked_lists(compose_dir: Path, timeout: int) -> dict[str, dict[int, list[int]]]:
    """arm -> qid -> ranked photo ids (vector, text_and, text_or), each cut at DEPTH."""
    sql = _VECTOR_SQL
    for arm, tsq in (('text_and', _AND), ('text_or', _OR)):
        sql += _TEXT_SQL.format(arm=arm, tsquery=tsq) % {'depth': DEPTH}
    out: dict[str, dict[int, list[int]]] = {'vector': {}, 'text_and': {}, 'text_or': {}}
    for line in run_psql(sql, compose_dir, timeout).splitlines():
        if line.startswith('{'):
            row = json.loads(line)
            out[row['arm']][row['qid']] = row['ids']
    missing = [a for a, d in out.items() if not d]
    if missing:
        raise RuntimeError(f'no rows for arm(s) {missing}: is the r3 schema loaded?')
    return out


def _post_vector(client: httpx.Client, url: str, **kw: Any) -> list[float]:
    resp = client.post(url, **kw)
    resp.raise_for_status()
    body = resp.json()
    if len(body['embedding']) != DIM:
        raise RuntimeError(f'expected {DIM} dimensions, got {len(body["embedding"])}')
    return [float(x) for x in body['embedding']]


def embed_all(
    api: str,
    items: list[tuple[str, Path | str]],
    workers: int,
    timeout: float,
    headers: dict[str, str],
) -> np.ndarray:
    """Vectors, in order, for ('image', path) and ('text', string) items; bounded pool."""

    def one(item: tuple[str, Path | str]) -> list[float]:
        with httpx.Client(timeout=timeout, headers=headers) as client:
            kind, value = item
            if kind == 'image':
                path = Path(value)
                return _post_vector(
                    client, f'{api}/embed/image',
                    files={'image': (path.name, path.read_bytes(), 'image/jpeg')},
                )  # fmt: skip
            return _post_vector(client, f'{api}/embed/text', json={'text': str(value)})

    with ThreadPoolExecutor(workers) as pool:
        return np.asarray(list(pool.map(one, items)), dtype=np.float32)


def build_run(captions_zip: Path, limit: int = 0) -> dict[str, Any]:
    """The photo list, documents and both query sets; ``limit`` keeps only that many photos."""
    captions = qs.load_captions(captions_zip)
    if limit:
        captions = {pid: captions[pid] for pid in sorted(captions)[:limit]}
    n_caption = min(qs.N_CAPTION_QUERIES, len(captions))
    caption_q = qs.select_queries(captions, n_caption)
    unknown = qs.unknown_word_queries(qs.vocabulary(captions), min(qs.N_UNKNOWN_QUERIES, 50))
    queries = [{'qid': i, 'kind': 'caption', **q} for i, q in enumerate(caption_q)]
    queries += [
        {'qid': len(caption_q) + i, 'kind': 'unknown', 'text': w} for i, w in enumerate(unknown)
    ]
    return {
        'photo_ids': sorted(captions),
        'docs': qs.photo_documents(captions, caption_q),
        'queries': queries,
    }


def cmd_embed(a: argparse.Namespace) -> None:
    run = build_run(a.captions_zip, a.limit)
    a.out.mkdir(parents=True, exist_ok=True)
    headers = api_auth.headers_for(a.api, a)
    images = [('image', a.images_dir / f'{pid:012d}.jpg') for pid in run['photo_ids']]
    texts = [('text', q['text']) for q in run['queries']]
    np.save(a.out / 'photo_vectors.npy', embed_all(a.api, images, a.workers, a.timeout, headers))
    np.save(a.out / 'query_vectors.npy', embed_all(a.api, texts, a.workers, a.timeout, headers))
    meta = {
        'seed': SEED,
        'photo_ids': run['photo_ids'],
        'caption': [q for q in run['queries'] if q['kind'] == 'caption'],
        'unknown': [q for q in run['queries'] if q['kind'] == 'unknown'],
        'docs': {str(k): v for k, v in run['docs'].items()},
    }
    (a.out / 'queries.json').write_text(json.dumps(meta))
    print(f'embedded {len(images)} photos and {len(texts)} queries into {a.out}')


def cmd_load(a: argparse.Namespace) -> None:
    meta = json.loads((a.out / 'queries.json').read_text())
    queries = meta['caption'] + meta['unknown']
    sql = SCHEMA_SQL + copy_sql(
        meta['photo_ids'],
        {int(k): v for k, v in meta['docs'].items()},
        np.load(a.out / 'photo_vectors.npy'),
        queries,
        np.load(a.out / 'query_vectors.npy'),
    )
    run_psql(sql, a.compose_dir, a.timeout)
    run_psql(INDEX_SQL, a.compose_dir, a.timeout)
    print(f'loaded {len(meta["photo_ids"])} photos and {len(queries)} queries; indexes built')


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('embed', help='vectors from the running product API')
    e.add_argument('--api', default='http://127.0.0.1:4603')
    api_auth.add_api_key_argument(e)
    e.add_argument('--captions-zip', type=Path, required=True)
    e.add_argument('--images-dir', type=Path, required=True)
    e.add_argument('--workers', type=int, default=4)
    e.add_argument('--timeout', type=float, default=120.0, help='seconds per request')
    e.add_argument('--limit', type=int, default=0, help='first N photos only (0 = all)')
    e.add_argument('--out', type=Path, required=True)
    e.set_defaults(func=cmd_embed)
    d = sub.add_parser('load', help='create the r3 schema, load, build indexes')
    d.add_argument('--out', type=Path, required=True)
    d.add_argument(
        '--compose-dir', type=Path, required=True, help='folder holding docker-compose.yml'
    )
    d.add_argument('--timeout', type=int, default=1800, help='seconds per database call')
    d.set_defaults(func=cmd_load)
    a = p.parse_args(argv)
    a.func(a)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
