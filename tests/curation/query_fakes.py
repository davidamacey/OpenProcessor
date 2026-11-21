"""In-memory AsyncOpenSearch double that actually evaluates queries.

Most curation test fakes return canned hits and assert on the query body.
The operator tools tested with this one (registry reclassification, region
requeue, the label -> export round trip) are only correct if their query
*selects the right documents*, so this double stores docs per index and
evaluates the subset of the query DSL those paths use:

- ``geo_bounding_box`` (antimeridian aware) and ``geo_polygon`` over ``{lat, lon}`` points;
- ``term`` / ``terms`` / ``exists`` / ``match_all`` / ``match_none`` and ``bool`` with
  ``must`` / ``filter`` / ``must_not`` / ``should`` (``should`` = any-of);
- ``nested``: matches the parent doc when any element of the nested
  list field satisfies the inner query. Elements are re-keyed with the
  ``<path>.`` prefix (e.g. ``region_boxes.detector``) before evaluation, so
  a nested clause's field names — always the full dotted path, matching
  real OpenSearch and :func:`~src.domain.region_boxes.box_query`
  — resolve the same way a top-level field does;
- ``search`` with ``size``, a single-field ``sort``, ``search_after``,
  ``scroll`` (everything in the first page) and ``terms`` aggregations
  (with ``missing`` and nested sub-aggregations, incl. ``top_hits``), plus
  a ``nested`` aggregation (flattens each doc's nested elements, prefixed
  the same way, before running its sub-aggs — so a nested terms agg
  counts BOXES, not items; fine for dry-run reporting, not exact for an
  item with 2+ boxes in the same bucket);
- ``inner_hits`` on a top-level ``nested`` clause (the matching elements'
  ``_nested.offset``; a ``size`` above ``max_inner_result_window`` -- 100
  unless a test sets it through ``indices.put_settings`` -- raises like
  OpenSearch's 400), and ``top_hits`` inside a nested aggregation with
  ``docvalue_fields`` (parent ``_id`` + the requested ``fields``);
- ``avg`` / ``max`` / ``min`` metric aggregations (null when no value) and ``range``
  aggregations (``from`` inclusive, ``to`` exclusive; a list of buckets);
- ``count``, ``get``, ``update`` (``if_seq_no`` honoured), ``mget``,
  ``bulk`` (``update`` with ``if_seq_no``, ``index``, ``create`` and
  ``delete`` with ``if_seq_no``), ``indices.refresh``.

A ``None`` field value is treated as absent, matching how OpenSearch never
indexes nulls (``exists`` is false for them).
"""

from __future__ import annotations

import base64
import copy
import math
import re
from typing import TYPE_CHECKING, Any

import numpy as np
from opensearchpy.exceptions import NotFoundError, OpenSearchException


if TYPE_CHECKING:
    from collections.abc import Callable


class _ConflictError(Exception):
    """Stands in for opensearchpy's ConflictError (name contains 'Conflict')."""


def _field(doc: dict[str, Any], field: str) -> Any:
    """``doc[field]``, or the value at a dotted path through nested objects (``counts.unlabeled``)."""
    if field in doc:
        return doc[field]
    value: Any = doc
    for part in field.split('.'):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _values(doc: dict[str, Any], field: str) -> list[Any]:
    value = _field(doc, field)
    if value is None:
        return []
    if isinstance(value, list):
        return [v for v in value if v is not None]
    return [value]


def _docvalues(doc: dict[str, Any], field: str) -> list[Any]:
    """The ``fields`` entry of a ``docvalue_fields`` request: a ``knn_vector`` (a field named
    ``*embedding`` holding floats) comes back as one base64 little-endian float32 string, as in 3.7."""
    values = _values(doc, field)
    if field.endswith('embedding') and values and all(isinstance(v, float) for v in values):
        return [base64.b64encode(np.asarray(values, dtype='<f4').tobytes()).decode('ascii')]
    return values


def _wildcard_regex(value: str) -> str:
    out, chars = [], iter(value)
    for c in chars:
        if c == '\\':
            out.append(re.escape(next(chars, '')))
        elif c == '*':
            out.append('.*')
        elif c == '?':
            out.append('.')
        else:
            out.append(re.escape(c))
    return ''.join(out)


def _wildcard_matches(doc: dict[str, Any], clause: dict[str, Any]) -> bool:
    ((field, spec),) = clause.items()
    if not isinstance(spec, dict):
        spec = {'value': spec}
    flags = re.IGNORECASE if spec.get('case_insensitive') else 0
    pattern = _wildcard_regex(spec['value'])
    return any(re.fullmatch(pattern, str(v), flags) is not None for v in _values(doc, field))


def _term_matches(doc: dict[str, Any], clause: dict[str, Any]) -> bool:
    ((field, value),) = clause.items()
    if isinstance(value, dict) and value.get('case_insensitive'):
        wanted = str(value['value']).casefold()
        return any(str(v).casefold() == wanted for v in _values(doc, field))
    if isinstance(value, dict):
        value = value['value']
    return value in _values(doc, field)


_REVERSE_NESTED_PARENT_KEY = '__parent_id__'
_DOC_ID_KEY = '__doc_id__'
_PARENT_DOC_KEY = '__parent_doc__'


def _nested_elements(doc: dict[str, Any], path: str) -> list[dict[str, Any]]:
    """Every element of ``doc[path]``, re-keyed with the ``<path>.`` prefix
    so a nested clause's dotted field names resolve like a top-level field.

    Each flattened element also carries a private ``__parent_id__`` (the
    parent doc's identity) so a ``reverse_nested`` sub-agg can count
    distinct parent docs instead of nested elements."""
    elements = doc.get(path) or []
    if not isinstance(elements, list):
        return []
    prefix = f'{path}.'
    return [
        {f'{prefix}{k}': v for k, v in el.items()}
        | {
            _REVERSE_NESTED_PARENT_KEY: id(doc),
            _DOC_ID_KEY: doc.get(_DOC_ID_KEY),
            _PARENT_DOC_KEY: doc,
        }
        for el in elements
        if isinstance(el, dict)
    ]


def _nested_matches(doc: dict[str, Any], clause: dict[str, Any]) -> bool:
    return any(matches(el, clause['query']) for el in _nested_elements(doc, clause['path']))


def _match_phrase_matches(doc: dict[str, Any], clause: dict[str, Any]) -> bool:
    ((field, value),) = clause.items()
    return any(str(v) == str(value) for v in _values(doc, field))


#: Painless sources the fake can stand in for: ``source -> predicate(doc)``. A test
#: registers the Python twin of the one script it exercises (the fake runs no painless).
SCRIPT_EVALUATORS: dict[str, Callable[[dict[str, Any]], bool]] = {}


def _script_matches(doc: dict[str, Any], clause: dict[str, Any]) -> bool:
    source = clause['script']['source']
    evaluator = SCRIPT_EVALUATORS.get(source)
    if evaluator is None:
        raise NotImplementedError(f'no Python twin registered for script: {source}')
    return evaluator(doc)


def _point_in_box(point: dict[str, Any], box: dict[str, Any]) -> bool:
    top, bottom = box['top_left'], box['bottom_right']
    lat, lon = float(point['lat']), float(point['lon'])
    if not bottom['lat'] <= lat <= top['lat']:
        return False
    if top['lon'] <= bottom['lon']:
        return top['lon'] <= lon <= bottom['lon']
    return lon >= top['lon'] or lon <= bottom['lon']  # across the antimeridian


def _point_in_ring(point: dict[str, Any], ring: list[dict[str, Any]]) -> bool:
    """Even-odd ray casting over ``{lat, lon}`` vertices."""
    x, y = float(point['lon']), float(point['lat'])
    inside = False
    for a, b in zip(ring, [*ring[1:], ring[0]], strict=True):
        ax, ay, bx, by = float(a['lon']), float(a['lat']), float(b['lon']), float(b['lat'])
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


def _geo_bounding_box_matches(doc: dict[str, Any], clause: dict[str, Any]) -> bool:
    ((field, box),) = clause.items()
    return any(_point_in_box(p, box) for p in _values(doc, field))


def _geo_polygon_matches(doc: dict[str, Any], clause: dict[str, Any]) -> bool:
    ((field, spec),) = clause.items()
    return any(_point_in_ring(p, spec['points']) for p in _values(doc, field))


_LEAF_MATCHERS = {
    'geo_bounding_box': _geo_bounding_box_matches,
    'geo_polygon': _geo_polygon_matches,
    'script': _script_matches,
    'match_phrase': _match_phrase_matches,
    'exists': lambda doc, clause: bool(_values(doc, clause['field'])),
    'match_none': lambda _doc, _clause: False,
    'wildcard': _wildcard_matches,
    'nested': _nested_matches,
    # Scoring is irrelevant to which docs match.
    'function_score': lambda doc, clause: matches(doc, clause.get('query')),
}


def matches(doc: dict[str, Any], query: dict[str, Any] | None) -> bool:
    if not query or 'match_all' in query:
        return True
    leaf = next((k for k in _LEAF_MATCHERS if k in query), None)
    if leaf is not None:
        return _LEAF_MATCHERS[leaf](doc, query[leaf])
    if 'term' in query:
        return _term_matches(doc, query['term'])
    if 'terms' in query:
        ((field, values),) = query['terms'].items()
        return any(v in values for v in _values(doc, field))
    if 'range' in query:
        ((field, bounds),) = query['range'].items()
        ops = {
            'gt': lambda a, b: a > b,
            'gte': lambda a, b: a >= b,
            'lt': lambda a, b: a < b,
            'lte': lambda a, b: a <= b,
        }
        return any(
            all(ops[op](v, bound) for op, bound in bounds.items() if op in ops)
            for v in _values(doc, field)
            if v is not None
        )
    if 'bool' in query:
        b = query['bool']
        for key in ('must', 'filter'):
            clauses = b.get(key) or []
            if isinstance(clauses, dict):
                clauses = [clauses]
            if not all(matches(doc, c) for c in clauses):
                return False
        must_not = b.get('must_not') or []
        if isinstance(must_not, dict):
            must_not = [must_not]
        if any(matches(doc, c) for c in must_not):
            return False
        should = b.get('should') or []
        return not should or any(matches(doc, c) for c in should)
    raise NotImplementedError(f'query clause not supported by fake: {query}')


def _top_hit(doc: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    doc_id = doc.get(_DOC_ID_KEY)
    visible = {
        k: v
        for k, v in doc.items()
        if k not in (_DOC_ID_KEY, _REVERSE_NESTED_PARENT_KEY, _PARENT_DOC_KEY)
    }
    hit: dict[str, Any] = {'_id': doc_id}
    if spec.get('docvalue_fields'):
        hit['fields'] = {f: _docvalues(visible, f) for f in spec['docvalue_fields']}
    source = spec.get('_source', True)
    if source is not False:
        includes = source.get('includes') if isinstance(source, dict) else None
        if includes is not None:
            # OpenSearch returns only the listed fields of the stored document.
            visible = {k: v for k, v in visible.items() if k in includes}
        hit['_source'] = copy.deepcopy(visible)
    return hit


def _nested_clauses_with_inner_hits(query: Any) -> list[dict[str, Any]]:
    """Every ``nested`` clause under ``query`` that asks for ``inner_hits``."""
    found: list[dict[str, Any]] = []
    if isinstance(query, dict):
        nested = query.get('nested')
        if isinstance(nested, dict) and 'inner_hits' in nested:
            found.append(nested)
        for value in query.values():
            found.extend(_nested_clauses_with_inner_hits(value))
    elif isinstance(query, list):
        for item in query:
            found.extend(_nested_clauses_with_inner_hits(item))
    return found


def _sorted_by(
    docs: list[dict[str, Any]], sort: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """``docs`` ordered by an OpenSearch ``sort`` list (the first key only;
    ``missing: _last`` / ``_first`` honoured, ``_last`` by default). Without a
    sort the order is the fake's insertion order, which is what an unsorted
    ``top_hits`` would not guarantee."""
    if not sort:
        return docs
    ((field, opts),) = sort[0].items()
    descending = (opts.get('order', 'asc') if isinstance(opts, dict) else opts) == 'desc'
    missing_first = isinstance(opts, dict) and opts.get('missing') == '_first'
    present = [d for d in docs if _values(d, field)]
    absent = [d for d in docs if not _values(d, field)]
    present.sort(key=lambda d: _values(d, field)[0], reverse=descending)
    return [*absent, *present] if missing_first else [*present, *absent]


def _geotile_grid(docs: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    """``geotile_grid`` (z/x/y web-mercator cells) over ``{lat, lon}`` points, each cell carrying
    the ``geo_centroid`` sub-aggregation the map asks for. Bounds are not applied."""
    grid = spec['geotile_grid']
    zoom = grid['precision']
    cells: dict[str, list[dict[str, float]]] = {}
    for doc in docs:
        for point in _values(doc, grid['field']):
            lat, lon = float(point['lat']), float(point['lon'])
            x = int((lon + 180.0) / 360.0 * 2**zoom)
            lat_rad = math.radians(lat)
            y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * 2**zoom)
            cells.setdefault(f'{zoom}/{x}/{y}', []).append({'lat': lat, 'lon': lon})
    buckets = []
    for key, points in sorted(cells.items(), key=lambda kv: (-len(kv[1]), kv[0]))[: grid['size']]:
        centre = {
            'lat': sum(p['lat'] for p in points) / len(points),
            'lon': sum(p['lon'] for p in points) / len(points),
        }
        buckets.append({'key': key, 'doc_count': len(points), 'centre': {'location': centre}})
    return {'buckets': buckets}


def _aggregate(docs: list[dict[str, Any]], aggs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, spec in aggs.items():
        if 'cardinality' in spec:
            field = spec['cardinality']['field']
            distinct = {v for d in docs for v in _values(d, field)}
            out[name] = {'value': len(distinct)}
            continue
        if 'range' in spec:
            field = spec['range']['field']
            range_buckets = []
            for r in spec['range']['ranges']:
                lo, hi = r.get('from'), r.get('to')
                members = [
                    d
                    for d in docs
                    if any(
                        (lo is None or v >= lo) and (hi is None or v < hi)
                        for v in _values(d, field)
                    )
                ]
                range_buckets.append({'from': lo, 'to': hi, 'doc_count': len(members)})
            out[name] = {'buckets': range_buckets}
            continue
        metric = next((m for m in ('avg', 'max', 'min') if m in spec), None)
        if metric is not None:
            nums = [v for d in docs for v in _values(d, spec[metric]['field'])]
            reduce: Any = {'avg': lambda xs: sum(xs) / len(xs), 'max': max, 'min': min}[metric]
            # A metric over no values is null, as in OpenSearch.
            out[name] = {'value': reduce(nums) if nums else None}
            continue
        if 'reverse_nested' in spec:
            # The distinct PARENT docs the current group's nested elements
            # came from, not the elements themselves -- an item with 2 boxes
            # matching the same terms bucket counts once. Sub-aggs run over
            # those parents.
            parents: dict[int, dict[str, Any]] = {}
            for d in docs:
                if _PARENT_DOC_KEY in d:
                    parents.setdefault(d[_REVERSE_NESTED_PARENT_KEY], d[_PARENT_DOC_KEY])
            parent_docs = list(parents.values()) if parents else docs
            rn_bucket: dict[str, Any] = {'doc_count': len(parent_docs)}
            if spec.get('aggs'):
                rn_bucket.update(_aggregate(parent_docs, spec['aggs']))
            out[name] = rn_bucket
            continue
        if 'top_hits' in spec:
            size = spec['top_hits'].get('size', 3)
            ordered = _sorted_by(docs, spec['top_hits'].get('sort'))
            out[name] = {'hits': {'hits': [_top_hit(d, spec['top_hits']) for d in ordered[:size]]}}
            continue
        if 'composite' in spec:
            csize = spec['composite'].get('size', 10)
            ((src_name, src_spec),) = spec['composite']['sources'][0].items()
            field = src_spec['terms']['field']
            composite_groups: dict[Any, list[dict[str, Any]]] = {}
            for doc in docs:
                for v in _values(doc, field):
                    composite_groups.setdefault(v, []).append(doc)
            sorted_keys = sorted(composite_groups.keys())
            after = spec['composite'].get('after')
            if after is not None:
                after_val = after[src_name]
                sorted_keys = [k for k in sorted_keys if k > after_val]
            page_keys = sorted_keys[:csize]
            composite_buckets = []
            for key in page_keys:
                members = composite_groups[key]
                composite_bucket = {'key': {src_name: key}, 'doc_count': len(members)}
                if spec.get('aggs'):
                    composite_bucket.update(_aggregate(members, spec['aggs']))
                composite_buckets.append(composite_bucket)
            result: dict[str, Any] = {'buckets': composite_buckets}
            if composite_buckets:
                result['after_key'] = {src_name: page_keys[-1]}
            out[name] = result
            continue
        if 'filter' in spec:
            kept = [d for d in docs if matches(d, spec['filter'])]
            filter_bucket: dict[str, Any] = {'doc_count': len(kept)}
            if spec.get('aggs'):
                filter_bucket.update(_aggregate(kept, spec['aggs']))
            out[name] = filter_bucket
            continue
        if 'filters' in spec:
            named = spec['filters']['filters']
            out[name] = {
                'buckets': {
                    key: {'doc_count': sum(1 for d in docs if matches(d, clause))}
                    for key, clause in named.items()
                }
            }
            continue
        if 'nested' in spec:
            path = spec['nested']['path']
            flattened = [el for doc in docs for el in _nested_elements(doc, path)]
            nested_bucket: dict[str, Any] = {'doc_count': len(flattened)}
            if spec.get('aggs'):
                nested_bucket.update(_aggregate(flattened, spec['aggs']))
            out[name] = nested_bucket
            continue
        if 'geotile_grid' in spec:
            out[name] = _geotile_grid(docs, spec)
            continue
        if 'filters' in spec:
            named = spec['filters']['filters']
            out[name] = {
                'buckets': {
                    key: {'doc_count': sum(1 for d in docs if matches(d, clause))}
                    for key, clause in named.items()
                }
            }
            continue
        if 'terms' not in spec:
            raise NotImplementedError(f'agg not supported by fake: {spec}')
        field = spec['terms']['field']
        missing = spec['terms'].get('missing')
        groups: dict[Any, list[dict[str, Any]]] = {}
        for doc in docs:
            vals = _values(doc, field)
            if not vals and missing is not None:
                vals = [missing]
            for v in vals:
                groups.setdefault(v, []).append(doc)
        buckets = []
        for key, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), str(kv[0]))):
            bucket: dict[str, Any] = {'key': key, 'doc_count': len(members)}
            if spec.get('aggs'):
                bucket.update(_aggregate(members, spec['aggs']))
            buckets.append(bucket)
        out[name] = {'buckets': buckets[: spec['terms'].get('size', 10)]}
    return out


class QueryFakeOpenSearch:
    def __init__(self, indexes: dict[str, dict[str, dict[str, Any]]] | None = None) -> None:
        self.store: dict[str, dict[str, dict[str, Any]]] = {
            name: {doc_id: copy.deepcopy(doc) for doc_id, doc in docs.items()}
            for name, docs in (indexes or {}).items()
        }
        self.seq: dict[tuple[str, str], int] = {}
        self.searched_indexes: list[str] = []
        self.bulk_calls = 0
        self.mget_calls = 0
        #: Every call that could change a document (update / bulk), so a
        #: read-only route can assert it made none.
        self.write_calls = 0
        self.max_inner_result_window = 100
        self.settings_puts: list[dict[str, Any]] = []
        self.indices = _Indices(self)

    # ------------------------------------------------------------------ helpers

    def docs(self, index: str) -> dict[str, dict[str, Any]]:
        return self.store.setdefault(index, {})

    def _bump(self, index: str, doc_id: str) -> int:
        self.seq[(index, doc_id)] = self.seq.get((index, doc_id), 1) + 1
        return self.seq[(index, doc_id)]

    def _hit(self, index: str, doc_id: str, doc: dict[str, Any]) -> dict[str, Any]:
        return {'_index': index, '_id': doc_id, '_source': copy.deepcopy(doc)}

    # ------------------------------------------------------------------ search

    async def search(
        self,
        *,
        index: str,
        body: dict[str, Any],
        scroll: str | None = None,
        **_kw: Any,
    ) -> dict[str, Any]:
        self.searched_indexes.append(index)
        pool = [
            (doc_id, doc)
            for doc_id, doc in self.docs(index).items()
            if matches(doc, body.get('query'))
        ]
        sort = body.get('sort')
        sort_field = None
        if sort:
            first = sort[0]
            sort_field = first if isinstance(first, str) else next(iter(first))
            if sort_field == '_script':
                # The review rank sort: params.ranks maps a keyword to its rank, 0 when absent.
                ranks = first['_script']['script']['params']['ranks']
                pool.sort(key=lambda kv: (ranks.get(kv[1].get('vlm_confidence'), 0), kv[0]))
            elif sort_field == 'counts.unlabeled' or (
                sort_field == 'cluster_score' and first[sort_field].get('order') == 'desc'
            ):
                # numeric in the requested order, a missing value last, ties by id
                sign = -1.0 if first[sort_field].get('order') == 'desc' else 1.0

                def _numeric(kv: tuple[str, dict[str, Any]]) -> tuple[bool, float, str]:
                    value = _field(kv[1], sort_field)
                    return (value is None, 0.0 if value is None else sign * float(value), kv[0])

                pool.sort(key=_numeric)
            else:
                pool.sort(key=lambda kv: str(kv[1].get(sort_field, kv[0])))
            if body.get('search_after') is not None and sort_field != '_script':
                after = str(body['search_after'][0])
                pool = [kv for kv in pool if str(kv[1].get(sort_field, kv[0])) > after]
        size = body.get('size', 10) if scroll is None else len(pool)
        hits = []
        for doc_id, doc in pool[:size]:
            hit = self._hit(index, doc_id, doc)
            if sort_field is not None:
                hit['sort'] = [
                    _field(doc, sort_field) if _field(doc, sort_field) is not None else doc_id
                ]
            hits.append(hit)
        resp: dict[str, Any] = {'hits': {'total': {'value': len(pool)}, 'hits': hits}}
        for clause in _nested_clauses_with_inner_hits(body.get('query')):
            self._attach_inner_hits(resp['hits']['hits'], pool, clause)
        if body.get('aggs'):
            resp['aggregations'] = _aggregate(
                [{**doc, _DOC_ID_KEY: doc_id} for doc_id, doc in pool], body['aggs']
            )
        if scroll is not None:
            resp['_scroll_id'] = 'fake-scroll'
        return resp

    def _attach_inner_hits(
        self,
        hits: list[dict[str, Any]],
        pool: list[tuple[str, dict[str, Any]]],
        clause: dict[str, Any],
    ) -> None:
        spec = clause['inner_hits']
        size = spec.get('size', 3)
        if size > self.max_inner_result_window:
            raise ValueError(
                f'400: inner_hits size {size} exceeds index.max_inner_result_window '
                f'{self.max_inner_result_window}'
            )
        by_id = dict(pool)
        for hit in hits:
            doc = by_id[hit['_id']]
            matched = [
                {'_nested': {'field': clause['path'], 'offset': i}}
                for i, el in enumerate(_nested_elements(doc, clause['path']))
                if matches(el, clause['query'])
            ]
            hit.setdefault('inner_hits', {})[spec.get('name', clause['path'])] = {
                'hits': {'total': {'value': len(matched)}, 'hits': matched[:size]}
            }

    async def create_pit(self, **_kw: Any) -> dict[str, Any]:
        # no point in time here: the page reader falls back to the scroll below
        raise OpenSearchException(400, 'point in time is not served by this double')

    async def scroll(self, *, scroll_id: str, **_kw: Any) -> dict[str, Any]:
        return {'_scroll_id': scroll_id, 'hits': {'hits': []}}

    async def clear_scroll(self, **_kw: Any) -> dict[str, Any]:
        return {}

    async def count(self, *, index: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        query = (body or {}).get('query')
        return {'count': sum(1 for d in self.docs(index).values() if matches(d, query))}

    # ------------------------------------------------------------------ doc ops

    async def get(self, *, index: str, id: str, _source: bool = True, **_kw: Any) -> dict[str, Any]:
        doc = self.docs(index).get(id)
        if doc is None:
            # A real cluster 404s; a config store refreshed against this fake
            # therefore reads revision 0, so a test that pre-seeds a store
            # (``apply_local``) uses ``config_revision=0`` to keep it.
            raise NotFoundError(404, 'not_found', {'_index': index, '_id': id, 'found': False})
        out = {
            '_id': id,
            '_seq_no': self.seq.get((index, id), 1),
            '_primary_term': 1,
            'found': True,
        }
        if _source:
            out['_source'] = copy.deepcopy(doc)
        return out

    async def index(
        self,
        *,
        index: str,
        id: str,
        body: dict[str, Any],
        op_type: str | None = None,
        if_seq_no: int | None = None,
        **_kw: Any,
    ) -> dict[str, Any]:
        from opensearchpy.exceptions import ConflictError

        exists = id in self.docs(index)
        if (op_type == 'create' and exists) or (
            if_seq_no is not None and if_seq_no != self.seq.get((index, id), 1)
        ):
            raise ConflictError(409, 'version_conflict_engine_exception', {})
        self.docs(index)[id] = copy.deepcopy(body)
        self._bump(index, id)
        self.write_calls += 1
        return {'_id': id, 'result': 'updated' if exists else 'created'}

    async def update(
        self,
        *,
        index: str,
        id: str,
        body: dict[str, Any],
        if_seq_no: int | None = None,
        **_kw: Any,
    ) -> dict[str, Any]:
        if if_seq_no is not None and if_seq_no != self.seq.get((index, id), 1):
            raise _ConflictError('409 version conflict')
        self.write_calls += 1
        self.docs(index)[id].update(copy.deepcopy(body['doc']))
        self._bump(index, id)
        return {'result': 'updated'}

    async def mget(
        self, *, body: dict[str, Any], index: str | None = None, **_kw: Any
    ) -> dict[str, Any]:
        self.mget_calls += 1
        out = []
        specs = body.get('docs') or [{'_id': i, '_index': index} for i in body.get('ids', [])]
        for spec in specs:
            idx = str(spec.get('_index') or index)
            doc = self.docs(idx).get(spec['_id'])
            if doc is None:
                out.append({'_id': spec['_id'], 'found': False})
                continue
            out.append(
                {
                    '_index': idx,
                    '_id': spec['_id'],
                    'found': True,
                    '_source': copy.deepcopy(doc),
                    '_seq_no': self.seq.get((idx, spec['_id']), 1),
                    '_primary_term': 1,
                }
            )
        return {'docs': out}

    async def bulk(self, *, body: list[dict[str, Any]], **_kw: Any) -> dict[str, Any]:
        self.bulk_calls += 1
        self.write_calls += 1
        items = []
        errors = False
        lines = iter(body)
        for action in lines:
            ((op, meta),) = action.items()
            idx, doc_id = meta['_index'], meta['_id']
            if op == 'delete':
                # A delete action has no source line.
                if 'if_seq_no' in meta and meta['if_seq_no'] != self.seq.get((idx, doc_id), 1):
                    errors = True
                    items.append({op: {'_id': doc_id, 'status': 409, 'error': {'type': 'vc'}}})
                    continue
                found = self.docs(idx).pop(doc_id, None) is not None
                items.append({op: {'_id': doc_id, 'status': 200 if found else 404}})
                continue
            payload = next(lines)
            if op == 'index':
                self.docs(idx)[doc_id] = copy.deepcopy(payload)
                self._bump(idx, doc_id)
                items.append({op: {'_id': doc_id, 'status': 201}})
                continue
            if op == 'create':
                if doc_id in self.docs(idx):
                    errors = True
                    items.append(
                        {op: {'_id': doc_id, 'status': 409, 'error': {'type': 'version_conflict'}}}
                    )
                    continue
                self.docs(idx)[doc_id] = copy.deepcopy(payload)
                self._bump(idx, doc_id)
                items.append({op: {'_id': doc_id, 'status': 201}})
                continue
            if op != 'update':
                raise NotImplementedError(op)
            if doc_id not in self.docs(idx):
                errors = True
                items.append({op: {'_id': doc_id, 'status': 404, 'error': {'type': 'nf'}}})
                continue
            if 'if_seq_no' in meta and meta['if_seq_no'] != self.seq.get((idx, doc_id), 1):
                errors = True
                items.append(
                    {
                        op: {
                            '_id': doc_id,
                            'status': 409,
                            'error': {'type': 'version_conflict_engine_exception'},
                        }
                    }
                )
                continue
            self.docs(idx)[doc_id].update(copy.deepcopy(payload['doc']))
            self._bump(idx, doc_id)
            items.append({op: {'_id': doc_id, 'status': 200, 'result': 'updated'}})
        return {'errors': errors, 'items': items}


class _Indices:
    def __init__(self, parent: QueryFakeOpenSearch) -> None:
        self.parent = parent
        self.refreshed: list[str] = []

    async def refresh(self, *, index: str, **_kw: Any) -> dict[str, Any]:
        self.refreshed.append(index)
        return {}

    async def exists(self, *, index: str) -> bool:
        return index in self.parent.store

    async def get_settings(self, *, index: str, **_kw: Any) -> dict[str, Any]:
        window = str(self.parent.max_inner_result_window)
        return {index: {'settings': {'index': {'max_inner_result_window': window}}}}

    async def put_settings(self, *, index: str, body: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        self.parent.settings_puts.append({'index': index, 'body': body})
        flat = body.get('index', body)
        value = flat.get('max_inner_result_window', body.get('index.max_inner_result_window'))
        if value is not None:
            self.parent.max_inner_result_window = int(value)
        return {'acknowledged': True}


class NearRealTimeFakeOpenSearch(QueryFakeOpenSearch):
    """A fake whose searches and counts see only what the last refresh published.

    Real OpenSearch publishes a write to search only on a refresh (every second by
    default, or at once with ``refresh=True`` / ``'wait_for'`` on the write). A bulk
    write without a refresh policy is therefore invisible to the next count.
    """

    def __init__(self, indexes: dict[str, dict[str, dict[str, Any]]] | None = None) -> None:
        super().__init__(indexes)
        self._published = copy.deepcopy(self.store)

    async def bulk(
        self, *, body: list[dict[str, Any]], refresh: bool | str = False, **kw: Any
    ) -> dict[str, Any]:
        resp = await super().bulk(body=body, **kw)
        if refresh:
            self._published = copy.deepcopy(self.store)
        return resp

    async def search(self, **kw: Any) -> dict[str, Any]:
        live, self.store = self.store, self._published
        try:
            return await super().search(**kw)
        finally:
            self.store = live

    async def count(self, *, index: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        live, self.store = self.store, self._published
        try:
            return await super().count(index=index, body=body)
        finally:
            self.store = live


def in_proposal_queue(doc: dict[str, Any]) -> bool:
    """Whether a fake item document is in the new-class queue: flagged (or a pending VLM
    proposal), no class, no empty VLM answer, and not held out, excluded or dismissed. The queue
    itself is ``review_tabs.TABS['new_class_proposals']``, proved on PostgreSQL by
    ``tests/db/test_review_new_class_queue.py``; this is its hand-written twin over the fake's
    OpenSearch-shaped documents."""
    return (
        not (doc.get('class_excluded') or doc.get('test_holdout') or doc.get('review_dismissed_at'))
        and bool(doc.get('needs_new_class') or doc.get('class_source') == 'vlm_new_class_pending')
        and not doc.get('vlm_class_empty_reason')
        and doc.get('class_id') is None
    )


def proposal_ids_stand_in(fake: QueryFakeOpenSearch, index: str) -> Any:
    """Stands in for ``review_resolve._pending_crop_ids``: the open proposals of a term among the
    fake's documents (the record read is ``tests/db/test_review_queue.py``)."""

    async def pending(_session: Any, label: str) -> list[str]:
        return [
            crop_id
            for crop_id, doc in fake.store[index].items()
            if in_proposal_queue(doc) and doc.get('vlm_proposed_class') == label
        ]

    return pending
