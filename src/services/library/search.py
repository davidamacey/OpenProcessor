"""The library search: words, meaning and a photo as the example, fused, and the suggestions.

One search box. The typed words go to two lists over the photos the library filter keeps: the words
list (``photo_search`` through ``websearch_to_tsquery('simple', ...)``, so a quoted phrase matches in
sequence and an unknown word matches nothing) and the meaning list (the frame vector space, the
filter running inside the vector search: :mod:`src.services.vector_index.search`). The lists are
fused by reciprocal rank (:func:`fuse_ranked`); a typed query that equals the name, a label or a phrase of a
thing of the library (:mod:`src.services.library.meanings`) adds a third list, the stored matches of that
thing, best first (:func:`stored_match_keys`). The meaning list drops every hit whose cosine is
below the search floor of the library's frame model (:mod:`src.domain.search_floor`), so a word with
nothing to show ("dog" in a library with no dog) answers a shorter list, not the nearest photos; a
model with no floor drops nothing and the words list is never cut. A photo as the example is a
meaning list made from its stored vector.

The text is encoded before the database session opens (:func:`encode_query_text`), so no session is
held across the encoder (LANE_RULES 3.10). The ranked lists are read to a bound (:data:`SEARCH_DEPTH`)
and paged from it by a cursor holding the rank reached: a page never uses ``OFFSET`` and a search
never reads more than the bound. A ``person`` filter narrows both lists to the photos holding a face of
that person (a merged person counts as the person it was merged into).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from src.db.queries.item_filter.registry import FilterSql
from src.db.repos import library_search_reads as reads, meaning_reads, vector_search
from src.db.repos.photo_reads import pin_image_ids
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import project_tx
from src.domain.country_names import COUNTRY_NAMES
from src.domain.embedding_spaces import Target
from src.domain.library_filter import LibraryFilterSpec
from src.domain.list_totals import Total
from src.domain.place_keys import admin1_key, country_key, locality_key
from src.domain.search_floor import floor_key, search_floor
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.schemas.curation.library_organise import LibraryFilter, PhotoNeighbours
from src.schemas.curation.library_search import (
    LibrarySearch,
    SearchSuggest,
    SearchTile,
    SuggestItem,
)
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.curation.semantic_search import text_vectors
from src.services.embedding_spaces.resolve import embedding_space
from src.services.library import query, settings, timeline
from src.services.library.exclusion_filters import view_filter
from src.services.library.meanings import document
from src.services.library.people.listing import person_wire
from src.services.library.tiles import keyed_tiles_for
from src.services.rejections import rejection
from src.services.vector_index.search import search_space


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope
    from src.db.repos.vector_search import Hit
    from src.domain.embedding_spaces import ResolvedSpace
    from src.schemas.curation.library_organise import NeighboursQuery, PhotoTile, SearchTerms
    from src.schemas.curation.library_search import SearchQuery, SuggestQuery
    from src.services.curation.semantic_search_run import QueryVector

# The constant of reciprocal rank fusion and the research run R3's confirmation of it: a hit at rank
# r adds 1 / (RRF_RANK_CONSTANT + r) (Cormack, Clarke and Buettcher, SIGIR 2009).
RRF_RANK_CONSTANT = 60
SEARCH_DEPTH = 500
"""How many ranked photos each list reads; the fused list holds at most twice this."""
_SORT_ID = 'library_search'


def fuse_ranked(lists: Sequence[Sequence[int]], constant: int = RRF_RANK_CONSTANT) -> list[int]:
    """The keys of every list fused by reciprocal rank: a key at rank ``r`` (from 1) of a list adds
    ``1 / (constant + r)``; best first, ties by key (newest first), each key once. Any number of
    lists: a list of a meaning joins the fusion as one more."""
    scores: dict[int, float] = {}
    for ranked in lists:
        for rank, key in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (constant + rank)
    return sorted(scores, key=lambda k: (-scores[k], -k))


async def encode_query_text(
    pe_encoder: Any, executor: Any, text: str, space: ResolvedSpace
) -> QueryVector:
    """The vector of ``text`` in ``space`` (the text tower of its model, off the event loop). Call it
    before a database session opens.

    Raises:
        EmbeddingSpaceError: the space needs a text model this API does not serve (422).
    """
    return (await text_vectors(pe_encoder, executor, text, [space]))[space.space_key]


async def frame_space() -> ResolvedSpace:
    """The library's primary frame space (404/409 ``EmbeddingSpaceError`` when none is registered)."""
    return await embedding_space(Target.FRAME, None)


def above_floor(hits: Sequence[Hit], space: ResolvedSpace) -> list[Hit]:
    """The hits at or above the search floor of the model of ``space``; all of them when the model
    has no floor."""
    floor = search_floor(floor_key(space.model_key, space.model_version))
    if floor is None:
        return list(hits)
    return [h for h in hits if h.score >= floor]


@dataclass(frozen=True)
class Ranked:
    """The fused photo keys, the cosine of those the meaning list found, and whether a list stopped
    at the bound (more could match)."""

    keys: list[int]
    cosines: dict[int, float]
    bounded: bool


def _words_of(q: str | None) -> str | None:
    return None if q is None or not q.strip() else q.strip()


async def meaning_hits(
    session: AsyncSession,
    project_id: uuid.UUID,
    space: ResolvedSpace,
    vector: str,
    built: query.BuiltList,
    excluded: int | None,
) -> list[Hit]:
    where = FilterSql(' AND '.join(built.where), dict(built.params))
    found = await search_space(
        session,
        project_id,
        space,
        vector,
        where,
        depth=SEARCH_DEPTH,
        excluded_key=excluded,
        count_missing=False,
    )
    return above_floor(found.hits, space)


async def _example_vector(
    session: AsyncSession, project_id: uuid.UUID, space: ResolvedSpace, image_id: str
) -> tuple[str, int]:
    try:
        keys = await photo_keys_by_image_id(session, project_id, [image_id])
    except WireIdError as exc:
        raise rejection(404, 'not_found', f'photo {image_id!r} is not in this library') from exc
    photo_key = keys.get(to_wire(to_uuid(image_id)))
    if photo_key is None:
        raise rejection(404, 'not_found', f'photo {image_id!r} is not in this library')
    stored = await vector_search.stored_vector(session, space.vector_table, photo_key)
    if stored is None:
        raise rejection(
            409, 'crop_not_embedded', f'photo {image_id!r} has no vector in {space.space_key}'
        )
    return stored, photo_key


async def stored_match_keys(
    session: AsyncSession, project_id: uuid.UUID, name: str, built: query.BuiltList
) -> list[int]:
    """The best photos of the thing called ``name`` (at most :data:`meaning_reads.TOP_LIMIT`, best score
    first) inside the filter and the view clauses of ``built``; none when the library has no such thing.
    These are the stored matches of the meanings build, not the cosines of this query."""
    key = await meaning_reads.meaning_key_named(session, project_id, name)
    if key is None:
        return []
    return await meaning_reads.top_photos_of_meaning(
        session,
        project_id,
        key,
        meaning_reads.TOP_LIMIT,
        where=built.where,
        params=built.params,
    )


async def named_thing(
    session: AsyncSession,
    project_id: uuid.UUID,
    loaded: document.LoadedSet | None,
    words: str | None,
) -> str | None:
    """The name of the thing the typed ``words`` equal (name, label in the library's language or
    English, or a phrase), ``None`` when none does."""
    if loaded is None or words is None:
        return None
    language = (await settings.read_values(session, project_id)).language
    return document.named_by(loaded.body, words, language or document.FALLBACK_LANGUAGE)


async def rank(
    session: AsyncSession,
    scope: FilterScope,
    project_id: uuid.UUID,
    f: LibraryFilterSpec,
    *,
    words: str | None,
    space: ResolvedSpace,
    vector: str | None,
    excluded: int | None = None,
    stored_name: str | None = None,
) -> Ranked:
    """The words list, the meaning list and, when ``stored_name`` names a thing, its stored matches
    inside the filter ``f``, fused (session inside ``project_tx``; the vector made before it)."""
    built = query.build(scope, query.ListSpec(f))
    lists: list[list[int]] = []
    cosines: dict[int, float] = {}
    bounded = False
    if words is not None:
        keys = await reads.ranked_words(
            session, built.where, built.params, words, limit=SEARCH_DEPTH
        )
        lists.append(keys)
        bounded = bounded or len(keys) >= SEARCH_DEPTH
    if vector is not None:
        hits = await meaning_hits(session, project_id, space, vector, built, excluded)
        lists.append([h.item_key for h in hits])
        cosines = {h.item_key: h.score for h in hits}
        bounded = bounded or len(hits) >= SEARCH_DEPTH
    if stored_name is not None:
        stored = await stored_match_keys(session, project_id, stored_name, built)
        lists.append(stored)
        bounded = bounded or len(stored) >= meaning_reads.TOP_LIMIT
    return Ranked(fuse_ranked(lists), cosines, bounded)


def _start(cursor: str | None) -> int:
    if cursor is None:
        return 0
    last = decode_cursor(cursor, sort_id=_SORT_ID)
    if len(last) != 1 or not isinstance(last[0], int) or isinstance(last[0], bool) or last[0] < 0:
        msg = 'cursor is not one this search served'
        raise CursorError(msg)
    return int(last[0])


@dataclass(frozen=True)
class TextEncoder:
    """How the route reaches the text tower: ``get`` returns the ready encoder (or refuses 503) and
    ``executor`` runs it off the event loop. Nothing is touched until a search has words."""

    get: Callable[[], Any]
    executor: Any


async def search_library(
    session: AsyncSession, project_id: uuid.UUID, q: SearchQuery, encoder: TextEncoder
) -> LibrarySearch:
    """One page of the search ``q``: the photos of the filter ranked by words and meaning, or like
    the example photo. With neither, the photos the filter selects, newest taken first (the
    timeline's list and cursor, score 0.0); no photos when there is no filter either.

    Raises 400 (``ValueError``) for a query with both words and an example photo, a malformed filter
    value (a person id included) or cursor.
    """
    f = timeline.filter_of(q)
    prepared = await _prepare(q, encoder)
    if prepared.space is None and f != LibraryFilterSpec():
        return await _listed(session, project_id, f, q)
    start = _start(q.cursor)
    async with project_tx(session, project_id):
        scope = await timeline.scope_for(session, project_id, f)
        found = await _ranked_in(session, scope, project_id, f, q, prepared)
        if found is None:
            return _answer(Ranked([], {}, bounded=False), [], 0, q.limit, '')
        ranked, echo = found
        tiles = await keyed_tiles_for(session, scope, ranked.keys[start : start + q.limit])
    return _answer(ranked, tiles, start, q.limit, echo)


async def _listed(
    session: AsyncSession, project_id: uuid.UUID, f: LibraryFilterSpec, q: SearchQuery
) -> LibrarySearch:
    """The filter-only search: one page of the timeline list of ``f`` with the timeline's defaults
    (stacks collapsed, low quality hidden by the setting), so the list is the grid's own."""
    async with project_tx(session, project_id):
        scope = await timeline.scope_for(session, project_id, f)
        spec = query.ListSpec(timeline.defaulted(scope, f))
        built = query.build(scope, spec)
        total = query.carried_total(q.cursor, built.sort.sort_id)
        if total is None:
            total = await query.count(session, scope, spec)
        page = await query.page_keys(
            session, scope, spec, cursor=q.cursor, limit=q.limit, carry=total.as_wire()
        )
        tiles = await keyed_tiles_for(session, scope, page.photo_keys)
    photos = [SearchTile(**tile.model_dump(), score=0.0) for _key, tile in tiles]
    return LibrarySearch(
        photos=photos, next_cursor=page.next_cursor, query_echo='', **total.as_wire()
    )


async def search_neighbours(
    session: AsyncSession,
    project_id: uuid.UUID,
    image_id: str,
    q: NeighboursQuery,
    encoder: TextEncoder,
) -> PhotoNeighbours:
    """The photos before and after ``image_id`` in the ranked list :func:`search_library` serves for
    the same words, example photo and filter, its 0-based place in that list and its total. The list
    is ranked again here (the words are encoded again, the fusion is the same), so what the viewer
    steps through is what the results grid showed. A photo the search leaves out has no position and
    no neighbours.

    Raises:
        PhotoNotInLibraryError: the photo is not in the library (404).
        ValueError: both words and an example photo, or a malformed filter value (400).
    """
    f = timeline.filter_of(q)
    prepared = await _prepare(q, encoder)
    if prepared.space is None and f != LibraryFilterSpec():
        return await timeline.neighbours(
            session, project_id, image_id, q.model_copy(update={'context': 'timeline'})
        )
    async with project_tx(session, project_id):
        scope = await timeline.scope_for(session, project_id, f)
        own = await timeline.photo_key(session, project_id, image_id)
        found = await _ranked_in(session, scope, project_id, f, q, prepared)
        ranked = Ranked([], {}, bounded=False) if found is None else found[0]
        total = _total(ranked)
        if own not in ranked.keys:
            return PhotoNeighbours(
                previous_image_id=None, next_image_id=None, position=None, **total.as_wire()
            )
        at = ranked.keys.index(own)
        previous_key = ranked.keys[at - 1] if at > 0 else None
        next_key = ranked.keys[at + 1] if at + 1 < len(ranked.keys) else None
        ids = await pin_image_ids(session, [k for k in (previous_key, next_key) if k is not None])
    return PhotoNeighbours(
        previous_image_id=None if previous_key is None else ids[previous_key],
        next_image_id=None if next_key is None else ids[next_key],
        position=at,
        **total.as_wire(),
    )


class _Prepared(NamedTuple):
    """What a search needs before its database session opens."""

    words: str | None
    space: ResolvedSpace | None
    vector: QueryVector | None
    loaded: document.LoadedSet | None


async def _prepare(terms: SearchTerms, encoder: TextEncoder) -> _Prepared:
    """The words, the frame space and the encoded words a search of ``terms`` needs; nothing when it
    has neither words nor an example. Runs before the database session opens."""
    words = _words_of(terms.q)
    if words is not None and terms.example_image_id is not None:
        msg = 'give q or example_image_id, not both'
        raise ValueError(msg)
    loaded = None if words is None else await document.load_set()
    space = None if words is None and terms.example_image_id is None else await frame_space()
    vector = None
    if words is not None and space is not None:
        vector = await encode_query_text(encoder.get(), encoder.executor, words, space)
    return _Prepared(words, space, vector, loaded)


async def _ranked_in(
    session: AsyncSession,
    scope: FilterScope,
    project_id: uuid.UUID,
    f: LibraryFilterSpec,
    terms: SearchTerms,
    prepared: _Prepared,
) -> tuple[Ranked, str] | None:
    """The ranked list of the search and the query as it was understood, or ``None`` when the search
    has neither words nor an example (the filter is still checked by building it)."""
    words, space, vector, loaded = prepared
    if space is None:
        query.build(scope, query.ListSpec(f))
        return None
    if terms.example_image_id is not None:
        stored, example_key = await _example_vector(
            session, project_id, space, terms.example_image_id
        )
        ranked = await rank(
            session,
            scope,
            project_id,
            f,
            words=None,
            space=space,
            vector=stored,
            excluded=example_key,
        )
        return ranked, f'like {terms.example_image_id}'
    ranked = await rank(
        session,
        scope,
        project_id,
        f,
        words=words,
        space=space,
        vector=None if vector is None else vector.literal,
        stored_name=await named_thing(session, project_id, loaded, words),
    )
    return ranked, words or ''


def _total(ranked: Ranked) -> Total:
    count = len(ranked.keys)
    return Total(count, capped=True) if ranked.bounded else Total.exact(count)


def _answer(
    ranked: Ranked, tiles: list[tuple[int, PhotoTile]], start: int, limit: int, echo: str
) -> LibrarySearch:
    """The page: each tile with the cosine of the meaning list (0.0 for a photo only the words found)."""
    end = start + limit
    next_cursor = encode_cursor(_SORT_ID, [end]) if end < len(ranked.keys) else None
    total = _total(ranked)
    photos = [
        SearchTile(**tile.model_dump(), score=round(ranked.cosines.get(key, 0.0), 4))
        for key, tile in tiles
    ]
    return LibrarySearch(photos=photos, next_cursor=next_cursor, query_echo=echo, **total.as_wire())


def _suggest_names(prefix: str) -> list[tuple[str, str]]:
    low = prefix.casefold()
    return sorted(
        ((code, name) for code, name in COUNTRY_NAMES.items() if name.casefold().startswith(low)),
        key=lambda pair: pair[1],
    )[: reads.SUGGEST_LIMIT]


def _item(kind: Any, label: str, **fields: Any) -> SuggestItem:
    return SuggestItem(kind=kind, label=label, filter=LibraryFilter(**fields))


async def suggest(session: AsyncSession, project_id: uuid.UUID, q: SuggestQuery) -> SearchSuggest:
    """What the typed prefix could mean: places the library holds, keywords, albums, classes, and the
    words themselves as a text search; people are the named, visible ones with a photo. Each item
    carries the filter to apply; a camera is not suggested. Under a hide rule nothing it names is
    offered: a person, a class, its words as a text search, nor a place, album or keyword no photo in
    view holds."""
    prefix = q.q.strip()
    if not prefix:
        return SearchSuggest(items=[])
    async with project_tx(session, project_id):
        countries = _suggest_names(prefix)
        found = await view_filter(session, project_id)
        view = reads.SuggestView(sorted(found.hidden_persons), found.where, found.params)
        held = await reads.countries_held(session, project_id, [c for c, _n in countries], view)
        regions = await reads.suggest_regions(session, project_id, prefix, view)
        towns = await reads.suggest_towns(session, project_id, prefix, view)
        people = await reads.suggest_people(session, project_id, prefix, view)
        keywords = await reads.suggest_keywords(session, project_id, prefix, view)
        albums = await reads.suggest_albums(session, project_id, prefix, view)
        classes = await reads.suggest_classes(
            session, project_id, prefix, sorted(found.hidden_classes)
        )
    items = [_item('place', name, place=[country_key(c)]) for c, name in countries if c in held]
    items += [
        _item('place', f'{name}, {COUNTRY_NAMES.get(c, c)}', place=[admin1_key(c, code)])
        for c, code, name in regions
    ]
    items += [_item('place', name, place=[locality_key(gid)]) for gid, name, _c, _a, _an in towns]
    items += [_item('person', name, person=[person_wire(pid)]) for pid, name in people]
    items += [_item('keyword', k, keyword=[k]) for k in keywords]
    items += [_item('album', title, album=to_wire(aid)) for aid, title in albums]
    items += [_item('class', name, class_name=[name]) for name in classes]
    if prefix.casefold() not in found.hidden_texts:
        items.append(_item('text', prefix, text=prefix))
    return SearchSuggest(items=items)


__all__ = [
    'RRF_RANK_CONSTANT',
    'SEARCH_DEPTH',
    'Ranked',
    'TextEncoder',
    'above_floor',
    'encode_query_text',
    'frame_space',
    'fuse_ranked',
    'named_thing',
    'rank',
    'search_library',
    'search_neighbours',
    'stored_match_keys',
    'suggest',
]
