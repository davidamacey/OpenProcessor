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

A search with a class filter and neither words nor an example is the class's own list (:func:`class_ranked`):
the photos and videos the filter keeps, each as strong as its best evidence of the named classes (a photo's
best item, a video's best track), the strongest first, read to the same bound and paged by the same cursor;
each video opens where its best track is seen. Any other filter-only search is the timeline's list.

On the first page of a typed query of at least :data:`COLLECTION_MIN_CHARS` characters the answer also names
the events, trips, albums and memories whose title, description or note match the words
(:func:`collections_found`): at most ten, each served only while it holds a photo the person may see.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, NamedTuple

from src.config.project_context import project_api_base
from src.db.queries.item_filter.registry import FilterSql
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import (
    entity_words,
    library_event_reads,
    library_memory_reads as eligible_reads,
    library_memory_views as memory_views,
    library_search_reads as reads,
    library_smart_albums as smart_album_repo,
    library_video_reads,
    meaning_reads,
    vector_search,
    video_object_reads as object_reads,
)
from src.db.repos.photo_reads import pin_media_kinds, pin_pictures
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import project_tx
from src.domain.country_names import COUNTRY_NAMES
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_rules import MEANING_LIKE, holds_meaning, split_meaning
from src.domain.list_totals import Total
from src.domain.neighbour_window import around
from src.domain.place_keys import admin1_key, country_key, locality_key
from src.domain.search_floor import floor_key, search_floor
from src.domain.video_words import MOMENTS_NONE_WORDS
from src.domain.wire_ids import WireIdError, parse_dashed, to_uuid, to_wire
from src.schemas.curation.library_organise import (
    DEFAULT_PAGE,
    LibraryFilter,
    PhotoNeighbours,
    SearchTerms,
)
from src.schemas.curation.library_search import (
    LibrarySearch,
    SearchQuery,
    SearchSuggest,
    SearchTile,
    SuggestItem,
)
from src.schemas.curation.library_today import CollectionHit
from src.schemas.curation.library_video_analysis import VideoMoments
from src.services.curation.image_facts import picture_thumbnail_url
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.curation.semantic_search import text_vectors
from src.services.embedding_spaces.resolve import embedding_space
from src.services.library import event_lists, identity_text_filter, query, settings, timeline
from src.services.library.exclusion_filters import view_filter, visible_photo_keys
from src.services.library.meanings import document
from src.services.library.memories.eligibility import eligibility
from src.services.library.people.listing import person_wire
from src.services.library.search_language import search_text
from src.services.library.tiles import keyed_tiles_for
from src.services.library.video import moments
from src.services.rejections import rejection
from src.services.vector_index.search import search_space


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope
    from src.db.repos.vector_search import Hit
    from src.domain.embedding_spaces import ResolvedSpace
    from src.schemas.curation.library_organise import NeighboursQuery, PhotoTile
    from src.schemas.curation.library_search import SuggestQuery
    from src.services.curation.semantic_search_run import QueryVector

# The constant of reciprocal rank fusion and the research run R3's confirmation of it: a hit at rank
# r adds 1 / (RRF_RANK_CONSTANT + r) (Cormack, Clarke and Buettcher, SIGIR 2009).
RRF_RANK_CONSTANT = 60
SEARCH_DEPTH = 500
COLLECTION_MIN_CHARS = 2
"""A typed query shorter than this names no collections: one letter would match half the titles."""
KIND_LABELS = {
    'en': {'event': 'Event', 'trip': 'Trip', 'album': 'Album', 'memory': 'Memory'},
}
"""The kind of a collection hit in the library's language (the languages of ``settings.TITLE_LANGUAGES``)."""
"""How many ranked photos each list reads; the fused list holds at most twice this."""
_SORT_ID = 'library_search'


def fuse_ranked(
    lists: Sequence[Sequence[int]],
    constant: int = RRF_RANK_CONSTANT,
    weights: Sequence[float] | None = None,
) -> list[int]:
    """The keys of every list fused by reciprocal rank: a key at rank ``r`` (from 1) of a list adds
    ``weight / (constant + r)``; best first, ties by key (newest first), each key once. Any number of
    lists: a list of a meaning joins the fusion as one more. ``weights`` gives each list's factor (1 for
    every list when omitted): the sum of Cormack, Clarke and Buettcher with a factor per list, which the
    paper does not have (every list weighs the same there; Elasticsearch's RRF retriever keeps that), used
    here only for the exact-word video arms (:data:`moments.EXACT_WORD_WEIGHT`)."""
    scores: dict[int, float] = {}
    for n, ranked in enumerate(lists):
        weight = 1.0 if weights is None else weights[n]
        for rank, key in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + weight / (constant + rank)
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


async def video_frame_space() -> ResolvedSpace | None:
    """The library's primary ``video_frame`` space, ``None`` when it has none yet (the picture arm is then
    left out; the text and caption arms do not read a vector)."""
    try:
        return await embedding_space(Target.VIDEO_FRAME, None)
    except EmbeddingSpaceError as exc:
        if exc.code == 'embedding_space_not_found':
            return None
        raise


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
    moments: dict[int, moments.Span] = field(default_factory=dict)
    """The span of each video among ``keys`` the moment arms found (a video only the words list found has none)."""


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
    *,
    language: str | None = None,
    english: str | None = None,
) -> str | None:
    """The name of the thing the typed ``words`` equal (name, label in ``language``, the library's own
    when none is given, or English, or a phrase), ``None`` when none does. For a translated search the
    ``english`` text counts too."""
    if loaded is None or words is None:
        return None
    if language is None:
        language = (await settings.read_values(session, project_id)).language
    named = document.named_by(loaded.body, words, language or document.FALLBACK_LANGUAGE)
    if named is None and english is not None and english != words:
        named = document.named_by(loaded.body, english, document.FALLBACK_LANGUAGE)
    return named


def _echo(words: str | None, note: str | None) -> str:
    """The words as the page shows them, with the sentence about their translation after them."""
    return (words or '') if note is None else f'{words or ""} ({note})'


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
    video_space: ResolvedSpace | None = None,
) -> Ranked:
    """The words list, the meaning list and, when ``stored_name`` names a thing, its stored matches
    inside the filter ``f``, fused (session inside ``project_tx``; the vector made before it). Typed words
    also read the moment arms of the videos the filter keeps (:mod:`src.services.library.video.moments`:
    the tracks of the class the words name, the picture in ``video_space``, words read in the picture,
    captions), each a list of videos in the fusion."""
    built = query.build(scope, query.ListSpec(f))
    lists: list[list[int]] = []
    weights: list[float] = []
    cosines: dict[int, float] = {}
    bounded = False
    if words is not None:
        keys = await reads.ranked_words(
            session,
            built.where,
            built.params,
            words,
            limit=SEARCH_DEPTH,
            plates=scope.identity_text_searchable,
        )
        lists.append(keys)
        weights.append(1.0)
        bounded = bounded or len(keys) >= SEARCH_DEPTH
        plates = await identity_text_filter.typed_text_keys(
            session, project_id, built.where, built.params, words, limit=SEARCH_DEPTH
        )
        if plates:
            lists.append(plates)
            weights.append(1.0)
            bounded = bounded or len(plates) >= SEARCH_DEPTH
    if vector is not None:
        hits = await meaning_hits(session, project_id, space, vector, built, excluded)
        lists.append([h.item_key for h in hits])
        weights.append(1.0)
        cosines = {h.item_key: h.score for h in hits}
        bounded = bounded or len(hits) >= SEARCH_DEPTH
    if stored_name is not None:
        stored = await stored_match_keys(session, project_id, stored_name, built)
        lists.append(stored)
        weights.append(1.0)
        bounded = bounded or len(stored) >= meaning_reads.TOP_LIMIT
    found: dict[int, moments.Span] = {}
    if words is not None:
        arms = await moments.library_arms(
            session,
            project_id,
            words,
            vector=vector,
            space=video_space,
            where=built.where,
            params=built.params,
            floor=above_floor,
        )
        for arm in arms:
            lists.append(arm.keys)
            weights.append(arm.weight)
            cosines.update({k: c for k, c in arm.cosines.items() if k not in cosines})
            bounded = bounded or arm.bounded
        found = moments.pick(arms)
    return Ranked(fuse_ranked(lists, weights=weights), cosines, bounded, found)


async def class_ranked(
    session: AsyncSession, scope: FilterScope, project_id: uuid.UUID, f: LibraryFilterSpec
) -> Ranked:
    """The photos and videos the filter ``f`` keeps (it names a class), strongest evidence of its classes first,
    at most :data:`SEARCH_DEPTH`; each video with its best track as its moment (session inside ``project_tx``).
    The detector's confidence is pooled by the maximum, per photo over its items and per video over its tracks,
    so a video in which the class is seen clearly once comes before one with a doubtful glimpse."""
    built = query.build(scope, query.ListSpec(f))
    families = scope.class_families if isinstance(scope, LibraryScope) else {}
    ids = sorted({i for name in f.class_name or () for i in families.get(name, ())})
    names = await moments.object_names(session, project_id, scope, f.class_name or (), None)
    photos, photos_bounded = await reads.best_items(
        session, project_id, ids, built.where, built.params, cap=SEARCH_DEPTH
    )
    videos = await moments.object_arm(session, project_id, names, built.where, built.params)
    strength = dict(photos)
    for key, span in videos.spans.items():
        strength[key] = max(strength.get(key, 0.0), span.strength)
    keys = sorted(strength, key=lambda k: (-strength[k], -k))[:SEARCH_DEPTH]
    bounded = videos.bounded or photos_bounded or len(strength) > SEARCH_DEPTH
    return Ranked(keys, {}, bounded, {k: videos.spans[k] for k in keys if k in videos.spans})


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
    """How the route reaches the text tower: ``get`` returns the ready tower of a space's text model
    (or refuses 503) and ``executor`` runs it off the event loop. Nothing is touched until a search
    has words."""

    get: Callable[[ResolvedSpace], Any]
    executor: Any


EXAMPLE_ERASED_SENTENCE = (
    'The example photo of this saved search was erased; these are the photos found without it.'
)


async def _stored_rule(
    session: AsyncSession, project_id: uuid.UUID, smart_album_id: str
) -> dict[str, Any] | None:
    """The stored rule of the smart album ``smart_album_id`` (``None``: none such, or not an id)."""
    if parse_dashed(smart_album_id) is None:
        return None
    wanted = smart_album_id
    found = await smart_album_repo.stored_rules(session, project_id, [wanted])
    return dict(found[0].rule) if found else None


async def photo_present(session: AsyncSession, project_id: uuid.UUID, image_id: str) -> bool:
    try:
        found = await photo_keys_by_image_id(session, project_id, [image_id])
    except WireIdError:
        return False
    return bool(found)


def _anded(rest: dict[str, Any] | None, own: str | None) -> str | None:
    """The rule a list asks for: the saved search's remaining terms and the caller's own ``rule``,
    both kept as groups of one AND."""
    if own is None:
        return None if rest is None else json.dumps(rest)
    if rest is None:
        return own
    return json.dumps({'match': 'all', 'rules': [{'group': json.loads(own)}, {'group': rest}]})


async def saved_terms(
    session: AsyncSession, project_id: uuid.UUID, rule: dict[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """What a saved search's ``rule`` asks of the search route as search terms (``q``,
    ``example_image_id`` and the ``rule`` of its other terms), and the sentence to serve when its
    example photo was erased (the search then runs without it)."""
    meaning, rest = split_meaning(rule)
    words: str | None = None
    example: str | None = None
    note: str | None = None
    if meaning['op'] == MEANING_LIKE:
        async with project_tx(session, project_id):
            present = await photo_present(session, project_id, str(meaning['value']))
        example = str(meaning['value']) if present else None
        note = None if present else EXAMPLE_ERASED_SENTENCE
    else:
        words = str(meaning['value'])
    return {'q': words, 'example_image_id': example, 'rule': rest}, note


async def open_saved[Q: (SearchQuery, NeighboursQuery)](
    session: AsyncSession, project_id: uuid.UUID, q: Q
) -> tuple[Q, str | None]:
    """``q`` with its ``smart_album`` replaced by what that saved search keeps (its words or example
    photo, and its other terms ANDed with ``q``'s own ``rule``), and the sentence to serve when the
    example photo was erased. A ``smart_album`` that holds no meaning search (or none at all) is left to
    the filter.

    Raises:
        ValueError: ``q`` also has words or an example photo (400).
    """
    if q.smart_album is None:
        return q, None
    async with project_tx(session, project_id):
        rule = await _stored_rule(session, project_id, q.smart_album)
    if rule is None or not holds_meaning(rule):
        return q, None
    if _words_of(q.q) is not None or q.example_image_id is not None:
        msg = 'give typed words or a saved search, not both'
        raise ValueError(msg)
    terms, note = await saved_terms(session, project_id, rule)
    update = {
        'smart_album': None,
        'q': terms['q'],
        'example_image_id': terms['example_image_id'],
        'rule': _anded(terms['rule'], q.rule),
    }
    return q.model_copy(update=update), note


async def search_library(
    session: AsyncSession, project_id: uuid.UUID, q: SearchQuery, encoder: TextEncoder
) -> LibrarySearch:
    """One page of the search ``q``: the photos of the filter ranked by words and meaning, or like
    the example photo. With neither, the photos the filter selects, newest taken first (the
    timeline's list and cursor, score 0.0); no photos when there is no filter either. A ``smart_album``
    that is a saved search runs as its words or example photo and terms (:func:`open_saved`); its
    ``query_echo`` then says so when its example photo was erased.

    Raises 400 (``ValueError``) for a query with both words and an example photo, a malformed filter
    value (a person id included) or cursor.
    """
    opened, note = await open_saved(session, project_id, q)
    found, said = await _search(session, project_id, opened, encoder)
    return _echoed(found, note, said)


async def video_moments(
    session: AsyncSession,
    project_id: uuid.UUID,
    image_id: uuid.UUID,
    words: str,
    encoder: TextEncoder,
) -> VideoMoments | None:
    """Every span of the video ``image_id`` that the search of ``words`` matches: the same text tower, floors
    and arms as :func:`search_library`, restricted to one video. ``None`` when the library holds no such video
    for the person: it is in the trash, in the locked folder, or left out by a hide-level rule (404).

    Raises 400 (``ValueError``) for empty words."""
    typed = _words_of(words)
    if typed is None:
        msg = 'give the words to find'
        raise ValueError(msg)
    prepared = await _prepare(session, project_id, SearchTerms(q=typed), encoder)
    async with project_tx(session, project_id):
        video = await library_video_reads.video_by_image_id(session, project_id, image_id)
        if video is None or not await visible_photo_keys(session, project_id, [video['photo_key']]):
            return None
        key = int(video['photo_key'])
        found = await moments.moments_in_video(
            session,
            project_id,
            key,
            typed,
            vector=None if prepared.vector is None else prepared.vector.literal,
            space=prepared.video_space,
            floor=above_floor,
            object_names=await object_reads.family_names_of(session, project_id, typed),
        )
        grid = (await moments.storyboards(session, project_id, [key])).get(key)
    return VideoMoments(
        image_id=to_wire(image_id),
        q=_echo(typed, prepared.note),
        moments=[moments.wire(moments.framed(span, grid), to_wire(image_id)) for span in found],
        note='' if found else MOMENTS_NONE_WORDS,
    )


async def preview_saved(
    session: AsyncSession, project_id: uuid.UUID, rule: dict[str, Any], encoder: TextEncoder
) -> LibrarySearch:
    """The first page of the search a saved-search ``rule`` stands for (the preview of an unsaved one)."""
    terms, note = await saved_terms(session, project_id, rule)
    asked = SearchQuery(
        q=terms['q'],
        example_image_id=terms['example_image_id'],
        rule=None if terms['rule'] is None else json.dumps(terms['rule']),
        limit=DEFAULT_PAGE,
    )
    found, said = await _search(session, project_id, asked, encoder)
    return _echoed(found, note, said)


def _echoed(found: LibrarySearch, saved_note: str | None, said: str | None) -> LibrarySearch:
    """``found`` with the echo a saved search sets: its own note first, then the sentence that says the
    words were (or were not) translated; the query's own echo when it is not a saved search."""
    if saved_note is None:
        return found
    echo = saved_note if said is None else f'{saved_note} {said}'
    return found.model_copy(update={'query_echo': echo})


async def _search(
    session: AsyncSession, project_id: uuid.UUID, q: SearchQuery, encoder: TextEncoder
) -> tuple[LibrarySearch, str | None]:
    """The page of ``q`` and the sentence about the translation of its words, when there is one."""
    f = timeline.filter_of(q)
    prepared = await _prepare(session, project_id, q, encoder)
    if prepared.space is None and f != LibraryFilterSpec() and not f.class_name:
        return await _listed(session, project_id, f, q), None
    start = _start(q.cursor)
    async with project_tx(session, project_id):
        scope = await timeline.scope_for(session, project_id, f)
        found = await _ranked_in(session, scope, project_id, f, q, prepared)
        if found is None:
            return _answer(Ranked([], {}, bounded=False), [], 0, q.limit, ''), None
        ranked, echo = found
        page = ranked.keys[start : start + q.limit]
        tiles = await keyed_tiles_for(session, scope, page)
        placed = ranked.moments | await _object_moments(
            session, scope, project_id, f, prepared.words, page, ranked.moments
        )
        ranked = replace(ranked, moments=await moments.framed_by_key(session, project_id, placed))
    named = (
        await collections_found(session, project_id, prepared.words)
        if start == 0 and prepared.words is not None and len(prepared.words) >= COLLECTION_MIN_CHARS
        else []
    )
    return _answer(ranked, tiles, start, q.limit, echo, named), prepared.note


async def _object_moments(
    session: AsyncSession,
    scope: FilterScope,
    project_id: uuid.UUID,
    f: LibraryFilterSpec,
    words: str | None,
    page: Sequence[int],
    placed: dict[int, moments.Span],
) -> dict[int, moments.Span]:
    """The object moment of each video of the ``page`` that no arm placed (``placed``): its best track of the
    classes the request names (its class filter, or else the class its words name). One read for the page's
    keys; nothing is read when the request names no class. The session is inside ``project_tx``."""
    names = await moments.object_names(
        session, project_id, scope, f.class_name or (), None if f.class_name else words
    )
    if not names:
        return {}
    rest = [key for key in page if key not in placed]
    return await moments.object_spans(session, project_id, rest, names)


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
        placed = await _object_moments(session, scope, project_id, f, None, page.photo_keys, {})
        objects_at = await moments.framed_by_key(session, project_id, placed)
    photos = [
        SearchTile(
            **tile.model_dump(),
            score=0.0,
            moment=moments.wire(objects_at[key], tile.image_id) if key in objects_at else None,
        )
        for key, tile in tiles
    ]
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
    """The ``q.reach`` photos before and after ``image_id`` in the ranked list :func:`search_library`
    serves for the same words, example photo and filter, its 0-based place in that list and its
    total. The list is ranked once here (the words are encoded again, the fusion is the same) and the
    window is cut from it, so what the viewer steps through is what the results grid showed. A photo the search leaves out has no position and
    no neighbours.

    Raises:
        PhotoNotInLibraryError: the photo is not in the library (404).
        ValueError: both words and an example photo, or a malformed filter value (400).
    """
    q, _note = await open_saved(session, project_id, q)
    f = timeline.filter_of(q)
    prepared = await _prepare(session, project_id, q, encoder)
    if prepared.space is None and f != LibraryFilterSpec() and not f.class_name:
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
            return PhotoNeighbours(before=[], after=[], position=None, **total.as_wire())
        at = ranked.keys.index(own)
        before_keys, after_keys = around(ranked.keys, at, q.reach)
        pictures = await pin_pictures(session, [*before_keys, *after_keys])
        kinds = await pin_media_kinds(session, [*before_keys, *after_keys])
    return timeline.neighbours_answer(before_keys, after_keys, pictures, kinds, at, total)


class _Prepared(NamedTuple):
    """What a search needs before its database session opens."""

    words: str | None
    space: ResolvedSpace | None
    vector: QueryVector | None
    loaded: document.LoadedSet | None
    language: str | None = None
    """The language of words that are not English (a meaning is named by its label in it); ``None``
    for English, which is read in the library's own language."""
    meaning_text: str | None = None
    """What the text tower encoded: the English of a translated search, else the words."""
    note: str | None = None
    """The served sentence about the translation, when there is one."""
    video_space: ResolvedSpace | None = None
    """The library's ``video_frame`` space the moment search reads, when it has one."""


async def _prepare(
    session: AsyncSession, project_id: uuid.UUID, terms: SearchTerms, encoder: TextEncoder
) -> _Prepared:
    """The words, the frame space and the encoded words a search of ``terms`` needs; nothing when it
    has neither words nor an example. Runs before the database transaction of the search opens (the
    words of another language are translated here, with no transaction open)."""
    words = _words_of(terms.q)
    if words is not None and terms.example_image_id is not None:
        msg = 'give q or example_image_id, not both'
        raise ValueError(msg)
    loaded = None if words is None else await document.load_set()
    space = None if words is None and terms.example_image_id is None else await frame_space()
    if words is None:
        return _Prepared(None, space, None, loaded)
    text = await search_text(session, project_id, words, terms.language)
    vector = None
    if space is not None:
        vector = await encode_query_text(
            encoder.get(space), encoder.executor, text.meaning_text, space
        )
    language = None if text.language == 'en' else text.language
    return _Prepared(
        words,
        space,
        vector,
        loaded,
        language,
        text.meaning_text,
        text.note,
        await video_frame_space(),
    )


async def _ranked_in(
    session: AsyncSession,
    scope: FilterScope,
    project_id: uuid.UUID,
    f: LibraryFilterSpec,
    terms: SearchTerms,
    prepared: _Prepared,
) -> tuple[Ranked, str] | None:
    """The ranked list of the search and the query as it was understood: the class's own list for a class
    filter with neither words nor an example (:func:`class_ranked`), ``None`` for a search with neither and no
    class (the filter is still checked by building it)."""
    words, space = prepared.words, prepared.space
    if space is None and f.class_name:
        return await class_ranked(session, scope, project_id, f), ''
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
        video_space=prepared.video_space,
        vector=None if prepared.vector is None else prepared.vector.literal,
        stored_name=await named_thing(
            session,
            project_id,
            prepared.loaded,
            words,
            language=prepared.language,
            english=prepared.meaning_text,
        ),
    )
    return ranked, _echo(words, prepared.note)


def _total(ranked: Ranked) -> Total:
    count = len(ranked.keys)
    return Total(count, capped=True) if ranked.bounded else Total.exact(count)


def _answer(
    ranked: Ranked,
    tiles: list[tuple[int, PhotoTile]],
    start: int,
    limit: int,
    echo: str,
    collections: list[CollectionHit] | None = None,
) -> LibrarySearch:
    """The page: each tile with the cosine of the meaning list (0.0 for a photo only the words found)."""
    end = start + limit
    next_cursor = encode_cursor(_SORT_ID, [end]) if end < len(ranked.keys) else None
    total = _total(ranked)
    photos = [
        SearchTile(
            **tile.model_dump(),
            score=round(ranked.cosines.get(key, 0.0), 4),
            moment=moments.wire(ranked.moments[key], tile.image_id)
            if key in ranked.moments
            else None,
        )
        for key, tile in tiles
    ]
    return LibrarySearch(
        photos=photos,
        next_cursor=next_cursor,
        query_echo=echo,
        collections=collections or [],
        **total.as_wire(),
    )


@dataclass(frozen=True)
class _Shown:
    """What a person may see of a collection: its title, how many photos and the cover."""

    title: str
    photo_count: int
    cover_url: str | None


async def _album_shown(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[entity_words.CollectionRow]
) -> dict[int, _Shown]:
    """The albums among ``rows`` that hold a photo the library's view keeps, with that count and the
    first photo by time as the cover (one statement by keys: the grid's own filter)."""
    if not rows:
        return {}
    f = LibraryFilterSpec()
    built = query.build(await timeline.scope_for(session, project_id, f), query.ListSpec(f))
    summaries = await library_event_reads.member_summaries(
        session, [r.entity_key for r in rows], built.where, built.params
    )
    covers = await pin_pictures(session, [s.cover_photo_key for s in summaries.values()])
    base = project_api_base()
    shown: dict[int, _Shown] = {}
    for r in rows:
        if (summary := summaries.get(r.entity_key)) is None:
            continue
        cover = covers.get(summary.cover_photo_key) if summary.cover_photo_key is not None else None
        shown[r.entity_key] = _Shown(
            r.name or '',
            summary.n,
            None if cover is None else picture_thumbnail_url(base, cover),
        )
    return shown


async def _memory_shown(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[entity_words.CollectionRow]
) -> dict[int, _Shown]:
    """The memories among ``rows`` that hold a photo a memory may show now (the eligibility of created
    outputs, as the memories list applies it). Opens its own transactions."""
    if not rows:
        return {}
    e = await eligibility(session, project_id)
    keys = [r.entity_key for r in rows]
    async with project_tx(session, project_id):
        counts = await eligible_reads.eligible_counts(
            session, project_id, keys, e.member_where, e.params
        )
        covers = await memory_views.eligible_covers(
            session, project_id, keys, e.member_where, e.params
        )
        pictures = await pin_pictures(session, list(covers.values()))
    base = project_api_base()
    return {
        r.entity_key: _Shown(
            r.name or '',
            counts[r.entity_key],
            picture_thumbnail_url(base, pictures[covers[r.entity_key]]),
        )
        for r in rows
        if counts.get(r.entity_key) and covers.get(r.entity_key) in pictures
    }


async def collections_found(
    session: AsyncSession, project_id: uuid.UUID, words: str
) -> list[CollectionHit]:
    """The events, trips, albums and memories whose title, description or note match ``words``, newest
    change first, at most ten (statement N1), each only while it holds a photo the person may see: an
    event or trip as the events list counts it, an album as the grid does, a memory as the memories list
    does. A dismissed memory and a hidden album are never found. No query per collection: one read for
    the words, then one by keys for each kind. Call it outside ``project_tx``."""
    async with project_tx(session, project_id):
        rows = await entity_words.find_collections(session, project_id, words)
        if not rows:
            return []
        language = (await settings.read_values(session, project_id)).language
        of = {k: [r for r in rows if r.kind == k] for k in KIND_LABELS['en']}
        event_keys = [r.entity_key for k in ('event', 'trip') for r in of[k]]
        cards = await event_lists.cards_of(session, project_id, event_keys) if event_keys else {}
        albums = await _album_shown(session, project_id, of['album'])
    memories = await _memory_shown(session, project_id, of['memory'])
    shown = {
        **{k: _Shown(c.title, c.photo_count, c.cover_url) for k, c in cards.items()},
        **albums,
        **memories,
    }
    labels = KIND_LABELS[language]
    return [
        CollectionHit(
            kind=r.kind,
            kind_label=labels[r.kind],
            collection_id=str(r.entity_id),
            title=shown[r.entity_key].title,
            snippet=(r.snippet or '').strip() or None,
            photo_count=shown[r.entity_key].photo_count,
            cover_url=shown[r.entity_key].cover_url,
        )
        for r in rows
        if r.entity_key in shown
    ]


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
    'class_ranked',
    'collections_found',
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
