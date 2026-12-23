"""A memory made from a person's words ("the beach in summer"): the job ``library_memory_from_prompt``.

The words are turned into a vector with the text tower of the library's frame model, and the photos
nearest to it are found inside the eligibility of
:mod:`~src.services.library.memories.eligibility` (the one function; the rule is never written again
here), above the model's search floor. When the project has an active VLM endpoint the model is also
asked, with the words only and never a picture, for a filter rule (``library_rule/1``); a rule that
follows the served schema narrows the photos to those it keeps, ranked by the same vector. A rule that is
not one (the model answered nothing, or something that does not follow the schema), or one that keeps
too few photos, is dropped and the meaning of the words alone is used. The small title model is never
asked to write a rule. The photos are then chosen, chaptered and titled by the same code as every other
memory, and stored as a memory of kind ``prompt`` whose subject is the job, so a job that is started
again after it was killed finds its memory and makes no second one.
"""

from __future__ import annotations

import asyncio
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

from src.config.frame_engine import frame_engine_url
from src.core.logging import get_logger
from src.db.queries.library_filter import rule_fields
from src.db.repos import library_memory_views as views
from src.db.repos.analysers import memories_analyser
from src.db.session import async_session_factory, project_tx
from src.domain import memory_mood
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_rules import RuleError, validate_rule
from src.domain.memory_selection import select
from src.domain.memory_titles import load_templates
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import query, search, settings as library_settings
from src.services.library.memories import shots
from src.services.library.memories.builder import (
    GENERATOR_VERSION,
    chapter_titles,
    load_profile,
    title_facts,
)
from src.services.library.memories.candidates import Candidate
from src.services.library.memories.curate import curate
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.job import memories_enabled
from src.services.library.memories.labeler import active_labeler
from src.services.library.memories.store import MemoryPlan, write_memory
from src.services.library.memories.title_sources import title_of
from src.services.models import residency
from src.services.rejections import rejection


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Awaitable, Callable, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.model_pool import AsyncModelPool
    from src.db.repos.vector_search import Hit
    from src.domain.embedding_spaces import ResolvedSpace
    from src.domain.library_rules_schema import RuleFieldSpecRow
    from src.schemas.curation.library_create import MemoryFromPromptRequest
    from src.services.labeling.vlm_labeler import VlmLabeler
    from src.services.library.memories.eligibility import Eligibility
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

JOB_KIND: Final = 'library_memory_from_prompt'
JOB_LABEL: Final = 'Make a memory from your words'
LENGTHS: Final[Mapping[str, float]] = {'short': 0.5, 'standard': 1.0, 'long': 2.0}
"""The photos of a memory of each length, as a share of the profile's ``selection.photos``."""
MAX_PHOTOS: Final = 200
MIN_PHOTOS: Final = 6
"""Fewer distinct photos than this (look-alikes and bursts thinned) are not a memory: the job ends without one
and says so."""
SUBTITLE_CHARS: Final = 200
TITLE_CHARS: Final = 48
PAGE: Final = 100
RULE_FIELDS: Final = ('taken_at', 'year', 'favourite', 'class_name', 'keyword', 'text')
"""The rule fields a model is told about: the ones whose values it can know from the words alone (a date,
a year, an object name, a keyword, a text). A person, an album or a place is an id of this library."""
RULE_KIND: Final = 'smart_album'
"""A rule that holds no meaning search: its photos are a set, not a ranking."""
_VALUE_HINTS: Final[Mapping[str, str]] = {
    'date_range': 'value is two ISO dates [first, last]',
    'string_list': 'value is a list of strings',
    'bool': 'value is true or false',
    'number': 'value is a number',
    'text': 'value is a string',
}
_RULE_SYSTEM: Final = (
    'You turn a few words about photos into a filter. Reply with one JSON object {{"rule": R}}, where '
    'R is null when the words name nothing the fields below can test. R is {{"match": "all" or "any" or '
    '"none", "rules": [C, ...]}} and each C is a condition {{"field": ..., "op": ..., "value": ...}} or '
    'a nested {{"group": R}} (at most 3 levels). Use only these fields and operators, never another '
    'name, and never guess a value the words do not give. Today is {today}.\n{fields}'
)


class TextTowerError(RuntimeError):
    """The library's text model is not ready, so the words cannot be turned into a vector."""


@dataclass
class TextTower:
    """What the job needs to encode text: the model pool, the encoder over it and a thread to run it on."""

    pool: AsyncModelPool
    pe_encoder: Any
    executor: ThreadPoolExecutor

    async def aclose(self) -> None:
        await self.pool.close()
        self.executor.shutdown(wait=False)


async def open_text_tower() -> TextTower:
    """The text tower of this worker (the wrapper closes it when the job ends). Readiness is checked
    on the tower of the library's own frame space, the one :func:`make_memory` encodes with (a
    library that still needs the switch is read through its old encoder's tower);
    ``pe_encoder`` holds the PE tower either way.

    Raises:
        TextTowerError: the text model is turned off or not ready (the job fails with the sentence).
        EmbeddingSpaceError: the frame space needs a text model this API does not serve.
    """
    from src.clients.pe_encoder import PEEncoder
    from src.services.embedding_spaces.text_towers import text_tower_for
    from src.services.serving_router import open_routed_pool

    space = await search.frame_space()
    pool = await open_routed_pool(pool_size=1, max_concurrent=4)
    tower = TextTower(
        pool,
        PEEncoder(model_pool=pool, make_room=residency.make_room_sync(frame_engine_url())),
        ThreadPoolExecutor(max_workers=1, thread_name_prefix='prompt-text-'),
    )
    try:
        encoder = text_tower_for(space, tower.pe_encoder)
    except EmbeddingSpaceError:
        await tower.aclose()
        raise
    if encoder.text_model in await residency.turned_off():
        await tower.aclose()
        msg = f'the text model {encoder.text_model} is turned off: turn it on under Models'
        raise TextTowerError(msg)
    ready = await asyncio.get_running_loop().run_in_executor(
        tower.executor, encoder.ensure_text_ready
    )
    if not ready:
        await tower.aclose()
        msg = (
            f'the text model {encoder.text_model} is not ready: '
            'install it with ./openprocessor models install'
        )
        raise TextTowerError(msg)
    return tower


# --- the optional rule ----------------------------------------------------------------------


def _usable_fields() -> dict[str, RuleFieldSpecRow]:
    served = rule_fields()
    return {name: served[name] for name in RULE_FIELDS if name in served}


def _describe(row: RuleFieldSpecRow) -> str:
    hint = _VALUE_HINTS[row.value_kind]
    choices = f' (one of {", ".join(row.choices)})' if row.choices else ''
    return f'- {row.field} ({row.label}): operators {", ".join(row.operators)}; {hint}{choices}'


def rule_system(today: dt.date) -> str:
    """The system line that tells the model the grammar and the fields it may use."""
    fields = '\n'.join(_describe(row) for row in _usable_fields().values())
    return _RULE_SYSTEM.format(today=today.isoformat(), fields=fields)


def _checked(reply: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The rule of the model's reply when it follows ``library_rule/1`` and the usable fields, else ``None``."""
    rule = None if reply is None else reply.get('rule')
    if rule is None:
        return None
    try:
        validate_rule(rule, _usable_fields(), kind=RULE_KIND)
    except RuleError as exc:
        logger.info('prompt_memory_rule_refused', path=exc.path, error=exc.message)
        return None
    return dict(rule)


async def rule_from(labeler: VlmLabeler, prompt: str, today: dt.date) -> dict[str, Any] | None:
    """Ask the model, with the words only, for a rule; ``None`` when it gave none that follows the schema."""
    return _checked(await labeler.ask_json(rule_system(today), prompt))


async def ask_rule(prompt: str, today: dt.date) -> dict[str, Any] | None:
    """The rule the project's model writes for the words, or ``None``."""
    labeler = await active_labeler()
    return None if labeler is None else await rule_from(labeler, prompt, today)


# --- finding and choosing the photos ---------------------------------------------------------


async def _find(
    session: AsyncSession,
    project: uuid.UUID,
    space: ResolvedSpace,
    literal: str,
    e: Eligibility,
    rule: dict[str, Any] | None,
) -> tuple[list[Hit], bool]:
    """The photos nearest to the words that the library's views and the eligibility keep, best first, cut
    at the model's search floor, and whether ``rule`` was used. With a rule the photos are those it also
    keeps; a rule that keeps fewer than :data:`MIN_PHOTOS` is dropped for the words alone."""
    for attempt in [rule, None] if rule is not None else [None]:
        try:
            scope = await query.library_scope(
                session, project, rules=[] if attempt is None else [attempt]
            )
            built = query.build(
                scope, query.ListSpec(LibraryFilterSpec(), rule=attempt), prefix='prm'
            )
        except ValueError as exc:
            if attempt is None:
                raise
            logger.info('prompt_memory_rule_not_built', error=str(exc))
            continue
        kept = replace(built, where=(*built.where, *e.where), params={**built.params, **e.params})
        hits = await search.meaning_hits(session, project, space, literal, kept, None)
        if attempt is None or len(hits) >= MIN_PHOTOS:
            return hits, attempt is not None
    return [], False


async def _stored(
    session: AsyncSession, project: uuid.UUID, subject: str
) -> views.MemoryRow | None:
    after = None
    while True:
        page = await views.list_page(
            session,
            project,
            state=None,
            kind='prompt',
            stage='ready',
            after=after,
            limit=PAGE,
            excluded=(),  # the person's own memory, found by its subject: it is about no one
        )
        for row in page:
            if isinstance(row.reasons, dict) and row.reasons.get('subject') == subject:
                return row
        if len(page) < PAGE:
            return None
        after = (page[-1].period_start, page[-1].entity_key)


def _total(photos: int, length: str) -> int:
    return min(MAX_PHOTOS, max(3, round(photos * LENGTHS[length])))


def title_words(prompt: str) -> str:
    """The person's own words as a short title: the first words that fit, the first letter upper case."""
    text = ' '.join(prompt.split())
    if len(text) > TITLE_CHARS:
        cut = text[:TITLE_CHARS].rsplit(' ', 1)[0] or text[:TITLE_CHARS]
        text = cut.rstrip(' ,;:.') + '…'
    return text[:1].upper() + text[1:]


def _words(prompt: str) -> str:
    return prompt if len(prompt) <= SUBTITLE_CHARS else prompt[: SUBTITLE_CHARS - 1] + '…'


def _subtitle(prompt: str) -> str | None:
    """The person's words under the title, only when the title had to cut them (else it repeats them)."""
    return _words(prompt) if title_words(prompt).endswith('…') else None


def _made(row: views.MemoryRow, n_photos: int, *, used_rule: bool) -> dict[str, Any]:
    return {
        'created': 1,
        'memory_id': str(row.entity_id),
        'title': row.name,
        'photos': n_photos,
        'rule': used_rule,
    }


async def make_memory(
    project: uuid.UUID,
    *,
    subject: str,
    prompt: str,
    length: str,
    tower: TextTower,
    ask: Callable[[str, dt.date], Awaitable[dict[str, Any] | None]] = ask_rule,
    today: dt.date | None = None,
) -> dict[str, Any]:
    """Make the memory of ``prompt`` (once per ``subject``); the job's result."""
    if today is None:
        async with async_session_factory()() as session:
            today = await library_settings.local_today(session, project)
    space = await search.frame_space()
    vector = await search.encode_query_text(tower.pe_encoder, tower.executor, prompt, space)
    rule = await ask(prompt, today)
    async with async_session_factory()() as session:
        e = await eligibility(session, project)
    async with async_session_factory()() as session, project_tx(session, project):
        done = await _stored(session, project, subject)
        if done is not None:
            return _made(done, 0, used_rule=False) | {'resumed': True}
        profile = await load_profile(session, project)
        hits, used_rule = await _find(session, project, space, vector.literal, e, rule)
        pool = await shots.shots_of(session, project, [h.item_key for h in hits], e, profile)
        cut = curate(pool.shots, 1, profile, frame_space=pool.frame_space)
        if len(cut.moments) < MIN_PHOTOS:
            return {'created': 0, 'photos': len(cut.moments), 'skipped': 'too_few_photos'}
        n = profile.selection
        floor = profile.minimums.person_photos
        important = frozenset(
            k for k, p in pool.people.items() if p.name and p.photo_count >= floor
        )
        chosen = select(
            cut.moments,
            total=min(_total(n.photos, length), len(cut.moments)),
            diversity=n.diversity,
            max_chapters=n.max_chapters,
            important=important,
        )
        values = await library_settings.read_values(session, project)
        analyser_id = await memories_analyser(
            session, version=GENERATOR_VERSION, params=profile.model_dump(mode='json')
        )
    taken = [p.shot.taken for p in chosen.picks]
    first, last = min(taken).date(), max(taken).date()
    candidate = Candidate(
        'prompt',
        subject,
        first,
        last,
        len(pool.shots),
        {
            'month': first.month,
            'year': first.year,
            'days': (last - first).days + 1,
            'words': title_words(prompt),
        },
    )
    templates = load_templates(values.language)
    title, source = await title_of(
        candidate, title_facts(candidate, pool, chosen, None, templates, values.language)
    )
    cosines = {h.item_key: h.score for h in hits}
    plan = MemoryPlan(
        candidate=candidate,
        title=title,
        title_source=source,
        subtitle=_subtitle(prompt),
        mood=memory_mood.mood_of('prompt'),
        score=max(
            0.0,
            min(1.0, statistics.fmean(cosines.get(p.shot.photo_key, 0.0) for p in chosen.picks)),
        ),
        selection=chosen,
        chapter_titles=chapter_titles(chosen, title, templates),
        reasons=(
            ('Your words', _words(prompt)),
            (
                'Found by',
                'a rule and the meaning of your words'
                if used_rule
                else 'the meaning of your words',
            ),
        ),
    )
    await write_memory(project, plan, None, analyser_id, GENERATOR_VERSION)
    async with async_session_factory()() as session, project_tx(session, project):
        row = await _stored(session, project, subject)
    if row is None:
        msg = 'the memory made from the words was not found after it was written'
        raise RuntimeError(msg)
    return _made(row, len(chosen.picks), used_rule=used_rule)


# --- the route and the job --------------------------------------------------------------------


async def start(session: AsyncSession, project: uuid.UUID, body: MemoryFromPromptRequest) -> str:
    """Queue the job for ``body``; its id.

    Raises:
        RequestRejectedError: 409 ``memories_disabled`` while the library's memories are off, 422 for
            words that are only blanks.
    """
    if not await memories_enabled(session, project):
        raise rejection(
            409, 'memories_disabled', 'memories are switched off in the library settings'
        )
    prompt = ' '.join(body.prompt.split())
    if not prompt:
        raise rejection(422, 'validation_failed', 'give a few words to make a memory from')
    started = await start_job(
        session,
        JOB_KIND,
        project,
        params={'prompt': prompt, 'length': body.length},
        requested_by='api',
    )
    return str(started.job.id)


async def run_from_prompt_job(ctx: JobContext) -> dict[str, Any]:
    """``library_memory_from_prompt``: the memory of the words the job was started with."""
    prompt, length = str(ctx.params['prompt']), str(ctx.params['length'])
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session:
            if not await memories_enabled(session, project):
                return {'created': 0, 'skipped': 'memories_disabled'}
        tower: TextTower = await ctx.client('text_tower')
        return await make_memory(
            project, subject=f'prompt:{ctx.job_id}', prompt=prompt, length=length, tower=tower
        )
