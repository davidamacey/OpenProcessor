"""Building the memories of one kind: which candidates to make, which photos each holds, how it is titled.

A build slice is one memory kind (:data:`~src.services.library.memories.candidates.PRODUCERS`). It reads
the candidates under the eligibility rules as they stand now, rebuilds each suggested memory it stored
before (matched by its subject, so a person's edits stay folded over the new base and a killed run
resumes), only counts the new photos that could join a saved one (``n_new_photos``; the person's
"Refresh" rebuilds it), leaves a dismissed one alone, and makes the new ones: the periods newest first up
to the cap of suggested ones, every other candidate best first by its own facts, at most
:data:`MAX_NEW_PER_BUILD` a build. A candidate of a kind of
:data:`~src.domain.memory_catalogue.CATALOGUE_ORDER` whose photos a stored memory of an earlier kind already
holds is a twin: it is not made, and a stored suggested twin is not rebuilt (the clean-up takes it). A stored
memory whose rebuild is not written (a twin, too few distinct moments, no eligible photo) and that was made under
an older version of the rules (:data:`GENERATOR_VERSION`) is retired at once, with its reason, instead of keeping
the picks the old rules made; so is a suggested one of older rules whose subject no candidate carries any more
(:func:`_absent`), which nothing would rebuild. A trip
or an event whose stored memory carries a subject no candidate has any more (the events were cut anew) is
reconciled first (:mod:`~src.services.library.memories.supersede`): a new candidate takes the untouched memory
over, a duplicate is handed to the clean-up. Making is not offering: which memories are shown on a day is the daily
pick's. Each memory is read, planned and written on its own, so a run killed between two leaves only
whole memories.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import (
    library_memory_reads as reads,
    library_memory_views as views,
    library_memory_writes as writes,
    meaning_reads,
)
from src.db.repos.analysers import memories_analyser
from src.db.session import async_session_factory, project_tx
from src.domain import memory_mood, memory_scoring as scoring
from src.domain.graph_triggers import KNOWN_BASES
from src.domain.meaning_evidence import leader, supported
from src.domain.memory_catalogue import (
    DUPLICATE,
    NO_PHOTOS,
    NOT_MADE_ANY_MORE,
    RE_CUT_KINDS,
    SHARES_PHOTOS,
    TOO_FEW_MOMENTS,
    earlier_kinds,
    is_twin,
    rules_are_older,
    yields_to,
)
from src.domain.memory_selection import Selection, Shot, select
from src.domain.memory_stage import DRAFT, READY, stage_of
from src.domain.memory_titles import (
    GROUP_SHARE,
    MIN_YEARS,
    PERSON_SHARE,
    PLAIN,
    choose_variant,
    day_line,
    load_templates,
    plural,
    why_line,
    years_line,
)
from src.services.library import event_places, settings as library_settings
from src.services.library.meanings import document
from src.services.library.memories import about, clips, periods, shots, supersede
from src.services.library.memories.candidate_types import ENTITY_KINDS, MAX_POOL, RECURRING_KINDS
from src.services.library.memories.candidates import INPUTS_READABLE, BuildContext, Candidate
from src.services.library.memories.captions import chapter_captions, read_meanings
from src.services.library.memories.curate import curate
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.look import look_model
from src.services.library.memories.profile import load_profile
from src.services.library.memories.ranking import effective_weights
from src.services.library.memories.store import MemoryPlan, write_memory
from src.services.library.memories.title_sources import TitleFacts, title_of
from src.services.library.memories.titles import HOSTED, fact_sheet, scene_words_of


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.meaning_reads import PhotoMeaningRow
    from src.domain.photo_look import LookModel
    from src.schemas.curation.memories_profile import MemoriesProfileBody, ThemeEvidence
    from src.services.library.meanings.document import LoadedSet
    from src.services.library.memories.candidates import Producer
    from src.services.library.memories.eligibility import Eligibility

_LOG = logging.getLogger(__name__)
GENERATOR_VERSION = 'memories/9'
WRITTEN: Final = 'written'
EMPTY: Final = 'empty'
"""No eligible photo is left for the candidate."""
TWIN: Final = 'twin'
"""A stored memory of an earlier kind of the catalogue order already holds the candidate's photos."""
DULL: Final = 'dull'
"""Too few distinct moments (look-alikes and bursts thinned) to be a memory, or none that can be its cover."""
RETIRING: Final = {DULL: TOO_FEW_MOMENTS, TWIN: SHARES_PHOTOS, EMPTY: NO_PHOTOS}
"""Why a rebuild that is not written retires a memory made under older rules: a rebuild that is written re-picks
it, and one made under the current rules is kept as it is until the clean-up's own age rule."""
MAX_NEW_PER_BUILD = 1_000
"""The most new memories of one kind one build makes; a library with more makes the rest the next night."""
MEANING_KINDS = ('event_kind', 'theme')
YEARS_KINDS = ('person', 'group')
"""The kinds whose title may claim many years."""


@dataclass(frozen=True)
class KindResult:
    """What a slice did. ``bounded``: it stopped at :data:`MAX_NEW_PER_BUILD` new memories and left the
    rest for the next night."""

    kind: str
    candidates: int
    created: int
    rebuilt: int
    bounded: bool = False
    twins: int = 0
    """Candidates not made (or not rebuilt) tonight: a stored memory of an earlier kind of the catalogue order
    already holds their photos."""
    finished: bool = True
    """Every candidate of the slice was seen (no cancel): only then does the clean-up know tonight's."""
    present: frozenset[str] = frozenset()
    """The subjects of tonight's candidates, twins left out: the clean-up keeps their memories."""
    retired: Mapping[int, str] = field(default_factory=dict)
    """``entity key: reason`` of the stored memories the clean-up deletes whatever their age: the ones a candidate
    of tonight replaces (:mod:`~src.services.library.memories.supersede`) and the ones made under older rules
    that the rules in force no longer make (:data:`RETIRING`, and :func:`_absent` when no candidate has their
    subject)."""


def _weights(profile: MemoriesProfileBody) -> scoring.Weights:
    """The weights of ``profile``; the build and the pick hand it the profile whose weights are the ones in force
    (:func:`~src.services.library.memories.ranking.effective_weights`)."""
    w = profile.weights
    return scoring.Weights(
        w.size, w.people, w.novelty, w.occasion, w.quality, w.anniversary, w.recently_shown
    )


def _cheap_score(
    c: Candidate,
    profile: MemoriesProfileBody,
    history: writes.KindHistory,
    now: dt.datetime,
) -> float:
    """The score from the candidate's own facts alone (no pool read): the order new memories are made in."""
    return scoring.weighed(_terms(_scoring_facts(c, history, now), profile), _weights(profile))


def _terms(facts: scoring.Candidate, profile: MemoriesProfileBody) -> dict[str, float]:
    """The named terms of the score, with the profile's fade and anniversary years."""
    return scoring.terms_of(
        facts,
        shown_days=profile.surfacing.shown_days,
        anniversary_years=profile.lifecycle.anniversary_years,
    )


def _scoring_facts(
    c: Candidate,
    history: writes.KindHistory,
    now: dt.datetime,
    pool: shots.Pool | None = None,
) -> scoring.Candidate:
    people: list[scoring.Person] = []
    top: list[float] = []
    penalty = 0.0
    if pool is not None and pool.shots:
        people = [scoring.Person(p.photo_count, p.name is not None) for p in pool.people.values()]
        top = [s.quality * s.weight for s in pool.shots]
        penalty = sum(1 for s in pool.shots if s.weight < 1.0) / len(pool.shots)
    seen = None if history.last_seen is None else (now - history.last_seen).total_seconds() / 86400
    return scoring.Candidate(
        n_eligible=c.n_eligible,
        people=people,
        novelty=1.0 if c.away_from_home else 0.0,
        occasion=c.occasion,
        top_quality=top,
        years_ago=c.years_ago,
        days_since_seen=seen,
        n_dismissed_of_kind=history.n_dismissed,
        show_less_penalty=penalty,
    )


@dataclass(frozen=True)
class MeaningView:
    """What the meanings say about a candidate: the title row's key (``event_kind``), the moods of the
    meanings it matches with their scores, and the labels of its event-kind meanings (``event_words``)."""

    event_kind: str | None = None
    moods: tuple[tuple[float, memory_mood.Mood | None], ...] = ()
    event_words: tuple[str, ...] = ()


async def _meaning_view(
    session: AsyncSession,
    loaded: LoadedSet | None,
    c: Candidate,
    language: str,
    evidence: ThemeEvidence,
) -> MeaningView:
    """The event kind (the best ``event_kind`` meaning of an event or trip when ``evidence`` supports it: see
    :mod:`src.domain.meaning_evidence`), the moods of the meanings it matches and the labels of its
    event-kind meanings, the supported ones only. A theme memory is made from one meaning: its title
    row and mood are that meaning's own. The row's key is the meaning's ``title_family``, else its name."""
    if loaded is None or c.entity_key is None:
        return MeaningView()
    if c.kind == 'theme':
        theme = loaded.entry(str(c.facts.get('meaning', '')))
        if theme is None:
            return MeaningView()
        return MeaningView(theme.title_family or theme.name, ((1.0, theme.mood),))
    keys = [c.entity_key, *c.joined]
    found = await meaning_reads.meanings_of_events(session, keys)
    rows = sorted((r for k in keys for r in found.get(k, [])), key=lambda r: (-r.score, r.name))
    moods: list[tuple[float, memory_mood.Mood | None]] = []
    words: list[str] = []
    for row in supported([r for r in rows if r.meaning_kind in MEANING_KINDS], evidence):
        entry = loaded.entry(row.name)
        moods.append((row.score, None if entry is None else entry.mood))
        if row.meaning_kind == 'event_kind':
            words.append(document.label_of(entry, row.name, language))
    best = leader([r for r in rows if r.meaning_kind == 'event_kind'], evidence)
    event_kind = None
    if best is not None:
        entry = loaded.entry(best.name)
        event_kind = (entry.title_family if entry else None) or best.name
    return MeaningView(event_kind, tuple(moods), tuple(words))


def _graph_variant(c: Candidate, pool: shots.Pool, facts: dict[str, Any]) -> str | None:
    """The title variant an event's graph facts earn, with the facts it fills: "Together again" (with the names of the
    persons who are together again, when they are named), else "First time in" a place a photo or an estimate put
    the event at. Each claim stands on a fact; with none, ``None``. A meaning's own title row would hide the claim,
    so the caller drops the event kind for these variants."""
    if c.kind != 'event' or c.graph is None:
        return None
    if c.graph.reunion > 0:
        names = [
            str(pool.people[k].name)
            for k in c.graph.reunion_persons
            if k in pool.people and pool.people[k].name is not None
        ]
        if names:
            facts['people'] = names
        return 'reunion_people' if names else 'reunion'
    if c.graph.first_place > 0 and c.graph.first_name and c.graph.first_basis in KNOWN_BASES:
        facts['place'] = c.graph.first_name
        return 'first_place'
    return None


def _years_variant(variant: str, chosen: Selection, facts: dict[str, Any]) -> str:
    """The title variant of a person or group memory by the years its picks span: "year by year" and "over the
    years" are said only of picks from at least :data:`MIN_YEARS` distinct years; fewer name the year or the
    two years (``first_year`` and ``last_year``)."""
    years = sorted({p.shot.taken.year for p in chosen.picks})
    if len(years) >= MIN_YEARS:
        return variant
    facts['year'], facts['first_year'], facts['last_year'] = years[0], years[0], years[-1]
    if variant == PLAIN:
        return variant
    return 'year' if len(years) == 1 else 'span'


def title_facts(
    c: Candidate,
    pool: shots.Pool,
    chosen: Selection,
    event_kind: str | None,
    templates: Mapping[str, object],
    language: str,
) -> TitleFacts:
    shares = shots.named_shares(pool, {p.shot.photo_key for p in chosen.picks})
    facts = dict(c.facts)
    often = [name for name, share in shares.items() if share >= GROUP_SHARE]
    if c.kind == 'period':
        variant = str(c.facts['unit'])
    elif c.kind == 'person' and c.facts.get('person'):
        variant = 'person'
    elif c.kind == 'birthday' and c.facts.get('age') is not None:
        variant = 'age'
    elif c.kind == 'last_seen':
        variant = 'person'
    elif c.kind == 'group':
        often = shots.member_names(pool, c.members, {p.shot.photo_key for p in chosen.picks})
        variant = 'group' if often else PLAIN
    else:
        variant = choose_variant(shares, str(c.facts['place']) if c.facts.get('place') else None)
        if c.kind == 'rediscover' and variant == PLAIN and 'last_year' in c.facts:
            variant = 'year'
    if often:
        facts['people'] = often
    top = [name for name, share in shares.items() if share >= PERSON_SHARE]
    if top and 'person' not in facts:
        facts['person'] = top[0]
    if c.kind in YEARS_KINDS:
        variant = _years_variant(variant, chosen, facts)
    graph_variant = _graph_variant(c, pool, facts)
    if graph_variant is not None:
        variant, event_kind = graph_variant, None
    return TitleFacts(facts, variant, event_kind, templates, language)


def chapter_titles(chosen: Selection, title: str, templates: Mapping[str, Any]) -> tuple[str, ...]:
    first: dict[int, dt.datetime] = {}
    for pick in chosen.picks:
        first.setdefault(pick.chapter, pick.shot.taken)
    if len(first) <= 1:
        return tuple(title for _ in first)
    months = templates['months']
    names = [f'{months[t.month - 1]} {t.year}' for t in first.values()]
    return tuple(
        day_line(t.date(), templates) if names.count(n) > 1 else n
        for t, n in zip(first.values(), names, strict=True)
    )


async def pool_keys_of(
    session: AsyncSession,
    project: uuid.UUID,
    c: Candidate,
    e: Eligibility,
    existing_key: int | None,
) -> list[int]:
    """A candidate's pool. A key-set candidate (the rediscovered photos) also keeps the eligible photos its
    stored memory already holds: showing them marks them seen, so the next night's unseen set no longer lists
    them, and the memory would change under the person within its week."""
    if not c.photo_keys:
        return await shots.pool_keys(session, project, c, e)
    keys = set(c.photo_keys)
    if existing_key is not None:
        held = await reads.eligible_members(
            session, project, [existing_key], e.where, e.params, MAX_POOL
        )
        keys.update(photo for _entity, photo in held)
    return sorted(keys)


async def _pool(
    session: AsyncSession,
    project: uuid.UUID,
    c: Candidate,
    e: Eligibility,
    profile: MemoriesProfileBody,
    existing: writes.StoredMemory | None,
    look: LookModel | None,
) -> tuple[shots.Pool, Mapping[int, clips.ClipSpan]]:
    """The candidate's shots and the span each of its videos plays: a video with no span (no trim and no
    highlight chosen) is no clip, so it is left out of the pool rather than shown as a poster still."""
    keys = await pool_keys_of(
        session, project, c, e, None if existing is None else existing.entity_key
    )
    if existing is not None and keys:
        gone = await shots.removed_by_person(session, existing.entity_key, keys)
        keys = [k for k in keys if k not in gone]
    videos, spans = await clips.video_spans(session, project, keys)
    keys = [k for k in keys if k not in videos or k in spans]
    return await shots.shots_of(session, project, keys, e, profile, look), spans


async def _hosted_title(
    session: AsyncSession, project: uuid.UUID, existing: writes.StoredMemory | None
) -> str | None:
    """The base title a hosted model gave the stored memory, ``None`` when it has none."""
    if existing is None:
        return None
    # the first of the machine titles after the key before it is this memory's own, when it has one
    found = await writes.machine_titles(session, project, existing.entity_key - 1, 1)
    return next(
        (m.title for m in found if m.entity_key == existing.entity_key and m.title_source == 'vlm'),
        None,
    )


@dataclass(frozen=True)
class Draft:
    """A memory read and chosen, before it is titled: everything that needed a database session."""

    candidate: Candidate
    chosen: Selection
    facts: TitleFacts
    view: MeaningView
    score: float
    meanings: Mapping[int, Sequence[PhotoMeaningRow]]
    terms: Mapping[str, float]
    """The terms of ``score`` (``memory_details.score_terms``)."""
    about: tuple[about.Subject, ...] = ()
    """What the memory is about (its ``about`` relations)."""


async def _plan(
    session: AsyncSession,
    ctx: BuildContext,
    c: Candidate,
    existing: writes.StoredMemory | None,
    *,
    history: writes.KindHistory,
    loaded: LoadedSet | None,
    templates: Mapping[str, object],
    language: str,
    vlm_titles: str,
    now: dt.datetime,
    earlier: Sequence[writes.EarlierSet] = (),
) -> Draft | str:
    """Read the memory of a candidate and choose its photos (the session is inside ``project_tx``);
    :data:`EMPTY` when no eligible photo is left for it, :data:`TWIN` when one of ``earlier`` (the stored
    memories of the earlier kinds) already holds its photos, :data:`DULL` when it has too few distinct
    moments. :func:`finish` titles it with no session open."""
    profile = ctx.profile
    pool, spans = await _pool(session, ctx.project, c, ctx.eligibility, profile, existing, ctx.look)
    if not pool.shots:
        return EMPTY
    if _twin(c, pool, earlier, profile.surfacing.max_overlap):
        return TWIN
    floor = profile.minimums.person_photos
    important = frozenset(k for k, p in pool.people.items() if p.name and p.photo_count >= floor)
    n = profile.selection
    featured = await shots.featured_photos(session, ctx.project, c, ctx.eligibility)
    held = await writes.held_by_photos(session, ctx.project, [s.photo_key for s in pool.shots])
    mine = None if existing is None else existing.entity_key
    held = [h for h in held if h.entity_key != mine]
    yielded = {h.photo_key for h in held if h.kind in yields_to(c.kind)}
    cut = curate(
        [s for s in pool.shots if s.photo_key not in yielded and _in_trip(c, s)],
        int(c.facts.get('days', 1)),
        profile,
        featured,
        frame_space=pool.frame_space,
        routine=_routine(c),
    )
    if cut.unembedded:
        _LOG.warning(
            'memories %s %s: %d photos have no frame vector; only the clock judges them',
            c.kind,
            c.subject,
            cut.unembedded,
        )
    if cut.dull:
        return DULL
    chosen = clips.limit_clips(
        select(
            cut.moments,
            total=cut.total,
            diversity=n.diversity,
            max_chapters=n.max_chapters,
            important=important,
            avoid_covers=frozenset(h.photo_key for h in held if h.cover),
        ),
        spans,
    )
    c = _spanning_picks(c, chosen)
    view = await _meaning_view(session, loaded, c, language, profile.theme_evidence)
    meanings = await read_meanings(session, ctx.project, chosen, loaded)
    facts = title_facts(c, pool, chosen, view.event_kind, templates, language)
    if vlm_titles == HOSTED:
        kept = await _hosted_title(session, ctx.project, existing)
        facts = replace(facts, vlm_titles=vlm_titles, kept=kept)
        if loaded is not None:
            sheet = fact_sheet(
                c,
                n_people=len({k for p in chosen.picks for k in p.shot.people}),
                event_words=view.event_words,
                scene_words=scene_words_of(meanings, _labels(loaded, meanings, language)),
            )
            facts = replace(facts, sheet=sheet)
    terms = _terms(_scoring_facts(c, history, now, pool), profile)
    subjects = await about.subjects_of(session, ctx.project, c, pool)
    return Draft(
        c, chosen, facts, view, scoring.weighed(terms, _weights(profile)), meanings, terms, subjects
    )


def _spanning_picks(c: Candidate, chosen: Selection) -> Candidate:
    """The candidate of a person's memory is made on the build day (it is about all the years of the person); the
    memory's period is the days its picks span. Every other kind's period is a fact of its candidate."""
    if c.kind != 'person' or not chosen.picks:
        return c
    days = [p.shot.taken.date() for p in chosen.picks]
    return replace(c, period_start=min(days), period_end=max(days))


def _routine(c: Candidate) -> bool:
    """An event of one day that nothing but its many photos makes stand out: not away from home and with no
    first visit, reunion, group or occasion behind it."""
    return c.kind == 'event' and not c.away_from_home and (c.graph is None or not c.graph.terms())


def _in_trip(c: Candidate, s: Shot) -> bool:
    """Whether a photo belongs to the memory's days away from home (every photo for a candidate that is not a
    trip): a trip holds no photo of a day at home."""
    return c.away_days is None or s.taken.date() in c.away_days


def _twin(
    c: Candidate, pool: shots.Pool, earlier: Sequence[writes.EarlierSet], max_overlap: float
) -> bool:
    """Whether a stored memory of an earlier kind whose period overlaps the candidate's holds more than
    ``max_overlap`` of its photos (of the smaller set)."""
    touching = [
        e.photos
        for e in earlier
        if e.period_start <= c.period_end and e.period_end >= c.period_start
    ]
    return bool(touching) and is_twin(
        frozenset(s.photo_key for s in pool.shots), touching, max_overlap
    )


def _labels(
    loaded: LoadedSet, meanings: Mapping[int, Sequence[PhotoMeaningRow]], language: str
) -> dict[str, str]:
    names = {row.name for rows in meanings.values() for row in rows}
    return {n: document.label_of(loaded.entry(n), n, language) for n in names}


def _subtitle(c: Candidate, days: int, templates: Mapping[str, object]) -> str | None:
    """How long an event or trip lasted, or which years an on-this-day memory's or a tradition's photos are from."""
    if c.kind in RECURRING_KINDS:
        return years_line(c.facts['years'], templates)
    return plural(days, 'day', templates) if c.kind in ENTITY_KINDS and days > 1 else None


def made_reasons(c: Candidate, templates: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    """Why a memory was made, as sentences. The photo count is not here: the answer states the one count
    of the photos the memory holds now, so a second, build-time count cannot disagree with it."""
    return (('Why', why_line(c.kind, templates)),)


async def finish(
    d: Draft, *, loaded: LoadedSet | None, templates: Mapping[str, object], language: str
) -> MemoryPlan:
    """The plan of a drafted memory: its title from the first source that answers (a hosted model may be
    asked, so no database session is open here), the chapters, their captions and the mood."""
    c = d.candidate
    title, source = await title_of(c, d.facts)
    days = int(c.facts.get('days', 1))
    chapters = chapter_titles(d.chosen, title, templates)
    return MemoryPlan(
        candidate=c,
        title=title,
        title_source=source,
        subtitle=_subtitle(c, days, templates),
        mood=memory_mood.mood_of(
            c.kind,
            meaning_moods=d.view.moods,
            holiday=str(c.facts.get('holiday') or '') or None,
        ),
        score=d.score,
        score_terms=d.terms,
        selection=d.chosen,
        chapter_titles=chapters,
        chapter_captions=chapter_captions(
            d.meanings,
            d.chosen,
            chapters,
            title,
            loaded=loaded,
            templates=templates,
            language=language,
        ),
        reasons=made_reasons(c, templates),
        about=d.about,
        reason_terms={} if c.graph is None else c.graph.terms(),
        new_hosted_title=source == 'vlm' and d.facts.kept is None,
    )


async def _stored(
    session: AsyncSession, project: uuid.UUID, kind: str
) -> dict[str, writes.StoredMemory]:
    found: dict[str, writes.StoredMemory] = {}
    after = None
    while True:
        page = await writes.stored_page(session, project, kind, after, 500)
        found.update({s.subject: s for s in page if s.subject is not None})
        if len(page) < 500:
            return found
        after = (page[-1].period_start, page[-1].entity_key)


def _periods_to_make(
    fresh: Sequence[Candidate], stored: Mapping[str, writes.StoredMemory], cap: int
) -> list[Candidate]:
    found = [
        periods.Period(str(c.facts['unit']), c.period_start, c.period_end, c.n_eligible)
        for c in fresh
    ]
    waiting = sum(1 for s in stored.values() if s.state == 'suggested')
    taken = {(s.period_start, s.period_end) for s in stored.values()}
    chosen = periods.to_offer(found, taken, max_suggested=cap, n_suggested=waiting)
    wanted = {(p.start, p.end) for p in chosen}
    return [c for c in fresh if (c.period_start, c.period_end) in wanted]


@dataclass(frozen=True)
class _Targets:
    ctx: BuildContext
    history: writes.KindHistory
    templates: Mapping[str, object]
    language: str
    vlm_titles: str
    analyser_id: int
    stored: Mapping[str, writes.StoredMemory]
    todo: Sequence[Candidate]
    counting: Sequence[Candidate]
    n_candidates: int
    quiet_days: int
    earlier: Sequence[writes.EarlierSet] = ()
    """The stored, not dismissed memories of the kinds that win over this slice's twins."""
    subjects: frozenset[str] = frozenset()
    """The subjects of every candidate the producer answered."""
    superseded: frozenset[int] = frozenset()
    """The stored memories a new candidate replaces, for the clean-up."""


def _split(
    candidates: Sequence[Candidate], stored: Mapping[str, writes.StoredMemory]
) -> tuple[list[Candidate], list[Candidate], list[Candidate]]:
    """``(rebuild, counting, fresh)``: a suggested memory is rebuilt every night, a saved one is only
    counted (the person owns it; a refresh rebuilds it), a dismissed one is left out altogether, and a
    candidate with no stored memory is new."""
    rebuild: list[Candidate] = []
    counting: list[Candidate] = []
    fresh: list[Candidate] = []
    for c in candidates:
        known = stored.get(c.subject)
        if known is None:
            fresh.append(c)
        elif known.state == 'suggested':
            rebuild.append(c)
        elif known.state == 'saved':
            counting.append(c)
    return rebuild, counting, fresh


async def _context(
    session: AsyncSession,
    project: uuid.UUID,
    now: dt.datetime,
    e: Eligibility,
    look: LookModel | None = None,
) -> tuple[BuildContext, library_settings.LibraryValues]:
    """The build context (profile, the library's day, eligibility ``e``) and the library's settings; the
    session is inside ``project_tx``."""
    stored = await load_profile(session, project)
    profile = stored.model_copy(
        update={'weights': await effective_weights(session, project, stored)}
    )
    values = await library_settings.read_values(session, project)
    names = await event_places.names_now(session, project)
    ctx = BuildContext(project, profile, library_settings.day_of(values, now), e, look, names)
    return ctx, values


def _new_candidates(
    ctx: BuildContext,
    kind: str,
    fresh: Sequence[Candidate],
    stored: Mapping[str, writes.StoredMemory],
    *,
    history: writes.KindHistory,
    now: dt.datetime,
) -> list[Candidate]:
    """The candidates with no stored memory that this build makes: the periods the cap allows, and every
    other fresh candidate, best first by the candidate's own facts (the build stops after
    :data:`MAX_NEW_PER_BUILD` of them and makes the rest the next night)."""
    profile = ctx.profile
    if kind == 'period':
        return _periods_to_make(fresh, stored, profile.period_max_suggested)
    return sorted(fresh, key=lambda c: (-_cheap_score(c, profile, history, now), c.subject))


async def _targets(
    project: uuid.UUID,
    kind: str,
    producer: Producer,
    now: dt.datetime,
    *,
    only: str | None = None,
    look: LookModel | None = None,
) -> _Targets:
    """Read what a slice needs and decide which candidates it makes: each suggested stored one (a rebuild),
    the saved ones it counts, and every new one, best first; for a kind of the catalogue order also the
    stored memories of the earlier kinds a twin is tested against (read once, bounded by the candidates'
    periods); for a trip or an event also the reconcile of the stored memories whose subject is gone. With ``only`` (a refresh) the one stored memory of that subject, whatever its state, and
    nothing else."""
    async with async_session_factory()() as session:
        e = await eligibility(session, project)
    async with async_session_factory()() as session, project_tx(session, project):
        ctx, values = await _context(session, project, now, e, look)
        profile = ctx.profile
        analyser_id = await memories_analyser(
            session, version=GENERATOR_VERSION, params=profile.model_dump(mode='json')
        )
        candidates = await producer(session, ctx)
        read = await _stored(session, project, kind)
        history = await writes.kind_history(session, project, kind)
        earlier: list[writes.EarlierSet] = []
        reconciled = supersede.Reconciled(read, ())
        if only is None and kind in RE_CUT_KINDS:
            reconciled = await supersede.reconcile(session, ctx, kind, candidates, read)
        stored = reconciled.stored
        if only is not None:
            rebuild = [c for c in candidates if c.subject == only and c.subject in stored]
            counting: list[Candidate] = []
            new: list[Candidate] = []
        else:
            rebuild, counting, fresh = _split(candidates, stored)
            new = _new_candidates(ctx, kind, fresh, stored, history=history, now=now)
            made = [*rebuild, *new]
            if made and earlier_kinds(kind):
                earlier = await writes.earlier_sets(
                    session,
                    project,
                    earlier_kinds(kind),
                    min(c.period_start for c in made),
                    max(c.period_end for c in made),
                )
            earlier.extend(reconciled.kept)
        return _Targets(
            ctx,
            history,
            load_templates(values.language),
            values.language,
            values.vlm_titles,
            analyser_id,
            stored,
            [*rebuild, *new],
            counting,
            len(candidates),
            profile.lifecycle.quiet_days,
            earlier,
            frozenset(c.subject for c in candidates),
            reconciled.superseded,
        )


def _lifecycle(
    plan: MemoryPlan,
    existing: writes.StoredMemory | None,
    *,
    today: dt.date,
    quiet_days: int,
    now: dt.datetime,
) -> MemoryPlan:
    """The plan with its stage and times: a memory stored as ready (or with ``ready_at``) stays ready for
    good, ``ready_at`` is set the first time the memory is ready, and ``built_at`` is this write."""
    c = plan.candidate
    kept = None
    if existing is not None:
        kept = existing.ready_at or (now if existing.stage == READY else None)
    stage = stage_of(c.kind, c.period_end, today, quiet_days, kept)
    ready_at = kept if kept is not None else (now if stage == READY else None)
    return replace(plan, stage=stage, ready_at=ready_at, built_at=now)


async def _write_one(
    project: uuid.UUID,
    t: _Targets,
    c: Candidate,
    existing: writes.StoredMemory | None,
    *,
    loaded: LoadedSet | None,
    now: dt.datetime,
) -> str:
    """Plan, finish and write the memory of one candidate (new, or the rebuild of ``existing``):
    :data:`WRITTEN`, or why not (:data:`EMPTY`, :data:`TWIN`; a twin is neither made nor rebuilt, and a
    stored suggested twin is left to the clean-up)."""
    async with async_session_factory()() as session, project_tx(session, project):
        draft = await _plan(
            session,
            t.ctx,
            c,
            existing,
            history=t.history,
            loaded=loaded,
            templates=t.templates,
            language=t.language,
            vlm_titles=t.vlm_titles,
            now=now,
            earlier=t.earlier,
        )
    if isinstance(draft, str):
        return draft
    plan = await finish(draft, loaded=loaded, templates=t.templates, language=t.language)
    plan = _lifecycle(plan, existing, today=t.ctx.today, quiet_days=t.quiet_days, now=now)
    await write_memory(
        project,
        plan,
        None if existing is None else existing.entity_key,
        t.analyser_id,
        GENERATOR_VERSION,
    )
    return WRITTEN


async def _count_new(
    project: uuid.UUID,
    t: _Targets,
    c: Candidate,
    existing: writes.StoredMemory,
    *,
    now: dt.datetime,
) -> None:
    """The nightly build's only write of a saved memory: how many eligible photos of its pool, not members
    and not taken out by the person, arrived after it was built (``n_new_photos``). A saved draft whose
    quiet days have passed becomes ready (the stage is not the person's content)."""
    async with async_session_factory()() as session, project_tx(session, project):
        found = 0
        if existing.built_at is not None:
            keys = await pool_keys_of(session, project, c, t.ctx.eligibility, existing.entity_key)
            gone = (
                await shots.removed_by_person(session, existing.entity_key, keys) if keys else set()
            )
            inside = await views.members_among(session, existing.entity_key, keys)
            waiting = [k for k in keys if k not in gone and k not in inside]
            found = len(await reads.arrived_after(session, project, waiting, existing.built_at))
        await writes.set_new_photo_count(session, project, existing.entity_key, found)
        if (
            existing.stage == DRAFT
            and stage_of(c.kind, c.period_end, t.ctx.today, t.quiet_days, existing.ready_at)
            == READY
        ):
            await writes.mark_ready(session, project, existing.entity_key, now)


def _absent(t: _Targets) -> list[int]:
    """The stored suggested memories made under older rules whose subject no candidate of tonight carries: the
    rules in force do not make them, and nothing rebuilds them, so without this they would keep the old rules'
    picks until the clean-up's age rule. A memory made under the current rules waits for that rule (a candidate
    that drops out for a night comes back the next with the same picks); one a person touched is kept by the
    clean-up's own test."""
    return [
        s.entity_key
        for s in t.stored.values()
        if s.subject not in t.subjects
        and s.state == 'suggested'
        and rules_are_older(s.generator_version, GENERATOR_VERSION)
    ]


async def build_kind(
    project: uuid.UUID,
    kind: str,
    producer: Producer,
    *,
    loaded: LoadedSet | None,
    now: dt.datetime,
    cancelled: Callable[[], bool],
    look: LookModel | None = None,
) -> KindResult:
    """Build the memories of one kind: rebuild the stored ones, then make the new ones best first, at most
    :data:`MAX_NEW_PER_BUILD` of them. A kind whose inputs cannot be read now (:data:`INPUTS_READABLE`) is
    not built and not ``finished``: the clean-up must not take its memories for absent candidates."""
    readable = INPUTS_READABLE.get(kind)
    if readable is not None and not await readable():
        _LOG.warning('memories %s: its inputs cannot be read now; not built, not cleaned', kind)
        return KindResult(kind, 0, 0, 0, finished=False)
    t = await _targets(project, kind, producer, now, look=look)
    created = rebuilt = 0
    twins: set[str] = set()
    dull: set[str] = set()
    retired = dict.fromkeys(t.superseded, DUPLICATE)
    bounded = False
    finished = True
    for c in t.todo:
        if cancelled():
            finished = False
            break
        existing = t.stored.get(c.subject)
        if existing is None and created >= MAX_NEW_PER_BUILD:
            bounded = True  # the new ones come last in ``todo``
            break
        outcome = await _write_one(project, t, c, existing, loaded=loaded, now=now)
        if outcome == TWIN:
            twins.add(c.subject)
        elif outcome == DULL:
            dull.add(c.subject)
        if outcome != WRITTEN:
            if (
                existing is not None
                and outcome in RETIRING
                and rules_are_older(existing.generator_version, GENERATOR_VERSION)
            ):
                retired[existing.entity_key] = RETIRING[outcome]
            continue
        if existing is None:
            created += 1
        else:
            rebuilt += 1
    for c in t.counting:
        if cancelled():
            finished = False
            break
        await _count_new(project, t, c, t.stored[c.subject], now=now)
    if finished:
        for key in _absent(t):
            retired.setdefault(key, NOT_MADE_ANY_MORE)
    _LOG.info(
        'memories %s: %d candidates, %d new%s, %d rebuilt, %d twins, %d dull, %d saved counted',
        kind,
        t.n_candidates,
        created,
        ' (the bound: the rest next night)' if bounded else '',
        rebuilt,
        len(twins),
        len(dull),
        len(t.counting),
    )
    return KindResult(
        kind,
        t.n_candidates,
        created,
        rebuilt,
        bounded,
        len(twins),
        finished,
        frozenset(t.subjects - twins - dull),
        retired,
    )


async def refresh_one(
    project: uuid.UUID,
    kind: str,
    producer: Producer,
    subject: str,
    *,
    loaded: LoadedSet | None,
    now: dt.datetime,
) -> bool:
    """The person's "Refresh": run the same plan, finish and write as the build for the one stored memory of
    ``subject`` (any state), so its title, note, removed and added photos and state are kept as every rebuild
    keeps them and ``n_new_photos`` returns to 0. ``False`` when its candidate does not exist any more or no
    eligible photo is left for it."""
    t = await _targets(project, kind, producer, now, only=subject, look=await look_model())
    for c in t.todo:
        outcome = await _write_one(project, t, c, t.stored[c.subject], loaded=loaded, now=now)
        return outcome == WRITTEN
    return False


async def has_candidate(
    project: uuid.UUID, producer: Producer, subject: str, now: dt.datetime
) -> bool:
    """Whether the candidate of ``subject`` exists as the library stands now (a read: nothing is stored)."""
    async with async_session_factory()() as session:
        e = await eligibility(session, project)
    async with async_session_factory()() as session, project_tx(session, project):
        ctx, _values = await _context(session, project, now, e)
        return any(c.subject == subject for c in await producer(session, ctx))
