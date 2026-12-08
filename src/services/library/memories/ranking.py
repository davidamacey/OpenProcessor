"""The ranking that learns from saved and dismissed memories: the fit, the weights in force, and the person's
switch.

After enough choices the job ``library_memory_ranking_fit`` fits the six weights of the memory score to them
with a regularised logistic regression on the terms the build stored (scikit-learn 1.9.1:
https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html, the scaler
https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html fitted on the
training part only, the check https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html,
which is undefined for one class, and why the split is by time and no held-out row reaches the scaler:
https://scikit-learn.org/stable/common_pitfalls.html). No optimiser is written here.

The fit is kept inside bounds around the weights of the profile (:func:`~src.domain.memory_ranking.bounded`),
checked on the newest choices it did not learn from, and offered only when that check shows a real gain. It is
stored as the config document ``memories_ranking``, which has no generic routes: the state changes only here.
It never turns itself on. It changes which memories are surfaced first, nothing else: the build and the daily
pick read their weights through :func:`effective_weights`, and nothing in this module reads or writes a rule or
a photo.
"""

from __future__ import annotations

import datetime as dt
import heapq
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.db.repos import config as config_repo, library_ranking_reads as reads
from src.db.session import async_session_factory, project_tx
from src.domain import memory_ranking as rules
from src.domain.memory_words import ranking_kind_sentence, ranking_reason, ranking_refusal
from src.domain.ranking_words import RANKING_STATE_LABELS
from src.schemas.curation.library_today import RankingPatch, RankingStatus
from src.schemas.curation.memories_profile import MemoriesProfileBody, ScoreWeights
from src.schemas.curation.memories_ranking import KindTally, MemoriesRankingBody
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import settings as library_settings
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

_LOG = logging.getLogger(__name__)
KIND: Final = 'memories_ranking'
DOCUMENT: Final = 'default'
JOB_KIND: Final = 'library_memory_ranking_fit'
SENTENCE_FROM: Final = 5
"""A kind gets a sentence ("You saved 12 of 14 trip memories") from this many decisions."""


@dataclass(frozen=True)
class Outcome:
    """What one fit found."""

    verdict: rules.Verdict
    n_train: int
    n_heldout: int
    auc_default: float | None
    auc_fitted: float | None
    fitted: dict[str, float] | None
    decisions: list[rules.Decision]


def _usable(row: reads.DecisionRow) -> rules.Decision | None:
    """The decision of a row, or ``None`` when its stored terms lack a fitted term (a memory the build wrote
    before the terms were complete)."""
    try:
        terms = {name: float(row.terms[name]) for name in rules.FITTED}
    except (KeyError, TypeError, ValueError):
        return None
    return rules.Decision(row.entity_key, row.kind, row.saved, terms, row.decided_at, row.claim_id)


MAX_WALK: Final = 4 * rules.MAX_DECISIONS
"""The most decided memories one fit reads: four times what it keeps. The walk is by size (the index of
``entity_state`` has no decision time), so it cannot stop at the newest 5,000; a library that decided more
than this fits on the first ``MAX_WALK`` in that order."""


async def _newest_decisions(session: AsyncSession, project: uuid.UUID) -> list[rules.Decision]:
    """The newest :data:`~src.domain.memory_ranking.MAX_DECISIONS` of the first :data:`MAX_WALK` decided
    memories, read in keyset pages."""
    kept: list[rules.Decision] = []
    after: tuple[int, int] | None = None
    walked = 0
    while True:
        page = await reads.decision_page(
            session, project, after=after, limit=min(reads.PAGE, MAX_WALK - walked)
        )
        walked += len(page)
        found = [d for r in page if (d := _usable(r)) is not None]
        kept = heapq.nlargest(
            rules.MAX_DECISIONS, [*kept, *found], key=lambda d: (d.decided_at, d.claim_id)
        )
        if len(page) < reads.PAGE or walked >= MAX_WALK:
            return kept
        after = (page[-1].member_count, page[-1].entity_key)


def _fit(
    train: list[rules.Decision], held: list[rules.Decision], defaults: dict[str, float]
) -> tuple[dict[str, float], float | None, float | None]:
    """The bounded fitted weights and the AUC of the fit and of the defaults on the held-out part (``None``
    when it holds one class)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    def matrix(rows: list[rules.Decision]) -> list[list[float]]:
        return [[d.terms[name] for name in rules.FITTED] for d in rows]

    scaler = StandardScaler().fit(matrix(train))
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=0)
    model.fit(scaler.transform(matrix(train)), [d.saved for d in train])
    coefficients = model.coef_[0] / scaler.scale_
    fitted = rules.bounded(dict(zip(rules.FITTED, map(float, coefficients), strict=True)), defaults)
    labels = [d.saved for d in held]
    if len(set(labels)) < 2:
        return fitted, None, None
    auc_default = roc_auc_score(labels, [rules.linear(d.terms, defaults) for d in held])
    auc_fitted = roc_auc_score(labels, [rules.linear(d.terms, fitted) for d in held])
    return fitted, float(auc_default), float(auc_fitted)


def evaluate(decisions: list[rules.Decision], defaults: dict[str, float]) -> Outcome:
    """Split the choices by time, fit on the oldest, check on the newest and say what it is worth. Nothing is
    fitted while the verdict is ``not_enough`` for want of choices."""
    train, held = rules.split_by_time(decisions)
    saved = sum(d.saved for d in train)
    dismissed = len(train) - saved
    counts = {
        'n': len(decisions),
        'n_heldout': len(held),
        'train_saved': saved,
        'train_dismissed': dismissed,
    }
    if len(decisions) < rules.MIN_DECISIONS or min(saved, dismissed) < rules.MIN_PER_CLASS:
        return Outcome('not_enough', len(train), len(held), None, None, None, decisions)
    fitted, auc_default, auc_fitted = _fit(train, held, defaults)
    outcome = rules.verdict(auc_default=auc_default, auc_learned=auc_fitted, **counts)
    return Outcome(outcome, len(train), len(held), auc_default, auc_fitted, fitted, decisions)


def _tally(decisions: list[rules.Decision]) -> dict[str, KindTally]:
    tally: dict[str, KindTally] = {}
    for d in decisions:
        kind = tally.setdefault(d.kind, KindTally())
        if d.saved:
            kind.saved += 1
        else:
            kind.dismissed += 1
    return tally


def stored_after(
    previous: MemoriesRankingBody, o: Outcome, defaults: dict[str, float], now: dt.datetime
) -> MemoriesRankingBody:
    """The document a fit stores: the verdict and numbers, both weight sets, the choices per kind, and the
    state :func:`~src.domain.memory_ranking.state_after_fit` gives."""
    n_saved = sum(d.saved for d in o.decisions)
    fitted = (
        None if o.fitted is None else {**o.fitted, 'recently_shown': defaults['recently_shown']}
    )
    return MemoriesRankingBody(
        state=rules.state_after_fit(previous.state, o.verdict),
        verdict=o.verdict,
        fitted_at=now.isoformat(),
        n_decisions=len(o.decisions),
        n_saved=n_saved,
        n_dismissed=len(o.decisions) - n_saved,
        n_train=o.n_train,
        n_heldout=o.n_heldout,
        auc_default=o.auc_default,
        auc_fitted=o.auc_fitted,
        default_weights=None if fitted is None else dict(defaults),
        fitted_weights=fitted,
        kinds=_tally(o.decisions),
    )


async def _profile(session: AsyncSession, project: uuid.UUID) -> MemoriesProfileBody:
    """The library's memories profile (``builder`` imports this module for :func:`effective_weights`, so it is
    imported here, when called)."""
    from src.services.library.memories import builder

    return await builder.load_profile(session, project)


async def _read(
    session: AsyncSession, project: uuid.UUID
) -> tuple[MemoriesRankingBody, int | None]:
    """The stored document and its revision; the default (off) body while there is none, or while the stored
    one no longer fits its model (fail closed: it is never trusted, and the next save repairs it)."""
    doc = await config_repo.get_config(session, project_id=project, kind=KIND, name=DOCUMENT)
    if doc is None:
        return MemoriesRankingBody(), None
    try:
        return MemoriesRankingBody.model_validate(doc.body), doc.revision
    except ValidationError:
        _LOG.warning('the stored %s no longer fits its model; the profile weights are used', KIND)
        return MemoriesRankingBody(), doc.revision


async def _save(
    session: AsyncSession, project: uuid.UUID, body: MemoriesRankingBody, revision: int | None
) -> None:
    await config_repo.save_config(
        session,
        project_id=project,
        kind=KIND,
        name=DOCUMENT,
        body=body.model_dump(mode='json'),
        expected_revision=revision,
        description='the learned ranking of memories',
        by='library_ranking',
    )


def _fitted_in_force(
    body: MemoriesRankingBody, defaults: dict[str, float]
) -> dict[str, float] | None:
    """The fitted weights that still apply to the profile's weights ``defaults``, or ``None`` for none.

    The person's edit wins: a weight the fit did not learn (``recently_shown``, the show-less penalty) is
    always the profile's, and a learned weight whose profile value changed since the fit (``body.default_weights``
    holds what it was fitted around) is the profile's new value, so a fit made before the edit never undoes
    it. The other learned weights stay until the next fit or a reset. The fit is not used at all when a
    learned weight lies outside the bounds around the weights it was fitted around."""
    fitted, made_for = body.fitted_weights, body.default_weights
    if body.state != 'on' or fitted is None or made_for is None:
        return None
    if not rules.within_bounds(fitted, made_for):
        return None
    return {
        name: fitted[name]
        for name in rules.FITTED
        if abs(defaults[name] - made_for[name]) <= rules.TOLERANCE
    }


async def effective_weights(
    session: AsyncSession, project: uuid.UUID, profile: MemoriesProfileBody
) -> ScoreWeights:
    """The weights the build and the daily pick use: the profile's, with the fitted weights over those of the
    learned terms the person has not edited since the fit, while the person has the ranking on and the fit lies
    within its bounds (see :func:`_fitted_in_force`). A stored document that does not load
    gives the profile's."""
    body, _revision = await _read(session, project)
    defaults = profile.weights.model_dump()
    fitted = _fitted_in_force(body, defaults)
    if fitted is None:
        return profile.weights
    return ScoreWeights(**{**defaults, **fitted})


async def run_fit(project: uuid.UUID) -> dict[str, Any]:
    """Fit the weights to the choices read now and store the result; the job's answer says what was found."""
    async with async_session_factory()() as session, project_tx(session, project):
        profile = await _profile(session, project)
        decisions = await _newest_decisions(session, project)
    defaults = profile.weights.model_dump()
    outcome = evaluate(decisions, defaults)
    async with async_session_factory()() as session, project_tx(session, project):
        await reads.lock_fit(session, project)
        previous, revision = await _read(session, project)
        stored = stored_after(previous, outcome, defaults, dt.datetime.now(dt.UTC))
        await _save(session, project, stored, revision)
    return {
        'verdict': outcome.verdict,
        'state': stored.state,
        'n_decisions': stored.n_decisions,
        'auc_default': stored.auc_default,
        'auc_fitted': stored.auc_fitted,
    }


async def run_fit_job(ctx: JobContext) -> dict[str, Any]:
    """``library_memory_ranking_fit``."""
    async with bound_job_project(ctx) as project:
        return await run_fit(project)


JOB_LABEL: Final = 'Learn what you like'


async def start(session: AsyncSession, project: uuid.UUID) -> str:
    """Queue a fit (``POST {L}/memories_ranking/fit``); the job id. A fit that is running is not started twice
    (the job's refusal ``job_busy`` stands)."""
    started = await start_job(session, JOB_KIND, project, params={}, requested_by='api')
    return str(started.job.id)


async def start_after_pick(session: AsyncSession, project: uuid.UUID, slug: str) -> bool:
    """Queue a fit when the decisions grew by ten since the last one, at most once a day; whether a job was
    queued (``False`` too while a fit runs); the day is the library's own, not the clock's UTC date."""
    today = await library_settings.local_today(session, project)
    async with project_tx(session, project):
        body, _revision = await _read(session, project)
        decided = await reads.count_decisions(session, project, rules.MAX_DECISIONS)
    if not rules.grown(decided, body.n_decisions):
        return False
    try:
        await start_job(
            session,
            JOB_KIND,
            project,
            params={},
            idempotency_key=f'{JOB_KIND}:{slug}:{today.isoformat()}',
        )
    except RequestRejectedError as exc:
        if isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy':
            return False
        raise
    return True


async def status(session: AsyncSession, project: uuid.UUID) -> RankingStatus:
    """``GET {L}/memories_ranking``: the state, the numbers, the weights in force and one sentence per kind with
    five decisions."""
    async with project_tx(session, project):
        profile = await _profile(session, project)
        body, _revision = await _read(session, project)
        language = (await library_settings.read_values(session, project)).language
        weights = await effective_weights(session, project, profile)
    sentences = [
        ranking_kind_sentence(language, kind, t.saved, t.saved + t.dismissed)
        for kind, t in sorted(body.kinds.items())
        if t.saved + t.dismissed >= SENTENCE_FROM
    ]
    return RankingStatus(
        state=body.state,
        state_label=RANKING_STATE_LABELS[body.state],
        reason=ranking_reason(language, body.state),
        n_decisions=body.n_decisions,
        n_saved=body.n_saved,
        n_dismissed=body.n_dismissed,
        fitted_at=body.fitted_at,
        auc_fitted=body.auc_fitted,
        auc_default=body.auc_default,
        weights=weights.model_dump(),
        default_weights=profile.weights.model_dump(),
        fitted_weights=body.fitted_weights,
        kind_sentences=sentences,
    )


def _next_state(
    body: MemoriesRankingBody, wanted: str, reset: bool, language: str
) -> MemoriesRankingBody:
    """The document after the person's switch.

    Raises:
        RequestRejectedError: 409 ``validation_failed`` for ``on`` without an offered fit, with the served
            sentence.
    """
    if reset:
        return MemoriesRankingBody(
            n_decisions=body.n_decisions,
            n_saved=body.n_saved,
            n_dismissed=body.n_dismissed,
            kinds=body.kinds,
        )
    if wanted == 'off':
        return body.model_copy(update={'state': 'off'}) if body.state in {'on', 'offered'} else body
    ready = body.state in {'on', 'offered'} or (
        body.state == 'off' and body.verdict == 'offered' and body.fitted_weights is not None
    )
    if not ready:
        raise rejection(409, 'validation_failed', ranking_refusal(language, body.state))
    return body.model_copy(update={'state': 'on'})


async def patch(session: AsyncSession, project: uuid.UUID, change: RankingPatch) -> RankingStatus:
    """``PATCH {L}/memories_ranking``: ``on`` only from an offered fit, ``off`` keeps the fit, ``reset`` is off
    and forgets the fit.

    Raises:
        RequestRejectedError: 409 ``validation_failed`` when ``on`` is asked and no fit is offered.
    """
    async with project_tx(session, project):
        await reads.lock_fit(session, project)
        body, revision = await _read(session, project)
        language = (await library_settings.read_values(session, project)).language
        changed = _next_state(body, change.state, change.reset, language)
        if changed != body:
            await _save(session, project, changed, revision)
    return await status(session, project)
