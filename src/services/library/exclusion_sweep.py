"""The recall of a person rule: the sweep that finds the excluded person's small, turned-away and
uncertain faces, and the same test for a new face as it is stored.

A sweep (job ``library_exclusion_sweep``, one active per rule) takes the person's own faces as seeds
(all of them up to :data:`SEED_LIMIT`, else the prototypes and the best detected), asks the face space
for the :data:`NEIGHBOURS_PER_SEED` nearest faces of each (:func:`search_space`, a face space ranks
faces; faces the person rule already covers are filtered out), scores every face reached by its cosine to
the centroid of the person's seed faces (:mod:`src.domain.exclusion_person_score`; the seeds decide which
faces are reached, the centroid decides how near they are) and writes ``exclusion_candidates`` rows:
evidence ``face`` at ``t_exclude`` or above for a face that passes the quality gate and at ``t_strict`` or
above for one that does not, ``context`` in the band below when the person has a photo within ten minutes. A face rejected for the person is never
written. A repeat writes nothing: the upsert changes a row only when its score changed. Each run writes
one ``exclusion_audit`` row, counts only; a run that cannot start (a face model with no fitted
thresholds, no face space) writes a ``failed`` row and fails the job with a code that names it.

The fitted numbers are per face model (:mod:`src.domain.exclusion_thresholds`). While the library setting
``body_link`` is on, a finished sweep ends with the body link (:mod:`.exclusion_body_link`).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from src.db.queries.item_filter import FilterSql
from src.db.repos import exclusion_review as review, exclusion_sweep as sweep_repo
from src.db.repos.person_faces import FaceRow, faces_by_key
from src.db.repos.vectors import vector_literal
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.domain.exclusion_person_score import person_centre, scores_at_or_above
from src.domain.exclusion_thresholds import (
    CONTEXT_WINDOW_S,
    NEIGHBOURS_PER_SEED,
    SEED_LIMIT,
    NoThresholdsError,
    Thresholds,
    audit_numbers,
    candidate_rows,
    choose_seeds,
    evidence_for,
    thresholds_for,
)
from src.domain.fold_face import chain_end
from src.domain.job_failure import JobFailedError
from src.domain.person_identity import passes_gate
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.config_common import JobRefWire
from src.services.embedding_spaces.resolve import embedding_space
from src.services.face_identity.grouping import face_vectors, read_decisions, refusals
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import exclusion_body_link as body_link, exclusions
from src.services.library.exclusion_identity import identity_note
from src.services.rejections import rejection
from src.services.vector_index.search import search_space


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_curate import ExclusionCreated, ExclusionRuleCreate
    from src.services.face_identity.grouping import Decisions
    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_exclusion_sweep'
JOB_LABEL: Final = 'Search again for an excluded person'
SEARCH_BATCH: Final = 25
"""Seeds searched per transaction."""
WRITE_BATCH: Final = 1_000
"""Faces checked and written per transaction."""
_NOT_THE_PERSON: Final = (
    'NOT COALESCE(s.person_entity_key = :xs_person AND s.person_state IN '
    "('assigned', 'confirmed', 'suggested'), false)"
)
"""A face the person rule does not cover yet: not one of the person's own, nor one in its question band."""


@dataclass(frozen=True)
class _Target:
    rule_key: int
    person_key: int
    face_model: str
    thresholds: Thresholds
    decisions: Decisions


def _chunks[T](items: Sequence[T], size: int) -> list[Sequence[T]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


async def start_sweep(session: AsyncSession, project: uuid.UUID, rule_id: str) -> JobRefWire:
    """Queue the sweep of one person rule, as a person asked for it (``POST .../sweep``).

    Raises:
        RequestRejectedError: 404 for an unknown rule, 422 for a rule that is not a person rule, 409
            ``job_busy`` while a sweep of the rule runs."""
    wanted = parse_dashed(rule_id)
    if wanted is None:
        raise rejection(404, 'not_found', f'no exclusion rule {rule_id} in this library')
    async with project_tx(session, project):
        found = await review.rule_ref(session, project, wanted)
    if found is None:
        raise rejection(404, 'not_found', f'no exclusion rule {rule_id} in this library')
    if found.subject_kind != 'person':
        raise rejection(422, 'validation_failed', 'only a rule that names a person is swept')
    job = await start_job(
        session, JOB_KIND, project, params={'rule_id': str(wanted)}, requested_by='api'
    )
    return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(job.job.id), label=JOB_LABEL)


async def create_rule(
    session: AsyncSession, project: uuid.UUID, request: ExclusionRuleCreate
) -> ExclusionCreated:
    """``POST {L}/exclusions``: the rule (:func:`exclusions.create_rule`), and for a person rule the
    sweep that looks for more photos of the person, as ``sweep_job_id``. The rule is saved before the
    sweep is queued: a sweep that cannot be queued leaves a rule that covers what the person
    predicate covers, and ``POST .../sweep`` starts it again."""
    created = await exclusions.create_rule(session, project, request)
    if request.subject_kind != 'person':
        return created
    job = await start_sweep(session, project, created.rule.rule_id)
    async with project_tx(session, project):
        note = await identity_note(session, project, uuid.UUID(created.rule.rule_id))
    return created.model_copy(update={'sweep_job_id': job.id, 'identity_note': note})


# --- the sweep ------------------------------------------------------------------------------------


async def run_sweep_job(ctx: JobContext) -> dict[str, Any]:
    """``library_exclusion_sweep``: sweep ``params['rule_id']`` and record the run."""
    rule_id = uuid.UUID(str(ctx.params['rule_id']))
    async with bound_job_project(ctx) as project:
        return await sweep_rule(ctx, project, rule_id)


async def sweep_rule(ctx: JobContext, project: uuid.UUID, rule_id: uuid.UUID) -> dict[str, Any]:
    """One sweep of the rule, with its audit row. Counts only in the answer."""
    face_model: str | None = None
    recorded = False
    try:
        try:
            space = await embedding_space(Target.FACE)
        except EmbeddingSpaceError as exc:
            raise JobFailedError('no_face_space', str(exc)) from exc
        face_model = space.model_key
        try:
            thresholds = thresholds_for(face_model)
        except NoThresholdsError as exc:
            raise JobFailedError('exclusion_thresholds_missing', str(exc)) from exc
        found = await _target(project, rule_id, face_model, thresholds)
        if found is None:
            recorded = True
            return {'status': 'gone'}
        result = await _sweep(ctx, project, space, found)
        if result['status'] == 'done':
            result |= await body_link.link_bodies(ctx, project, found.rule_key, found.person_key)
        recorded = result['status'] != 'done'
        if not recorded:
            await _audit(project, rule_id, found, review.SWEEP_DONE)
            recorded = True
        return result
    finally:
        if not recorded:
            await _audit_failed(project, rule_id, face_model)


async def _target(
    project: uuid.UUID, rule_id: uuid.UUID, face_model: str, thresholds: Thresholds
) -> _Target | None:
    async with async_session_factory()() as session, project_tx(session, project):
        rule = await review.person_rule(session, project, rule_id)
        if rule is None:
            return None
        decisions = await read_decisions(session, project)
    person = chain_end(rule.person_key, decisions.merged)
    return _Target(rule.rule_key, person, face_model, thresholds, decisions)


async def _sweep(
    ctx: JobContext, project: uuid.UUID, space: Any, target: _Target
) -> dict[str, Any]:
    if target.person_key in target.decisions.closed:
        return {'status': 'person_forgotten'}
    seeds = await _seeds(project, target.person_key)
    vectors = await _seed_vectors(project, seeds)
    if not vectors:
        return {'status': 'done', 'seeds': len(seeds), 'faces': 0, 'written': 0}
    centre = person_centre(np.stack([vectors[k] for k in sorted(vectors)]))
    reached = sorted(await _reached(ctx, project, space, target, vectors))
    written = 0
    for done, part in enumerate(_chunks(reached, WRITE_BATCH), start=1):
        if ctx.cancelled():
            return {'status': 'cancelled', 'seeds': len(seeds), 'faces': len(reached)}
        n = await _write(project, target, centre, part)
        if n is None:
            return {'status': 'gone'}
        written += n
        await ctx.progress(done * WRITE_BATCH, len(reached), 'write', {'written': written})
    return {'status': 'done', 'seeds': len(seeds), 'faces': len(reached), 'written': written}


async def _seeds(project: uuid.UUID, person: int) -> list[int]:
    async with async_session_factory()() as session, project_tx(session, project):
        by_quality = await sweep_repo.seed_faces(session, project, person, limit=SEED_LIMIT + 1)
        prototypes = (
            await sweep_repo.prototype_faces(session, project, person, limit=SEED_LIMIT)
            if len(by_quality) > SEED_LIMIT
            else []
        )
    return choose_seeds(by_quality, prototypes)


async def _seed_vectors(project: uuid.UUID, seeds: Sequence[int]) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    async with async_session_factory()() as session, project_tx(session, project):
        for part in _chunks(seeds, WRITE_BATCH):
            out |= await face_vectors(session, project, part)
    return out


async def _reached(
    ctx: JobContext,
    project: uuid.UUID,
    space: Any,
    target: _Target,
    seeds: Mapping[int, np.ndarray],
) -> set[int]:
    """The faces within reach of a seed: its nearest faces that are not the person's already. Bounded by
    :data:`NEIGHBOURS_PER_SEED` per seed."""
    flt = FilterSql(_NOT_THE_PERSON, {'xs_person': target.person_key})
    reached: set[int] = set()
    for done, part in enumerate(_chunks(sorted(seeds), SEARCH_BATCH), start=1):
        if ctx.cancelled():
            break
        async with async_session_factory()() as session, project_tx(session, project):
            for seed in part:
                found = await search_space(
                    session,
                    project,
                    space,
                    vector_literal(seeds[seed].tolist()),
                    flt,
                    depth=NEIGHBOURS_PER_SEED,
                    count_missing=False,
                )
                reached.update(hit.item_key for hit in found.hits)
        await ctx.progress(done * SEARCH_BATCH, len(seeds), 'search', {'faces': len(reached)})
    return reached


async def _write(
    project: uuid.UUID, target: _Target, centre: np.ndarray, faces: Sequence[int]
) -> int | None:
    """The candidates among a batch of reached faces, scored against the person's centre; ``None``
    when the rule was deleted meanwhile."""
    async with async_session_factory()() as session, project_tx(session, project):
        vectors = await face_vectors(session, project, faces)
        scores = scores_at_or_above(centre, vectors, target.thresholds.floor)
        rows = await candidates_of(
            session, project, target.person_key, target.decisions, scores, target.thresholds
        )
        if not await sweep_repo.lock_rule(session, project, target.rule_key):
            return None
        return await sweep_repo.write_candidates(
            session,
            project,
            target.rule_key,
            target.person_key,
            [(c.photo_key, c.face_key, c.evidence, c.score) for c in rows],
        )


async def candidates_of(
    session: AsyncSession,
    project: uuid.UUID,
    person: int,
    decisions: Decisions,
    scores: Mapping[int, float],
    thresholds: Thresholds,
) -> list[Any]:
    """The candidate rows of faces with their cosine to the person's centre: a face rejected for the
    person is left out, a face that fails the quality gate needs ``t_strict``, and a face in the context
    band needs a photo of the person within ten minutes."""
    found = await faces_by_key(session, project, scores)
    photo_of = {f.face_key: f.photo_key for f in found}
    recognisable = {f.face_key for f in found if passes_gate(f.det_score, f.side_px)}
    refused = {
        f
        for f, persons in (await refusals(session, found, decisions.merged)).items()
        if person in persons
    }
    band = {
        photo_of[f]
        for f, s in scores.items()
        if f in photo_of
        and evidence_for(s, thresholds, recognisable=f in recognisable) == 'context'
    }
    near = await sweep_repo.photos_near_person(
        session, project, person, sorted(band), window_s=CONTEXT_WINDOW_S
    )
    return candidate_rows(scores, photo_of, refused, near, recognisable, thresholds)


# --- the audit ------------------------------------------------------------------------------------


async def _audit(project: uuid.UUID, rule_id: uuid.UUID, target: _Target, state: str) -> None:
    await record_audit(
        project,
        rule_id,
        target.rule_key,
        state=state,
        thresholds=audit_numbers(target.thresholds),
        face_model=target.face_model,
    )


async def _audit_failed(project: uuid.UUID, rule_id: uuid.UUID, face_model: str | None) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        rule = await review.person_rule(session, project, rule_id)
    if rule is not None:
        await record_audit(
            project,
            rule_id,
            rule.rule_key,
            state=review.SWEEP_FAILED,
            thresholds={},
            face_model=face_model,
        )


async def record_audit(
    project: uuid.UUID,
    rule_id: uuid.UUID,
    rule_key: int,
    *,
    state: str,
    thresholds: Mapping[str, float],
    face_model: str | None,
) -> None:
    """One ``exclusion_audit`` row for the rule as it stands: the counts a coverage answer serves
    (an unknown count, one that ran over its budget, is recorded as 0), the numbers used and the face
    model. Counts only, never an id or a name."""
    async with async_session_factory()() as session:
        covered = await exclusions.coverage(session, project, str(rule_id))
        async with project_tx(session, project):
            await review.write_audit(
                session,
                project,
                rule_key,
                review.AuditCounts(
                    n_photos_excluded=covered.n_excluded or 0,
                    n_candidates=covered.n_candidates,
                    n_reviewed=covered.n_reviewed,
                    n_pending_faces=covered.n_waiting_faces or 0,
                ),
                thresholds=thresholds,
                face_model=face_model,
                state=state,
            )


# --- the nightly check ----------------------------------------------------------------------------


async def nightly_check(project: uuid.UUID) -> list[uuid.UUID]:
    """The nightly check of the library's enabled person rules (the bound project): one audit row per
    rule, and the ids of the rules that need a sweep now. A rule needs one when it has never been
    audited, when its last audit failed, or when a person has since confirmed, rejected or merged a
    face of its person. A face model with no fitted thresholds is audited ``failed`` and sweeps
    nothing."""
    async with async_session_factory()() as session, project_tx(session, project):
        rules = await review.person_rules(session, project)
        if not rules:
            return []
        decisions = await read_decisions(session, project)
        last = await review.last_audits(session, [r.rule_key for r in rules])
        changed = await sweep_repo.changed_rules(
            session,
            [
                (r.rule_key, chain_end(r.person_key, decisions.merged), last[r.rule_key][0])
                for r in rules
                if r.rule_key in last
            ],
        )
    face_model: str | None = None
    thresholds: Thresholds | None = None
    try:
        face_model = (await embedding_space(Target.FACE)).model_key
        thresholds = thresholds_for(face_model)
    except (EmbeddingSpaceError, NoThresholdsError):
        thresholds = None
    due = []
    for rule in rules:
        await record_audit(
            project,
            rule.rule_id,
            rule.rule_key,
            state=review.SWEEP_FAILED if thresholds is None else review.SWEEP_DONE,
            thresholds={} if thresholds is None else audit_numbers(thresholds),
            face_model=face_model,
        )
        if thresholds is not None and needs_sweep(
            last.get(rule.rule_key), rule.rule_key in changed
        ):
            due.append(rule.rule_id)
    return due


def needs_sweep(prior: tuple[Any, str] | None, person_changed: bool) -> bool:
    """A rule needs a sweep when none ran (no audit row), the last one failed, or a person has changed
    its person since."""
    return prior is None or prior[1] == review.SWEEP_FAILED or person_changed


# --- a new face -----------------------------------------------------------------------------------


async def inherit_candidates(
    session: AsyncSession,
    project: uuid.UUID,
    faces: Sequence[FaceRow],
    vectors: Mapping[int, np.ndarray],
    references: tuple[Sequence[int], Mapping[int, np.ndarray]],
    decisions: Decisions,
    covered: Mapping[int, int],
) -> int:
    """Candidates for the new ``faces`` of the caller's transaction, written beside the faces
    themselves: a new face that scores as the excluded person of an enabled rule but is not placed in
    that person's faces (below the question band, or in the context band with the person close by in
    time) is a candidate of the rule at once, so its photo is covered before it can be listed.

    ``references`` is the people's reference faces (person of each, vector of each) the assignment
    already read; ``covered`` is the face to person map of the faces the assignment placed (assigned or
    in the question band). A face model with no fitted thresholds writes nothing: the person's rule
    shows its sweep as failed. Returns the rows written."""
    rules = await review.person_rules(session, project)
    if not rules or not faces:
        return 0
    try:
        thresholds = thresholds_for((await embedding_space(Target.FACE)).model_key)
    except NoThresholdsError:
        return 0
    ref_person, ref_vectors = references
    written = 0
    for rule in rules:
        person = chain_end(rule.person_key, decisions.merged)
        mine = [i for i, p in enumerate(ref_person) if p == person]
        if not mine or person in decisions.closed:
            continue
        centre = person_centre(np.stack([ref_vectors[i] for i in mine]))
        scores = scores_at_or_above(
            centre,
            {
                f.face_key: vectors[f.face_key]
                for f in faces
                if f.face_key in vectors and covered.get(f.face_key) != person
            },
            thresholds.floor,
        )
        if not scores:
            continue
        rows = await candidates_of(session, project, person, decisions, scores, thresholds)
        if not rows or not await sweep_repo.lock_rule(session, project, rule.rule_key):
            continue
        written += await sweep_repo.write_candidates(
            session,
            project,
            rule.rule_key,
            person,
            [(c.photo_key, c.face_key, c.evidence, c.score) for c in rows],
        )
    return written
