"""Assignment of new faces to the library's persons, between batch groupings.

:func:`assign_new_faces` runs in the caller's transaction: the job ``library_people_assign`` (the
work list is the ``pending`` ``face_grouping`` ledger rows G0b writes at ingest) or, in chapter 5,
an ingest batch right after it is stored. It only tries the project's people lock: when another
transaction holds it the call writes nothing and the rows stay pending for the tick, so ingest
workers never wait on each other.

A new face (no person yet) is scored by R1's rule (``docs/research/face_identity_eval.md`` lines
37-40): its best cosine to a person's reference faces (the ``face_prototype`` edges); 0.45 or more
assigns, from 0.30 a question, below nothing. It never goes to a person it refused, to a person
that already holds a face of its photo, to a merged-away person (only chain ends are targets) or to
a person whose forget is running; among the new faces of one photo only the best keeps a person.
Every photo of the call gets its ``face_grouping`` row ``done``, a photo with no face included.

A new face that scores as the excluded person of an enabled exclusion rule but was not placed in that
person (below the question band, or in the context band with the person close by in time) is written
as a candidate of the rule in the same transaction (:func:`inherit_candidates`), so its photo is
covered before the ledger row says the photo is processed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.config.project_context import current_project_key
from src.db.repos import person_faces as repo
from src.db.repos.analysers import LedgerEntry, record_ledger
from src.db.repos.faces import lock_faces
from src.db.repos.gallery_state import store_face_states
from src.domain import person_identity as rules
from src.domain.fold_face import chain_end
from src.services.face_identity.graph import reference_hits
from src.services.face_identity.grouping import (
    face_vectors,
    people_analysers,
    read_decisions,
    refusals,
)
from src.services.jobs.bound import bound_job_project
from src.services.library.exclusion_sweep import inherit_candidates
from src.services.library.people import face_switch, face_thumbs


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

PHOTOS_PER_CALL = 1_000
NEW = frozenset({'unassigned'})
"""The ``person_state`` of a face assignment places; any other face keeps its person."""
HOLDING = frozenset({*repo.OWNING, 'suggested'})
"""The states by which a face holds its photo in a person: a new face of that photo is not
placed there (confirming the question would put two faces of one photo in the person)."""


@dataclass(frozen=True)
class AssignOutcome:
    skipped: bool
    photos: int = 0
    faces: int = 0
    accepted: int = 0
    questioned: int = 0


async def _references(
    session: AsyncSession, project: uuid.UUID, merged: dict[int, int], closed: set[int]
) -> tuple[list[int], dict[int, np.ndarray]]:
    """The reference faces' persons (chain ends, persons under a forget left out) and vectors. A
    reference face counts only while its person still owns it: a reject or a move to another
    person since the run that chose it takes it out at once (prototype edges change only at the
    next grouping run)."""
    pairs = [
        (proto.face_key, chain_end(proto.person_key, merged))
        for proto in await repo.prototypes(session, project)
        if proto.state in repo.OWNING
        and proto.state_person is not None
        and chain_end(proto.state_person, merged) == chain_end(proto.person_key, merged)
    ]
    pairs = [(f, p) for f, p in pairs if p not in closed]
    vectors = await face_vectors(session, project, [f for f, _ in pairs])
    kept = [(f, p) for f, p in pairs if f in vectors]
    return [p for _, p in kept], {i: vectors[f] for i, (f, _) in enumerate(kept)}


async def assign_new_faces(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> AssignOutcome:
    """Place the new faces of the photos, in the caller's transaction (the project bound)."""
    if not await repo.lock_person_assign(session, current_project_key(), wait=False):
        return AssignOutcome(skipped=True)
    photos = sorted(set(photo_keys))
    faces = await repo.faces_of_photos(session, project, photos)
    states = await repo.people_of_faces(session, project, [f.face_key for f in faces])
    decisions = await read_decisions(session, project)
    held = {  # a question holds its photo too, as in the batch grouping's choice
        (f.frame_key, chain_end(person, decisions.merged))
        for f in faces
        if (person := states.get(f.face_key, (None, ''))[0]) is not None
        and states[f.face_key][1] in HOLDING
    }
    new = [f for f in faces if states.get(f.face_key, (None, 'unassigned'))[1] in NEW]
    vectors = await face_vectors(session, project, [f.face_key for f in new])
    new = [f for f in new if f.face_key in vectors]
    ref_person, ref_vectors = await _references(
        session, project, decisions.merged, decisions.closed
    )
    hits = reference_hits(
        np.stack([vectors[f.face_key] for f in new]) if new else np.zeros((0, 1), np.float32),
        np.stack([ref_vectors[i] for i in range(len(ref_person))])
        if ref_person
        else np.zeros((0, 1), np.float32),
        rules.REVIEW_COSINE,
    )
    cands: list[tuple[int, int, float]] = []
    for q, f in enumerate(new):
        best: dict[int, float] = {}
        for ref, sim in zip(*hits.of(q), strict=True):
            person = ref_person[int(ref)]
            best[person] = max(best.get(person, -1.0), float(sim))
        cands += [(f.face_key, p, s) for p, s in best.items()]
    refused = await refusals(session, new, decisions.merged)
    chosen = rules.choose_persons(cands, {f.face_key: f.frame_key for f in faces}, held, refused)
    analysers = await people_analysers(session)
    names = {'accept': 'face_grouping', 'review': 'face_review'}
    locked = await lock_faces(session, [f.face_key for f in new])
    # Re-read under the faces' lock: a face erased since the read gets no edge (edges carry no
    # face key), and a face a person confirmed meanwhile (the confirm takes the faces' lock, not
    # the people lock) is left as it is.
    now = await repo.people_of_faces(session, project, locked)
    still = {f for f in locked if now.get(f, (None, 'unassigned'))[1] in NEW}
    writes = [
        repo.EdgeWrite(face, c.person, analysers.by_name[names[c.band]], c.score)
        for face, c in chosen.items()
        if face in still
    ]
    await repo.replace_face_edges(session, project, sorted(still), repo.PLACING, writes)
    await store_face_states(session, project, locked)
    await inherit_candidates(
        session,
        project,
        [f for f in new if f.face_key in still],
        vectors,
        (ref_person, ref_vectors),
        decisions,
        {face: c.person for face, c in chosen.items() if face in still},
    )
    grouping = analysers.by_name['face_grouping']
    await record_ledger(
        session, project, [LedgerEntry(p, 'face_grouping', grouping, 'done') for p in photos]
    )
    return AssignOutcome(
        skipped=False,
        photos=len(photos),
        faces=len(new),
        accepted=sum(c.band == 'accept' for c in chosen.values()),
        questioned=sum(c.band == 'review' for c in chosen.values()),
    )


async def run_assign_job(ctx: JobContext) -> dict[str, int]:
    """``library_people_assign``: the pending photos of the bound library, 1,000 per transaction,
    in key order, until none is left or an ingest call holds the people lock (the tick starts the
    job again)."""
    totals = {'photos': 0, 'faces': 0, 'accepted': 0, 'questioned': 0, 'skipped': 0}
    after = 0
    async with bound_job_project(ctx) as project:
        if not face_switch.faces_on(await face_switch.library_values(project)):
            return totals  # recognition is off for this library: no face is placed, whoever started the job
        while not ctx.cancelled():
            async with ctx.session() as session:
                keys = await repo.pending_photos(
                    session, project, after=after, limit=PHOTOS_PER_CALL
                )
                if not keys:
                    break
                outcome = await assign_new_faces(session, project, keys)
            if outcome.skipped:
                totals['skipped'] += 1
                break
            after = keys[-1]
            for name in ('photos', 'faces', 'accepted', 'questioned'):
                totals[name] += getattr(outcome, name)
            await ctx.progress(totals['photos'], None, 'assign', totals)
        if totals['accepted'] + totals['questioned']:
            await face_thumbs.start_after_job(project, ctx.job_id)
    return totals
