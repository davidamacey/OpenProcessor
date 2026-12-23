"""The batch grouping of a library's faces into persons (job ``library_people_group``).

Run R1's method (``docs/research/face_identity_eval.md`` lines 15-21, 37-40): the exact graph of
every pair of gated faces at cosine 0.45, the merge-only average linkage with the same-photo rule,
groups of three faces or more are persons, up to ten reference faces each, and every face scored
by its best cosine to a person's reference faces (0.45 assigns, 0.30 asks).

A person's decisions are read first and win: a confirmed face anchors its person; a face of a
person a person acted on (named, merged into, rejected a face from, named in an exclusion rule or a
saved album, automation or print, or :attr:`~src.db.repos.person_faces.PersonRow.curated`) anchors it
too; a live
``face_rejected`` refuses a person for good; merge chains are followed to their live end; a
person whose forget is running is left alone (its faces are not touched and it gets no new
face). ``face_state`` is
written only by GF's :func:`~src.db.repos.gallery_state.store_face_states`, which folds the
claims over the edges, so a person's confirm or reject beats every edge written here.

Three phases: one short transaction reads (:func:`read_world`); the plan is computed with no
session (:func:`plan_people`); the writes go in chunks of about 1,000 faces, each a transaction
under the people lock (:func:`write_chunk`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from src.config.project_context import current_project_key
from src.db.repos import library_people_reads, person_faces as repo
from src.db.repos.analysers import (
    FACE_GROUPING_CONFIG,
    LedgerEntry,
    face_grouping_analyser,
    get_or_create_analyser,
    record_ledger,
)
from src.db.repos.claims import load_face_claims
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.faces import lock_faces
from src.db.repos.gallery_state import create_machine_entities, store_face_states
from src.db.repos.vector_stream import read_vectors_by_keys
from src.domain import person_identity as rules
from src.domain.embedding_spaces import Target
from src.domain.face_merge import merge_average, merge_centroids, reference_rows
from src.domain.fold_face import chain_end
from src.domain.job_failure import JobFailedError
from src.services.face_identity import graph
from src.services.face_identity.graph import face_edges, reference_hits, within_face_bound
from src.services.jobs.bound import bound_job_project
from src.services.library.graph.start import start_people_build
from src.services.library.people import face_thumbs


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

CHUNK_FACES = 1_000
CLAIMS_CHUNK = 1_000
PERSON = 'person'
REQUESTER = 'library-people-group'
"""Who asks for the graph build a run that changed persons starts."""


class NoFaceSpaceError(JobFailedError):
    """The project has no primary face space to read the vectors from (the job's ``error_code``)."""

    def __init__(self, project: uuid.UUID) -> None:
        super().__init__('no_face_space', f'project {project} has no primary face space')


@dataclass
class World:
    """What one run reads: the faces with a vector (rows of ``vectors``) and the decisions."""

    faces: list[repo.FaceRow]
    vectors: np.ndarray
    anchors: dict[int, int] = field(default_factory=dict)
    previous: dict[int, int] = field(default_factory=dict)
    refused: dict[int, set[int]] = field(default_factory=dict)
    confirmed: set[int] = field(default_factory=set)
    """Faces a person confirmed: anchors whose claim places them, so the run writes them no
    placing edge (an undo of the confirm then leaves the face to the machine)."""
    through: int = 0
    """The highest face key the library held when the run read it: faces above it are new to the
    next run (:mod:`src.services.library.people.chain` counts those no person holds)."""


@dataclass(frozen=True)
class PlannedEdge:
    face_key: int
    slot: int
    analyser: str
    weight: float | None


@dataclass
class Plan:
    """Slots are the persons of this run: an existing person's key, or ``None`` for a new one."""

    keys: dict[int, int | None]
    edges: list[PlannedEdge]
    faces: list[repo.FaceRow]


@dataclass(frozen=True)
class Analysers:
    by_name: dict[str, int]


async def people_analysers(session: AsyncSession) -> Analysers:
    """The three analysers of the people service: G0b's ``face_grouping`` identity, and the review
    and reference-face analysers of the same kind and version."""
    params = {'auto_cosine': rules.AUTO_COSINE, 'review_cosine': rules.REVIEW_COSINE}
    review = await get_or_create_analyser(
        session,
        kind=repo.GROUPING_KIND,
        name='face_review',
        version=rules.FACE_MODEL,
        params=params,
    )
    prototype = await get_or_create_analyser(
        session,
        kind=repo.GROUPING_KIND,
        name=repo.PROTOTYPE,
        version=rules.FACE_MODEL,
        params={
            **params,
            'reference_face_limit': rules.REFERENCE_FACE_LIMIT,
            'gate_min_det_score': rules.GATE_MIN_DET_SCORE,
            'gate_min_side_px': rules.GATE_MIN_SIDE_PX,
        },
    )
    grouping = await face_grouping_analyser(session)
    return Analysers({'face_grouping': grouping, 'face_review': review, repo.PROTOTYPE: prototype})


async def face_vectors(
    session: AsyncSession, project: uuid.UUID, face_keys: Sequence[int]
) -> dict[int, np.ndarray]:
    """The faces' unit vectors from the project's primary face space (ruling 3)."""
    space = await get_primary_space(session, project, Target.FACE)
    if space is None:
        raise NoFaceSpaceError(project)
    found = await read_vectors_by_keys(
        session, project, table=space.vector_table, dim=space.dim, keys=face_keys
    )
    out = {}
    for key, vec in found.items():
        v = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(v))
        if norm > 0:
            out[key] = v / norm  # the store keeps half floats: renormalise
    return out


@dataclass(frozen=True)
class Decisions:
    """A project's persons as the person left them: merge chains, anchors, closed persons."""

    merged: dict[int, int]
    anchored_persons: set[int]
    closed: set[int]


async def read_decisions(session: AsyncSession, project: uuid.UUID) -> Decisions:
    persons = await repo.persons(session, project)
    merged = {p.entity_key: p.merged_into for p in persons if p.merged_into is not None}
    ends = {chain_end(k, merged) for k in merged}
    kept = {chain_end(p.entity_key, merged) for p in persons if p.named or p.curated}
    # A rule names its person by key: were the faces regrouped under a new key, the rule would
    # cover nothing, so a person a rule names is one a person acted on, as a named one.
    ruled = {chain_end(k, merged) for k in await repo.persons_named_by_rules(session, project)}
    # A saved album, automation or print names its person by id: the same holds for them.
    saved = await library_people_reads.persons_named_by_documents(session, project)
    closed = {chain_end(k, merged) for k in await repo.persons_under_forget(session, project)}
    return Decisions(merged, kept | ends | ruled | saved, closed)


async def refusals(
    session: AsyncSession, faces: Sequence[repo.FaceRow], merged: dict[int, int]
) -> dict[int, set[int]]:
    """Each face's refused persons, from its live claims (GF's loader, by photo, by set)."""
    out: dict[int, set[int]] = {}
    for lo in range(0, len(faces), CLAIMS_CHUNK):
        part = faces[lo : lo + CLAIMS_CHUNK]
        claims = await load_face_claims(
            session, {f.photo_key for f in part}, [f.face_id for f in part]
        )
        for f in part:
            refused = rules.refused_persons(claims.get(f.face_id, []), merged)
            if refused:
                out[f.face_key] = refused
    return out


def place_decisions(
    people: Sequence[repo.FacePerson],
    merged: Mapping[int, int],
    anchored_persons: Collection[int],
    refused: Mapping[int, Collection[int]],
    skip: Collection[int],
) -> tuple[dict[int, int], dict[int, int], set[int]]:
    """Each face's previous person and anchor (``face key -> person``, at chain ends) and the
    confirmed faces, faces in ``skip`` left out. A face anchors its person when it is
    confirmed, or assigned to a person a person acted on (``anchored_persons``, see
    :func:`read_decisions`) or refused a face of (a reject, a split's reject: ruling 22 Nov). So a run
    never undoes a split: the rest of the old person holds it and the merge keeps it apart from the
    faces split off."""
    acted = set(anchored_persons) | {p for persons in refused.values() for p in persons}
    previous: dict[int, int] = {}
    anchors: dict[int, int] = {}
    confirmed: set[int] = set()
    for fp in people:
        if fp.face_key in skip:
            continue
        person = chain_end(fp.person_key, merged)
        if fp.state in repo.OWNING:
            previous[fp.face_key] = person
        if fp.state == 'confirmed':
            confirmed.add(fp.face_key)
        if fp.state == 'confirmed' or (fp.state == 'assigned' and person in acted):
            anchors[fp.face_key] = person
    return previous, anchors, confirmed


async def read_world(session: AsyncSession, project: uuid.UUID, decisions: Decisions) -> World:
    """The faces, vectors and decisions of one run, in the caller's (short) transaction. Faces of a
    person under a running forget are left out: nothing about them changes. A project past the
    face bound fails before a face row or vector is read."""
    within_face_bound(await repo.count_faces(session, project, cap=graph.MAX_GROUPING_FACES + 1))
    people = await repo.face_people(session, project)
    end = {fp.face_key: chain_end(fp.person_key, decisions.merged) for fp in people}
    owning = {fp.face_key for fp in people if fp.state in repo.OWNING}
    frozen = {f for f in owning if end[f] in decisions.closed}
    everyone = await repo.project_faces(session, project)
    faces = [f for f in everyone if f.face_key not in frozen]
    vectors = await face_vectors(session, project, [f.face_key for f in faces])
    faces = [f for f in faces if f.face_key in vectors]
    refused = await refusals(session, faces, decisions.merged)
    previous, anchors, confirmed = place_decisions(
        people, decisions.merged, decisions.anchored_persons, refused, frozen
    )
    return World(
        faces,
        np.stack([vectors[f.face_key] for f in faces]) if faces else np.zeros((0, 1), np.float32),
        anchors,
        previous,
        refused,
        confirmed,
        max((f.face_key for f in everyone), default=0),
    )


def _person_groups(
    world: World, gated: np.ndarray
) -> tuple[dict[int, list[int]], dict[int, int | None]]:
    """Rows of each person group of the gated faces and its key (stable across runs)."""
    keys_of = [world.faces[r].face_key for r in gated]
    x = world.vectors[gated]
    tag = {i: world.anchors[k] for i, k in enumerate(keys_of) if k in world.anchors}
    refused = {i: world.refused[k] for i, k in enumerate(keys_of) if k in world.refused}
    photo = [world.faces[r].frame_key for r in gated]
    labels = merge_average(
        x,
        face_edges(x, rules.GROUPING_FLOOR),
        rules.GROUPING_FLOOR,
        photo=photo,
        anchor=tag,
        refused=refused,
    )
    first = [
        rows
        for rows in rules.group_members(labels.tolist()).values()
        if len(rows) >= rules.MIN_PERSON_FACES or any(i in tag for i in rows)
    ]
    groups = {
        g: [int(gated[i]) for i in rows]
        for g, rows in merged_persons(x, first, photo, tag, refused).items()
    }
    faces = {g: [world.faces[r].face_key for r in rows] for g, rows in groups.items()}
    gated_keys = set(keys_of)
    previous = {f: p for f, p in world.previous.items() if f in gated_keys}
    keys = rules.stable_person_keys(faces, previous, world.anchors)
    kept = _without_refusals(world, groups, keys)
    return kept, {g: keys[g] for g in kept}


def merged_persons(
    x: np.ndarray,
    persons: Sequence[Sequence[int]],
    photo: Sequence[int],
    anchor: Mapping[int, int],
    refused: Mapping[int, Collection[int]],
) -> dict[int, list[int]]:
    """The persons of the first pass (rows of ``x``, each list one person) merged by the centroid
    pass at :data:`~src.domain.person_identity.PERSON_MERGE_COSINE`, rows ascending per person. A
    person's photos and tags are those of its faces (the first pass keeps one anchor per group)."""
    if not persons:
        return {}
    sums = np.stack([x[list(rows)].sum(axis=0) for rows in persons])
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    centroids = (sums / np.where(norms > 0, norms, 1.0)).astype(np.float32)
    tags = {p: anchor[i] for p, rows in enumerate(persons) for i in rows if i in anchor}
    refusals: dict[int, set[int]] = {}
    for p, rows in enumerate(persons):
        for i in rows:
            refusals.setdefault(p, set()).update(refused.get(i, ()))
    labels = merge_centroids(
        sums,
        [len(rows) for rows in persons],
        face_edges(centroids, rules.PERSON_MERGE_COSINE),
        rules.PERSON_MERGE_COSINE,
        photos=[{photo[i] for i in rows} for rows in persons],
        anchor=tags,
        refused={p: r for p, r in refusals.items() if r},
    )
    return {
        g: sorted(i for p in members for i in persons[p])
        for g, members in rules.group_members(labels.tolist()).items()
    }


def _without_refusals(
    world: World, groups: dict[int, list[int]], keys: dict[int, int | None]
) -> dict[int, list[int]]:
    """The groups less each face that refused the group's person. The merge blocks a refusal only
    against an anchored person, so a face can merge into the group of a machine person it refused
    and the group keep that person's key by overlap; such a face is scored instead, where its
    refusal holds. A group left below three faces with no anchor is no person."""
    out: dict[int, list[int]] = {}
    for g, rows in groups.items():
        person = keys[g]
        kept = [r for r in rows if person not in world.refused.get(world.faces[r].face_key, set())]
        anchored = any(world.faces[r].face_key in world.anchors for r in kept)
        if kept and (len(kept) >= rules.MIN_PERSON_FACES or anchored):
            out[g] = kept
    return out


def plan_people(world: World, closed: set[int]) -> Plan:
    """The persons and edges of one run, from the world alone (no session)."""
    faces = world.faces
    gated = np.array(
        [i for i, f in enumerate(faces) if rules.passes_gate(f.det_score, f.side_px)], np.int64
    )
    groups, keys = _person_groups(world, gated)
    slot_of_key = {k: g for g, k in keys.items() if k is not None}
    fixed = {r: g for g, rows in groups.items() for r in rows}
    for r, f in enumerate(faces):
        anchor = world.anchors.get(f.face_key)
        if r not in fixed and anchor is not None and anchor in slot_of_key:
            fixed[r] = slot_of_key[anchor]
    fixed = _one_face_per_photo(world, fixed, keys)
    refs = {
        g: reference_rows(world.vectors, np.asarray(kept), rules.REFERENCE_FACE_LIMIT)
        for g, rows in groups.items()
        if (kept := [r for r in rows if fixed.get(r) == g])
    }
    edges = [
        PlannedEdge(faces[int(r)].face_key, g, repo.PROTOTYPE, None)
        for g, rows in refs.items()
        for r in rows
    ]
    for r, g in fixed.items():
        if faces[r].face_key in world.confirmed:
            continue  # its claim places it
        weight = float((world.vectors[refs[g]] @ world.vectors[r]).max()) if g in refs else None
        edges.append(PlannedEdge(faces[r].face_key, g, 'face_grouping', weight))
    edges += _scored(world, fixed, refs, keys, closed)
    anchored_away = [
        PlannedEdge(f.face_key, -1 - i, 'face_grouping', None)
        for i, f in enumerate(faces)
        if f.face_key in world.anchors
        and f.face_key not in world.confirmed
        and world.anchors[f.face_key] not in slot_of_key
        and i not in fixed
    ]
    keys |= {e.slot: world.anchors[e.face_key] for e in anchored_away}
    return Plan(keys, edges + anchored_away, faces)


def _one_face_per_photo(
    world: World, fixed: dict[int, int], keys: dict[int, int | None]
) -> dict[int, int]:
    """The placed faces less each machine face whose photo already has a face in its person (note
    line 18): anchored faces hold their ``(photo, person)`` first, then the members in row order.
    An anchored face below the gate joins its person outside the merge, and two groups anchored to
    one person may share a photo, so the merge's own rule does not cover these. A face dropped here
    is scored instead, where the same rule holds."""
    faces = world.faces
    anchored = {r: g for r, g in fixed.items() if faces[r].face_key in world.anchors}
    taken = {(faces[r].frame_key, _ident(g, keys)) for r, g in anchored.items()}
    out = dict(anchored)
    for r in sorted(set(fixed) - set(anchored)):
        pair = (faces[r].frame_key, _ident(fixed[r], keys))
        if pair not in taken:
            taken.add(pair)
            out[r] = fixed[r]
    return out


def _ident(slot: int, keys: dict[int, int | None]) -> int:
    """A slot's person for the choice: its key, or a negative stand-in for a person not made yet
    (two slots anchored to one person are one person)."""
    key = keys[slot]
    return -1 - slot if key is None else key


def _scored(
    world: World,
    fixed: dict[int, int],
    refs: dict[int, np.ndarray],
    keys: dict[int, int | None],
    closed: set[int],
) -> list[PlannedEdge]:
    """The best allowed person of every face that is neither a member nor anchored."""
    faces = world.faces
    order = sorted(refs)
    ref_rows = np.concatenate([refs[g] for g in order]) if order else np.zeros(0, np.int64)
    ref_slot = [g for g in order for _ in refs[g]]
    free = [
        r for r in range(len(faces)) if r not in fixed and faces[r].face_key not in world.anchors
    ]
    hits = reference_hits(world.vectors[free], world.vectors[ref_rows], rules.REVIEW_COSINE)
    slot_of = {_ident(g, keys): g for g in sorted(refs, reverse=True)}
    cands: list[tuple[int, int, float]] = []
    for q, r in enumerate(free):
        best: dict[int, float] = {}
        for ref, sim in zip(*hits.of(q), strict=True):
            person = _ident(ref_slot[int(ref)], keys)
            best[person] = max(best.get(person, -1.0), float(sim))
        cands += [(r, p, s) for p, s in best.items() if p not in closed]
    refused = {r: world.refused.get(faces[r].face_key, set()) for r in free}
    held = {(faces[r].frame_key, _ident(g, keys)) for r, g in fixed.items()}
    photo_of = {r: f.frame_key for r, f in enumerate(faces)}
    chosen = rules.choose_persons(cands, photo_of, held, refused)
    names = {'accept': 'face_grouping', 'review': 'face_review'}
    return [
        PlannedEdge(faces[r].face_key, slot_of[c.person], names[c.band], c.score)
        for r, c in chosen.items()
    ]


def chunks(faces: Sequence[repo.FaceRow], size: int = CHUNK_FACES) -> list[list[repo.FaceRow]]:
    """The faces in chunks of about ``size``, a photo's faces never split across two."""
    out: list[list[repo.FaceRow]] = []
    current: list[repo.FaceRow] = []
    for f in sorted(faces, key=lambda f: (f.photo_key, f.face_key)):
        if len(current) >= size and current[-1].photo_key != f.photo_key:
            out.append(current)
            current = []
        current.append(f)
    if current:
        out.append(current)
    return out


def _key(plan: Plan, slot: int) -> int:
    key = plan.keys[slot]
    if key is None:
        msg = f'person slot {slot} has no entity: the chunk made it before writing'
        raise RuntimeError(msg)
    return key


@dataclass(frozen=True)
class _Now:
    """What may have changed since the run's read, re-read under the people lock: the persons that
    still exist, their merge chains, and the persons whose forget is running (at chain ends)."""

    alive: set[int]
    merged: dict[int, int]
    closed: set[int]

    def takes(self, person: int | None) -> bool:
        """Whether a planned person may still get a face (``None``: a person this run makes)."""
        if person is None:
            return True
        return person in self.alive and chain_end(person, self.merged) not in self.closed

    def on_stored(self, person: int, stored: set[int]) -> int:
        """The person to write a face's edge to: the person its stored edge names when that
        person's chain ends at ``person`` (a merged-away person keeps its faces' edges, so a merge
        withdrawn later gives them back), else ``person``."""
        if person in stored:
            return person
        same = sorted(k for k in stored if chain_end(k, self.merged) == person)
        return same[0] if same else person

    def frozen(self, person: int | None, state: str) -> bool:
        """Whether a face is its forgetting person's: left exactly as it is."""
        return (
            person is not None
            and state in repo.OWNING
            and chain_end(person, self.merged) in self.closed
        )


async def _now(session: AsyncSession, project: uuid.UUID) -> _Now:
    persons = await repo.persons(session, project)
    merged = {p.entity_key: p.merged_into for p in persons if p.merged_into is not None}
    forgetting = await repo.persons_under_forget(session, project)
    return _Now({p.entity_key for p in persons}, merged, {chain_end(k, merged) for k in forgetting})


def _confirmed_person(state: tuple[int | None, str] | None) -> int | None:
    """The person a face is confirmed in, from its ``face_state`` read under the faces' lock."""
    if state is None or state[1] != 'confirmed':
        return None
    return state[0]


async def write_chunk(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    plan: Plan,
    chunk: Sequence[repo.FaceRow],
    analysers: Analysers,
) -> int:
    """Write one chunk under the people lock: new persons, the faces' edges, their folded state and
    the ledger rows of their photos that were open. The edges a face's chunk does not hold are its
    own; persons made here are kept in ``plan.keys`` for the next chunks. The rows changed.

    The plan is minutes old by the last chunk, so the chunk re-reads, under the lock lane ER-a's
    erasure also takes, the persons that still exist and those whose forget is running: a face of
    a forgetting person is not touched, and no edge goes to a forgetting or deleted person (its
    face stays unassigned until the next run). A face's edge stays on the person it names when
    that person's merge chain now ends at the planned person, so undoing a merge after a run
    still gives the person its faces back."""
    await repo.lock_person_assign(session, lock_key, wait=True)
    now = await _now(session, project)
    locked = await lock_faces(session, [f.face_key for f in chunk])
    states = await repo.people_of_faces(session, project, locked)
    faces = [f for f in locked if not now.frozen(*states.get(f, (None, '')))]
    wanted = set(faces)
    planned = [e for e in plan.edges if e.face_key in wanted and now.takes(plan.keys[e.slot])]
    new_slots = sorted({e.slot for e in planned if plan.keys.get(e.slot) is None})
    made = await create_machine_entities(
        session,
        project,
        PERSON,
        [(None, {'analyser_id': analysers.by_name['face_grouping']})] * len(new_slots),
    )
    plan.keys.update({slot: ref.entity_key for slot, ref in zip(new_slots, made, strict=True)})
    stored = await repo.edge_persons(session, project, faces, repo.OWNED)
    writes = [
        repo.EdgeWrite(
            e.face_key,
            now.on_stored(_key(plan, e.slot), stored.get(e.face_key, set())),
            analysers.by_name[e.analyser],
            e.weight,
        )
        for e in planned
    ]
    # A face a person confirmed (maybe after the read: the confirm writer takes the faces' lock,
    # not the people lock) keeps its machine edges, so an undo of the confirm gives it back to
    # the machine's person; only its reference-face edges follow the run, to its own person.
    confirmed = {f: person for f in faces if (person := _confirmed_person(states.get(f)))}
    prototype = analysers.by_name[repo.PROTOTYPE]
    machine = [f for f in faces if f not in confirmed]
    changed = await repo.replace_face_edges(
        session, project, machine, repo.OWNED, [w for w in writes if w.face_key not in confirmed]
    )
    changed += await repo.replace_face_edges(
        session,
        project,
        sorted(confirmed),
        (repo.PROTOTYPE,),
        [
            w
            for w in writes
            if w.face_key in confirmed
            and w.analyser_id == prototype
            and chain_end(w.person_key, now.merged) == chain_end(confirmed[w.face_key], now.merged)
        ],
    )
    changed += await store_face_states(session, project, faces)
    grouping = analysers.by_name['face_grouping']
    photos = await repo.open_grouping_photos(session, project, sorted({f.photo_key for f in chunk}))
    await record_ledger(
        session, project, [LedgerEntry(p, 'face_grouping', grouping, 'done') for p in photos]
    )
    return changed


def successions(world: World, plan: Plan) -> tuple[dict[int, int], set[int]]:
    """The persons the run left without a face, each with the person more than half of its faces went to, and
    the persons that hold faces. Faces scattered over several persons name no successor."""
    now = {f: p for f, p in world.anchors.items() if f in world.confirmed}
    for e in plan.edges:
        person = plan.keys.get(e.slot)
        if e.analyser == 'face_grouping' and person is not None:
            now[e.face_key] = person
    standing = set(now.values())
    went: defaultdict[int, Counter[int]] = defaultdict(Counter)
    sizes = Counter(world.previous.values())
    for face, person in world.previous.items():
        if person not in standing and face in now:
            went[person][now[face]] += 1
    out: dict[int, int] = {}
    for person, to in went.items():
        successor, faces = to.most_common(1)[0]
        if faces * 2 > sizes[person]:
            out[person] = successor
    return out, standing


async def run_grouping(ctx: JobContext, project: uuid.UUID, lock_key: int) -> dict[str, int | str]:
    """One full grouping run of the bound project; the counts and the grouping digest for the job
    result."""
    async with ctx.session() as session:
        analysers = await people_analysers(session)
        decisions = await read_decisions(session, project)
        world = await read_world(session, project, decisions)
    plan = plan_people(world, decisions.closed)
    parts = chunks(plan.faces)
    changed = 0
    for done, chunk in enumerate(parts, start=1):
        async with ctx.session() as session:
            changed += await write_chunk(session, project, lock_key, plan, chunk, analysers)
        await ctx.progress(done, len(parts), 'write')
    async with ctx.session() as session:
        await repo.lock_person_assign(session, lock_key, wait=True)
        await repo.store_successors(session, project, *successions(world, plan))
    persons = {plan.keys.get(e.slot) for e in plan.edges if e.analyser == 'face_grouping'}
    persons.discard(None)  # a slot whose every edge a chunk dropped made no person
    return {
        'faces': len(plan.faces),
        'persons': len(persons),
        'rows_changed': changed,
        'face_key_max': world.through,
        'grouping_config': FACE_GROUPING_CONFIG,
    }


async def run_group_job(ctx: JobContext) -> dict[str, int | str]:
    """``library_people_group``: group every face of the bound library project. A resumed job runs
    again from the start: each written chunk is a previous membership the next run keeps. A run that changed
    memberships starts the graph build of scope ``people`` (:mod:`~src.services.library.graph.start`)."""
    async with bound_job_project(ctx) as project:
        counts = await run_grouping(ctx, project, current_project_key())
        await face_thumbs.start_after_job(project, ctx.job_id)
        if int(counts['rows_changed']):
            await start_people_build(
                project, str(ctx.job_id), requested_by=REQUESTER, parent_job_id=ctx.job_id
            )
        return counts
