"""The meanings build on a real PostgreSQL (database tier, pending the wave run): the rows it writes, the
difference of a re-run, a person's removal, group mode and the detail answers.

The vectors are made up on the axes of the library's frame space (a photo on axis 0 is "beach", on axis 1
"snow"), the phrase vectors likewise, so every cosine is known: 1.0 on the same axis, 0.0 on another.
The build is driven through :func:`src.services.library.meanings.build.build_batch` with a hand-made
:class:`~src.services.library.meanings.build.Run` (the text encoder is Triton's, which this tier has not).
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest
from db._library_people_seed import PeopleWorld, new_people_world
from sqlalchemy import text

from src.core.exceptions import RequestRejectedError
from src.db.queries.library_filter.meanings import utility_clause
from src.db.repos import event_judge_work
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.embedding_spaces import SpaceRow, list_spaces
from src.db.repos.gallery_state import create_machine_entity, store_memberships
from src.db.repos.vectors import VectorRow, insert_vectors
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_entity import member_removed
from src.domain.embedding_spaces import ResolvedSpace, Role, Target
from src.domain.meanings import resolve_limits
from src.schemas.curation.meaning_set import MeaningSetBody
from src.services.config_store import research_kinds
from src.services.jobs.service import start_job
from src.services.library.meanings import (
    answers,
    build,
    document,
    entities,
    group,
    status,
    template,
)
from src.services.projects.store import run_repo
from src.services.record import human


pytestmark = pytest.mark.db

MODEL = 'test_encoder@1'
SHIPPED_MODEL = 'pe_core_l14_336@1'  # the shipped set holds numbers for it
PHOTO_LIMIT = 0.5
GROUP_LIMIT = 0.3
KEEP_OUT_LIMIT = 0.3
"""The keep-out limit of every ``utility`` meaning of the tests (``Lab.keep_out`` changes it)."""


def _entry(name: str, axis: int, *, mode: str = 'photo', kind: str = 'theme') -> dict[str, Any]:
    more = {'min_share': 0.5} if mode == 'group' else {}
    return {
        'name': name,
        'kind': kind,
        'labels': {'en': name.title()},
        'phrases': [f'{name} on axis {axis}', f'{name} again on axis {axis}'],
        'mode': mode,
        **more,
    }


def _body(*entries: dict[str, Any]) -> MeaningSetBody:
    return MeaningSetBody.model_validate({'meanings': list(entries)})


class Lab:
    """A library with its frame space, photos with made-up vectors, and a hand-made run."""

    def __init__(self, pg: Any) -> None:
        self.w: PeopleWorld = new_people_world(pg)

        async def read() -> SpaceRow:
            spaces = await run_repo(
                'read the spaces', list_spaces, self.w.project, target=Target.FRAME
            )
            return next(s for s in spaces if s.role == Role.PRIMARY.value)

        self.space = asyncio.run(read())
        self.dim = int(self.space.dim)
        self.keep_out = KEEP_OUT_LIMIT

    @property
    def project(self) -> Any:
        return self.w.project

    def axis(self, i: int, tilt: float = 0.0) -> np.ndarray:
        """A unit vector on axis ``i``; with ``tilt`` the cosine to that axis (the rest on axis 7)."""
        v = np.zeros(self.dim, dtype=np.float32)
        v[i] = tilt or 1.0
        if tilt:
            v[7] = float(np.sqrt(1 - tilt**2))
        return v

    def photos(self, vectors: dict[int, np.ndarray | None]) -> dict[int, int]:
        """The photos ``n`` of the test, each with its vector (``None``: no vector); their keys."""
        keys = {n: self.w.photo(n) for n in vectors}
        rows = [
            VectorRow(keys[n], [float(x) for x in v]) for n, v in vectors.items() if v is not None
        ]

        async def put(session: Any) -> None:
            assert self.w.record.lock_key is not None
            await insert_vectors(session, self.project, self.w.record.lock_key, self.space, rows)

        self.w.run(put)
        return keys

    def phrase_vectors(self, body: MeaningSetBody) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for m in body.meanings:
            axis = int(m.phrases[0].rsplit(' ', 1)[1])
            for t in m.phrases:
                out[t] = self.axis(axis)
        return out

    async def _run(self, body: MeaningSetBody, revision: int) -> build.Run:
        resolved = ResolvedSpace(
            space_key=self.space.space_key,
            target=Target.FRAME,
            vector_field=self.space.vector_field,
            dim=self.dim,
            model_key='test_encoder',
            model_version=1,
            triton_image_model=None,
            triton_text_model=None,
            vector_table=self.space.vector_table,
            input_size=None,
        )
        async with async_session_factory()() as session, project_tx(session, self.project):
            analyser = await build.meanings_analyser(session, body, revision, MODEL)
        keys = await entities.sync(self.project, document.LoadedSet(body, revision), analyser)
        limits = {
            m.name: resolve_limits(
                (PHOTO_LIMIT, GROUP_LIMIT if m.mode == 'group' else None),
                floor=None,
                keep_out=self.keep_out if m.kind == 'utility' else None,
            )
            for m in body.meanings
        }
        scored = build.scored_meanings(body, limits, self.phrase_vectors(body), keys.by_name)
        return build.Run(
            self.project, resolved, MODEL, revision, analyser, keys, scored,
            build.guard_needs(scored),
        )  # fmt: skip

    def build(
        self, body: MeaningSetBody, revision: int, photo_keys: list[int]
    ) -> build.BatchCounts:
        """One run over ``photo_keys`` under ``body`` at ``revision``."""

        async def go() -> build.BatchCounts:
            with self.w.bound():
                return await build.build_batch(await self._run(body, revision), photo_keys)

        return asyncio.run(go())

    def judge_waiting(self, body: MeaningSetBody, revision: int) -> int:
        """The events the events job queued, judged as the end of a build run does."""

        async def go() -> int:
            with self.w.bound():
                run = await self._run(body, revision)
                return await group.judge_waiting_events(
                    self.project,
                    analyser_id=run.analyser_id,
                    vector_table=run.space.vector_table,
                    meanings=run.group_meanings,
                )

        return asyncio.run(go())

    def open_event_work(self, photo_keys: list[int]) -> None:
        """What the events job does for an event it made or changed: a row on one of its photos."""

        async def go(session: Any) -> None:
            analyser = await get_or_create_analyser(
                session, kind='events', name='library_events', version='test', params={}
            )
            await event_judge_work.open_work(
                session, self.project, analyser_id=analyser, photo_keys=photo_keys
            )

        self.w.run(go)

    def sql(self, statement: str, *args: Any) -> list[tuple[Any, ...]]:
        return self.w.sql(statement, *args)

    def edges(self) -> set[tuple[str, int]]:
        """``(meaning name, photo key)`` of every edge to a meaning."""
        rows = self.sql(
            'SELECT e.machine_name, g.subject_key FROM entity_edges g JOIN entities e USING (entity_key) '
            "WHERE e.kind = 'meaning' AND e.project_id = %s",
            self.project,
        )
        return {(r[0], r[1]) for r in rows}

    def members(self) -> set[tuple[str, int]]:
        rows = self.sql(
            'SELECT e.machine_name, m.subject_key FROM membership_state m JOIN entities e USING (entity_key) '
            "WHERE e.kind = 'meaning' AND e.project_id = %s",
            self.project,
        )
        return {(r[0], r[1]) for r in rows}

    def kept_out(self) -> set[tuple[str, int]]:
        """``(meaning name, photo key)`` of every keep-out row."""
        rows = self.sql(
            'SELECT e.machine_name, k.photo_key FROM meaning_keep_out k JOIN entities e USING (entity_key) '
            'WHERE k.project_id = %s',
            self.project,
        )
        return {(r[0], r[1]) for r in rows}

    def eligible(self) -> set[int]:
        """The photos the created-output utility clause lets through, meanings on."""
        rows = self.sql(
            'SELECT s.photo_key FROM photo_state s WHERE s.project_id = %s AND '
            + ' AND '.join(utility_clause(True)),
            self.project,
        )
        return {r[0] for r in rows}

    def edge_versions(self, name: str) -> dict[int, str]:
        """``xmin`` of each edge of a meaning: it moves when the row is written."""
        rows = self.sql(
            'SELECT g.subject_key, g.xmin::text FROM entity_edges g JOIN entities e USING (entity_key) '
            'WHERE e.machine_name = %s AND e.project_id = %s',
            name,
            self.project,
        )
        return dict(rows)

    def ledger(self) -> dict[int, str]:
        rows = self.sql(
            "SELECT photo_key, state FROM analysis_ledger WHERE kind = 'meanings' AND project_id = %s",
            self.project,
        )
        return dict(rows)

    def event(self, photos: list[int]) -> int:
        """An event entity holding ``photos`` (machine edges folded into ``membership_state``)."""

        async def make(session: Any) -> int:
            analyser = await get_or_create_analyser(
                session, kind='events', name='library_events', version='test', params={}
            )
            ref = await create_machine_entity(
                session, self.project, 'event', None, {'analyser_id': analyser}
            )
            await session.execute(
                text(
                    'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, '
                    "analyser_id, weight) SELECT :e, :project, 'photo', k, :a, NULL "
                    'FROM unnest(CAST(:ks AS bigint[])) k ON CONFLICT DO NOTHING'
                ),
                {'e': ref.entity_key, 'project': self.project, 'a': analyser, 'ks': photos},
            )
            await store_memberships(session, self.project, [(ref.entity_key, k) for k in photos])
            return ref.entity_key

        return self.w.run(make)


@pytest.fixture
def lab(pg: Any, bound_async_engine: Any) -> Lab:
    return Lab(pg)


def _two_meanings() -> MeaningSetBody:
    return _body(_entry('beach', 0), _entry('snow', 1))


def _library(lab: Lab) -> dict[int, int]:
    """Photos 0 and 1 are beach, 2 and 3 snow, 4 neither, 5 has no vector."""
    return lab.photos(
        {0: lab.axis(0), 1: lab.axis(0), 2: lab.axis(1), 3: lab.axis(1), 4: lab.axis(2), 5: None}
    )


def test_the_right_photos_get_edges_and_the_ledger_closes_those_with_a_vector(lab: Lab) -> None:
    photos = _library(lab)
    counts = lab.build(_two_meanings(), 1, sorted(photos.values()))
    assert lab.edges() == {
        ('beach', photos[0]),
        ('beach', photos[1]),
        ('snow', photos[2]),
        ('snow', photos[3]),
    }
    assert lab.members() == lab.edges()
    assert counts.inserted == 4
    assert lab.ledger() == {
        photos[n]: 'done' for n in range(5)
    }  # photo 5 has no vector: still waiting
    counts_of = dict(
        lab.sql(
            'SELECT e.machine_name, s.member_count FROM entity_state s JOIN entities e USING (entity_key) '
            "WHERE e.kind = 'meaning' AND e.project_id = %s",
            lab.project,
        )
    )
    assert counts_of == {'beach': 2, 'snow': 2}


def test_a_late_photo_is_eligible_after_the_build_the_run_end_starts_and_not_before(
    lab: Lab,
) -> None:
    photos = _library(lab)
    early = [photos[n] for n in (0, 1, 2, 3)]
    late = photos[4]
    lab.build(_two_meanings(), 1, early)
    assert lab.eligible() == set(
        early
    )  # the late photo waits on the ledger: out of albums and memories
    lab.build(
        _two_meanings(), 1, [late]
    )  # the incremental build takes only what the ledger has not closed
    assert lab.eligible() == {*early, late}


def test_a_photo_ingested_by_a_direct_route_is_seen_by_the_short_slot_read_until_its_build(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A photo stored by ``POST /ingest/image`` has a vector and no ledger row and starts no run: the
    short-slot tick's read finds it, the build it starts closes it, and the read then answers nothing. A
    photo with no vector (photo 5) never counts, so the tick does not start a build that closes nothing."""
    photos = _library(lab)
    body = _body(_entry('beach', 0), _entry('snow', 1))

    async def save_document() -> tuple[str, MeaningSetBody, int]:
        with lab.w.bound():
            async with async_session_factory()() as session, project_tx(session, lab.project):
                model = (await status.current(session, lab.project, None)).model
            assert model is not None
            on = body.model_dump(mode='json')
            for entry in on['meanings']:
                entry['thresholds'] = {model: {'photo': PHOTO_LIMIT}}
            saved = await research_kinds.save_document(
                document.KIND, document.DOCUMENT, on, expected_revision=None
            )
            async with async_session_factory()() as session:
                loaded = (await status.read_current(session, lab.project)).loaded
            assert loaded is not None
            assert loaded.revision == saved.revision
            return model, loaded.body, loaded.revision

    model, body, revision = asyncio.run(save_document())  # the build's analyser is the saved body's
    monkeypatch.setitem(globals(), 'MODEL', model)

    async def waiting() -> bool:
        with lab.w.bound():
            async with async_session_factory()() as session:
                return await build.wants_incremental_run(session, lab.project)

    early = [photos[n] for n in (0, 1, 2, 3)]
    lab.build(body, revision, early)
    assert asyncio.run(waiting())  # photo 4: a vector, no ledger row
    lab.build(body, revision, [photos[4]])
    assert not asyncio.run(waiting())  # photo 5 has no vector


def test_a_second_run_of_the_same_revision_writes_nothing(lab: Lab) -> None:
    photos = _library(lab)
    keys = sorted(photos.values())
    lab.build(_two_meanings(), 1, keys)
    before = {n: lab.edge_versions(n) for n in ('beach', 'snow')}
    again = lab.build(_two_meanings(), 1, keys)
    assert (again.inserted, again.updated, again.removed) == (0, 0, 0)
    assert {n: lab.edge_versions(n) for n in ('beach', 'snow')} == before


def test_an_edit_of_one_phrase_changes_only_the_rows_of_that_meaning(lab: Lab) -> None:
    photos = _library(lab)
    keys = sorted(photos.values())
    lab.build(_two_meanings(), 1, keys)
    beach_before = lab.edge_versions('beach')
    edited = _body(
        _entry('beach', 0), _entry('snow', 2)
    )  # snow now means axis 2: photo 4, not 2 and 3
    counts = lab.build(edited, 2, keys)
    assert (counts.inserted, counts.updated, counts.removed) == (1, 0, 2)
    assert lab.edges() == {
        ('beach', photos[0]),
        ('beach', photos[1]),
        ('snow', photos[4]),
    }
    assert lab.edge_versions('beach') == beach_before  # not one beach row was written
    assert set(lab.ledger().values()) == {'done'}


def test_a_meaning_the_document_drops_is_deactivated_and_loses_its_edges(lab: Lab) -> None:
    photos = _library(lab)
    keys = sorted(photos.values())
    lab.build(_two_meanings(), 1, keys)
    lab.build(_body(_entry('beach', 0)), 2, keys)
    assert {name for name, _ in lab.edges()} == {'beach'}
    active = dict(
        lab.sql(
            'SELECT e.machine_name, d.active FROM meaning_details d JOIN entities e USING (entity_key) '
            'WHERE d.project_id = %s',
            lab.project,
        )
    )
    assert active == {'beach': True, 'snow': False}
    lab.build(_two_meanings(), 3, keys)  # the name comes back: the same entity, active again
    assert {name for name, _ in lab.edges()} == {'beach', 'snow'}


def test_a_persons_removal_survives_a_re_run(lab: Lab) -> None:
    photos = _library(lab)
    keys = sorted(photos.values())
    lab.build(_two_meanings(), 1, keys)
    [beach] = lab.sql(
        "SELECT entity_key, encode(uuid_send(entity_id), 'hex') FROM entities "
        "WHERE machine_name = 'beach' AND project_id = %s",
        lab.project,
    )
    [(image_id,)] = lab.sql(
        "SELECT encode(uuid_send(image_id), 'hex') FROM photos WHERE photo_key = %s", photos[0]
    )

    async def make(_session: Any, op_id: str) -> Any:
        return lambda _seen: [
            member_removed(beach[0], photo_key=photos[0], photo_id=image_id, op_id=op_id)
        ]

    done = asyncio.run(
        human.run_gallery_one(
            lab.project,
            kind='keyword_tag',
            params={},
            subjects=human.GallerySubjects(photo_keys=(photos[0],), entity_keys=(beach[0],)),
            build_for=make,
        )
    )
    assert done.status == 'written'
    assert ('beach', photos[0]) not in lab.members()
    lab.build(_two_meanings(), 2, keys)  # a new revision: every photo is computed again
    assert ('beach', photos[0]) in lab.edges()  # the machine edge is there
    assert ('beach', photos[0]) not in lab.members()  # the removal still wins
    assert ('beach', photos[1]) in lab.members()


def _group_world(lab: Lab) -> tuple[dict[int, int], int, int]:
    """Two events of 20 photos with the same mean. In the first 12 photos match alone, in the second 6."""
    vectors: dict[int, np.ndarray | None] = {}
    for n in range(12):
        vectors[n] = lab.axis(0)
    for n in range(12, 20):
        vectors[n] = lab.axis(0, tilt=0.3)  # cosine 0.3 to beach: below the photo limit
    for n in range(20, 26):
        vectors[n] = lab.axis(0)
    for n in range(26, 40):
        vectors[n] = lab.axis(0, tilt=0.3)
    photos = lab.photos(vectors)
    return (
        photos,
        lab.event([photos[n] for n in range(20)]),
        lab.event([photos[n] for n in range(20, 40)]),
    )


def test_group_mode_needs_a_high_mean_and_the_share_of_photos_that_match_alone(lab: Lab) -> None:
    photos, twelve, _six = _group_world(lab)
    lab.build(
        _body(_entry('hiking', 0, mode='group', kind='event_kind')), 1, sorted(photos.values())
    )
    rows = lab.sql(
        'SELECT entity_key, score, share FROM event_meanings WHERE project_id = %s', lab.project
    )
    assert [r[0] for r in rows] == [twelve]  # 12 of 20 alone is 0.6 >= 0.5; 6 of 20 is 0.3
    assert rows[0][2] == pytest.approx(0.6)
    assert rows[0][1] > GROUP_LIMIT


def test_an_event_made_after_its_photos_were_matched_is_judged_from_the_events_queue(
    lab: Lab,
) -> None:
    body = _body(_entry('hiking', 0, mode='group', kind='event_kind'))
    photos = lab.photos({n: lab.axis(0) for n in range(20)})
    keys = sorted(photos.values())
    lab.build(body, 1, keys)  # every photo is matched and closed before any event exists
    event = lab.event(keys)
    count = 'SELECT count(*) FROM event_meanings WHERE project_id = %s'
    assert lab.sql(count, lab.project) == [(0,)]
    assert lab.judge_waiting(body, 1) == 0  # nothing queued: nothing judged

    lab.open_event_work([keys[0]])
    assert lab.judge_waiting(body, 1) == 1
    rows = lab.sql('SELECT entity_key FROM event_meanings WHERE project_id = %s', lab.project)
    assert rows == [(event,)]
    state = "SELECT state FROM analysis_ledger WHERE kind = 'event_meanings' AND project_id = %s"
    assert lab.sql(state, lab.project) == [('done',)]
    assert lab.judge_waiting(body, 1) == 0  # the closed row is not judged again


def test_an_event_of_fewer_than_five_photos_is_not_judged(lab: Lab) -> None:
    photos = lab.photos({n: lab.axis(0) for n in range(4)})
    lab.event(list(photos.values()))
    lab.build(
        _body(_entry('hiking', 0, mode='group', kind='event_kind')), 1, sorted(photos.values())
    )
    assert lab.sql('SELECT count(*) FROM event_meanings WHERE project_id = %s', lab.project) == [
        (0,)
    ]


def test_the_detail_answers_list_the_meanings_and_are_empty_while_meanings_are_off(
    lab: Lab,
) -> None:
    photos, twelve, _six = _group_world(lab)
    body = _body(_entry('hiking', 0, mode='group', kind='event_kind'))
    lab.build(body, 1, sorted(photos.values()))

    async def save_and_read() -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        with lab.w.bound():
            async with async_session_factory()() as session, project_tx(session, lab.project):
                model = (await status.current(session, lab.project, None)).model
            assert model is not None
            on = body.model_dump(mode='json')
            on['meanings'][0]['thresholds'] = {model: {'photo': PHOTO_LIMIT, 'group': GROUP_LIMIT}}
            doc = await research_kinds.save_document(
                document.KIND, document.DOCUMENT, on, expected_revision=None
            )
            async with async_session_factory()() as session:
                event_on = await answers.of_event(session, lab.project, twelve)
                memory_on = await answers.of_photos(
                    session, lab.project, [photos[n] for n in range(12)]
                )
            await research_kinds.delete_document(
                document.KIND, document.DOCUMENT, expected_revision=doc.revision
            )
            async with async_session_factory()() as session:
                event_off = await answers.of_event(session, lab.project, twelve)
                memory_off = await answers.of_photos(session, lab.project, [photos[0]])
            return event_on, memory_on, event_off, memory_off

    event_on, memory_on, event_off, memory_off = asyncio.run(save_and_read())
    assert [(m.name, m.label, m.kind) for m in event_on] == [('hiking', 'Hiking', 'event_kind')]
    assert event_on[0].share == pytest.approx(0.6)
    # a memory lists what its photos match: the hiking meaning has a photo edge too, with no share
    assert [(m.name, m.share) for m in memory_on] == [('hiking', None)]
    assert event_off == []
    assert memory_off == []


@pytest.mark.asyncio
async def test_a_second_build_is_refused_while_one_is_queued_or_running(
    pg: Any, job_env: Any, producer: Any, wakes: Any, bound_async_engine: Any
) -> None:
    from fixtures.job_rows import make_project

    project = make_project(pg)
    async with async_session_factory()() as session:
        first = await start_job(session, build.JOB_KIND, project, params={}, requested_by='test')
    with pytest.raises(RequestRejectedError) as busy:
        async with async_session_factory()() as session:
            await start_job(session, build.JOB_KIND, project, params={}, requested_by='test')
    assert busy.value.status_code == 409
    assert busy.value.detail['error'] == 'job_busy'
    assert busy.value.detail['active_job_id'] == str(first.job.id)


def test_a_photo_between_the_keep_out_limit_and_the_photo_threshold_is_kept_out_but_not_listed(
    lab: Lab,
) -> None:
    body = _body(_entry('screenshot', 0, kind='utility'), _entry('beach', 1))
    photos = lab.photos(
        {
            0: lab.axis(0),  # 1.0: a listed screenshot
            1: lab.axis(0, tilt=0.4),  # between the keep-out limit (0.3) and the threshold (0.5)
            2: lab.axis(0, tilt=0.2),  # below the keep-out limit
            3: lab.axis(1),  # a beach photo
        }
    )
    lab.build(body, 1, sorted(photos.values()))
    assert lab.members() == {('screenshot', photos[0]), ('beach', photos[3])}
    assert lab.kept_out() == {('screenshot', photos[1])}
    assert lab.eligible() == {photos[2], photos[3]}

    lab.keep_out = 0.45  # a later document puts the limit above the photo's score
    lab.build(body, 2, sorted(photos.values()))
    assert lab.kept_out() == set()
    assert lab.eligible() == {photos[1], photos[2], photos[3]}
    assert lab.members() == {('screenshot', photos[0]), ('beach', photos[3])}


def test_a_keep_out_row_of_a_meaning_the_document_dropped_keeps_nothing_out(lab: Lab) -> None:
    photos = lab.photos({0: lab.axis(0, tilt=0.4), 1: lab.axis(1)})
    lab.build(
        _body(_entry('screenshot', 0, kind='utility'), _entry('beach', 1)),
        1,
        sorted(photos.values()),
    )
    assert lab.eligible() == {photos[1]}
    lab.build(_body(_entry('beach', 1), _entry('snow', 2)), 2, [photos[1]])
    assert lab.kept_out() == {('screenshot', photos[0])}  # the photo was not rebuilt
    assert lab.eligible() == {photos[0], photos[1]}  # its meaning is no longer active


def _earlier_copy() -> dict[str, Any]:
    """The shipped set as an earlier release saved it: fireworks has no numbers of its own."""
    body = template.shipped().model_dump(mode='json')
    next(m for m in body['meanings'] if m['name'] == 'fireworks')['thresholds'] = {}
    return body


def _in_project(lab: Lab, work: Any) -> Any:
    async def go() -> Any:
        with lab.w.bound():
            return await work()

    return asyncio.run(go())


def test_an_unedited_copy_without_the_new_rows_is_refreshed_once_and_its_digest_holds(
    lab: Lab,
) -> None:
    async def work() -> tuple[bool, bool, Any]:
        await research_kinds.save_document(
            document.KIND,
            document.DOCUMENT,
            _earlier_copy(),
            expected_revision=None,
            description=template.COPY_DESCRIPTION,
        )
        first = await template.refresh_unedited(SHIPPED_MODEL)
        second = await template.refresh_unedited(SHIPPED_MODEL)
        return first, second, await research_kinds.get_document(document.KIND, document.DOCUMENT)

    first, second, doc = _in_project(lab, work)
    assert (first, second) == (True, False)
    assert doc.revision == 2
    fireworks = next(m for m in doc.body['meanings'] if m['name'] == 'fireworks')
    assert set(fireworks['thresholds']) == {SHIPPED_MODEL, 'mobileclip2_s2@2'}
    # the digest of the body as the database returns it is the one the description names
    assert doc.description == template.copy_description(doc.body)


def test_a_person_s_edit_that_keeps_the_stamped_description_is_never_refreshed(lab: Lab) -> None:
    earlier = _earlier_copy()
    edited = _earlier_copy()
    edited['meanings'][0]['phrases'][0] = 'a photo a person wrote'

    async def work() -> tuple[bool, Any]:
        await research_kinds.save_document(
            document.KIND,
            document.DOCUMENT,
            earlier,
            expected_revision=None,
            description=template.copy_description(earlier),
        )
        await research_kinds.save_document(
            document.KIND,
            document.DOCUMENT,
            edited,
            expected_revision=1,
            description=template.copy_description(earlier),
        )
        refreshed = await template.refresh_unedited(SHIPPED_MODEL)
        return refreshed, await research_kinds.get_document(document.KIND, document.DOCUMENT)

    refreshed, doc = _in_project(lab, work)
    assert refreshed is False
    assert doc.revision == 2
    assert doc.body['meanings'][0]['phrases'][0] == 'a photo a person wrote'


def test_a_new_revision_moves_the_analyser_and_every_photo_is_closed_again_once(lab: Lab) -> None:
    photos = _library(lab)
    keys = sorted(photos.values())
    older = _two_meanings()
    newer = _body(_entry('beach', 0), _entry('snow', 1), _entry('rain', 2))
    lab.build(older, 1, keys)
    (first,) = {r[0] for r in lab.sql(*_LEDGER_ANALYSERS, lab.project)}
    lab.build(newer, 2, keys)
    (second,) = {r[0] for r in lab.sql(*_LEDGER_ANALYSERS, lab.project)}
    assert second != first  # one analyser, so every photo with a vector was scored again
    again = lab.build(newer, 2, keys)
    assert (again.inserted, again.updated, again.removed) == (
        0,
        0,
        0,
    )  # the second build saves nothing


_LEDGER_ANALYSERS = (
    "SELECT DISTINCT analyser_id FROM analysis_ledger WHERE kind = 'meanings' AND project_id = %s",
)
