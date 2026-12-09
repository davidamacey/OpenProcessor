"""The re-run selectors and writers on a real record (slice S8d).

Four items on two photos, their region state and boxes set in the tables the selectors read (the
state tables are derived, so a test may write them to arrange a case). Each selector of
``rerun_reads.cohort_where`` answers the set it names; the lock clauses are each proven by a test
that fails when the clause goes (named in its docstring). Pending the wave run (PostgreSQL 18).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
import test_ingest_record as ingest
import test_rerun_restores_state as restores

from src.config.region_rejection import REJECT_REASON_HUMAN
from src.config.region_state import RegionStatus
from src.db.queries.item_filter import FilterSql
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.rerun_reads import NONE_BUCKET, RegionCohort, cohort_keys_page, cohort_where
from src.db.repos.rerun_writes import repropose_rejected_boxes
from src.db.repos.results import ResultWrite
from src.db.session import async_session_factory, project_tx
from src.services.curation.ingest_index import commit_group
from src.services.curation.open_vocab_run import plan_open_vocab_image
from src.services.curation.reprocess_vlm import apply_vlm, keys_where, plan_vlm
from src.services.curation.vlm_rows import opinion_row
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.detection.open_vocab_set import decode_open_vocab_set
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.detection.segmenter_http import SegmentPrompt


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

world = ingest.world
BASE = FilterSql('', {})
DETECTED = RegionStatus.DETECTED


class Arranged:
    """Items a1, a2 (photo A) and b1, b2 (photo B) with the keys the tables know them by."""

    def __init__(self, world: Any, pg_env: Any, keys: dict[str, int]) -> None:
        self.world, self.pg_env, self.k = world, pg_env, keys
        self.project = world.record.id

    def conn(self) -> Any:
        return psycopg.connect(self.pg_env.conninfo('super'), autocommit=True)

    def names(self, keys: list[int]) -> set[str]:
        by_key = {v: k for k, v in self.k.items()}
        return {by_key[k] for k in keys}

    def select(self, cohort: RegionCohort, *, include_locked: bool = False) -> set[str]:
        where = cohort_where(cohort, BASE, include_locked=include_locked)

        async def run() -> list[int]:
            async with async_session_factory()() as session, project_tx(session, self.project):
                return await cohort_keys_page(session, self.project, where, after=0, limit=100)

        return self.names(asyncio.run(run()))


@pytest.fixture
def arranged(world: Any, pg_env: Any) -> Arranged:
    keys: dict[str, int] = {}
    restores._registry(pg_env, world.record.id)
    for tag, seed in (('a', 'selectors-a'), ('b', 'selectors-b')):
        [stored] = asyncio.run(
            commit_group(ingest._service(), [ingest._prepared(seed, world.dims)])
        )
        assert stored.result.status == 'success', stored.result
        state = restores._state(pg_env, world.record.id)
        for n, crop in enumerate(stored.crop_ids, start=1):
            keys[f'{tag}{n}'] = state[crop]['key']
    a = Arranged(world, pg_env, keys)
    project = world.record.id
    with a.conn() as conn:

        def analyser(name: str, version: str) -> int:
            conn.execute(
                'INSERT INTO analysers (kind, name, version, config_sha256) VALUES '
                "('region_stage', %s, %s, repeat(%s, 64)) ON CONFLICT DO NOTHING",
                (name, version, name[-1]),
            )
            return conn.execute(
                "SELECT analyser_id FROM analysers WHERE kind = 'region_stage' AND name = %s "
                'AND version = %s',
                (name, version),
            ).fetchone()[0]

        def result(tag: str, analyser_id: int, chain: list[str]) -> None:
            conn.execute(
                'INSERT INTO item_region_results (item_key, project_id, analyser_id, status, '
                'detector_chain) VALUES (%s, %s, %s, %s, %s)',
                (keys[tag], project, analyser_id, 'detected', chain),
            )

        def box(tag: str, box_id: str, detector: str | None, reason: str | None, n: int) -> None:
            conn.execute(
                'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, detector, '
                'rejection_reason, ordinal) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)',
                (project, keys[tag], box_id, [0.1, 0.1, 0.2, 0.2], 'rejected', detector, reason, n),
            )

        for tag, status in (('a1', 'detected'), ('a2', 'detected'), ('b1', 'verify_rejected')):
            conn.execute(
                'UPDATE item_state SET region_status = %s WHERE item_key = %s', (status, keys[tag])
            )
        p1, p2 = analyser('profile_p1', '1'), analyser('profile_p2', '1')
        result('a1', p1, ['x'])
        result('a2', p2, [])
        box('a1', 'a1-1', 'd1', 'weak', 0)
        box('a2', 'a2-1', 'd1', None, 0)
        box('a2', 'a2-2', 'd2', 'weak', 1)
        box('b1', 'b1-1', None, None, 0)
    return a


def test_a_status_selects_the_items_in_it_and_none_selects_the_unseeded(arranged: Arranged) -> None:
    target = RegionStatus.PENDING_DETECTION
    assert arranged.select(RegionCohort(DETECTED, target)) == {'a1', 'a2'}
    assert arranged.select(RegionCohort(RegionStatus.VERIFY_REJECTED, target)) == {'b1'}
    assert arranged.select(RegionCohort(None, target)) == {'b2'}


def test_a_detector_and_a_reason_must_sit_on_one_box(arranged: Arranged) -> None:
    both = RegionCohort(
        DETECTED, RegionStatus.PENDING_DETECTION, detectors=('d1',), reasons=('weak',)
    )
    assert arranged.select(both) == {'a1'}, 'a2 has d1 and weak, on two different boxes'
    only = RegionCohort(DETECTED, RegionStatus.PENDING_DETECTION, detectors=('d1',))
    assert arranged.select(only) == {'a1', 'a2'}


def test_the_none_bucket_selects_a_box_with_no_detector_and_an_item_with_no_box(
    arranged: Arranged,
) -> None:
    target = RegionStatus.PENDING_DETECTION
    assert arranged.select(
        RegionCohort(RegionStatus.VERIFY_REJECTED, target, detectors=(NONE_BUCKET,))
    ) == {'b1'}
    assert arranged.select(RegionCohort(None, target, detectors=(NONE_BUCKET,))) == {'b2'}


def test_a_re_verify_selects_only_items_that_still_have_a_box(arranged: Arranged) -> None:
    assert arranged.select(RegionCohort(None, RegionStatus.PENDING_VERIFICATION)) == set()
    assert arranged.select(RegionCohort(None, RegionStatus.PENDING_DETECTION)) == {'b2'}


def test_missing_provenance_selects_an_item_with_an_empty_detector_chain(
    arranged: Arranged,
) -> None:
    cohort = RegionCohort(DETECTED, RegionStatus.PENDING_DETECTION, missing_provenance=True)
    assert arranged.select(cohort) == {'a2'}


def test_a_profile_selector_reads_the_profile_and_revision_the_result_names(
    arranged: Arranged,
) -> None:
    target = RegionStatus.PENDING_DETECTION
    assert arranged.select(RegionCohort(DETECTED, target, profile_not='profile_p1')) == {'a2'}
    below = RegionCohort(DETECTED, target, profile_revision_below=2)
    assert arranged.select(below) == {'a1', 'a2'}, 'both results name revision 1'
    stale_of_p1 = RegionCohort(DETECTED, target, profile_not='profile_p1', profile_revision_below=1)
    assert arranged.select(stale_of_p1) == {'a2'}, 'p1 is at revision 1: not below it'


def test_unseeded_items_are_limited_to_the_parent_classes(arranged: Arranged) -> None:
    target = RegionStatus.PENDING_DETECTION
    with arranged.conn() as conn:
        conn.execute('UPDATE item_state SET class_id = 0 WHERE item_key = %s', (arranged.k['b2'],))
    assert arranged.select(RegionCohort(None, target, parent_classes=('car',))) == {'b2'}
    assert arranged.select(RegionCohort(None, target, parent_classes=('truck',))) == set()


def test_a_region_set_a_person_validated_is_left_out_unless_the_dry_run_counts_it(
    arranged: Arranged,
) -> None:
    """The lock clause: with ``NOT {REGION_SET_LOCKED}`` removed from ``cohort_where`` the first
    assertion fails."""
    with arranged.conn() as conn:
        conn.execute(
            "UPDATE item_state SET region_validated = true, region_verifier = 'human' "
            'WHERE item_key = %s',
            (arranged.k['a2'],),
        )
    cohort = RegionCohort(DETECTED, RegionStatus.PENDING_DETECTION)
    assert arranged.select(cohort) == {'a1'}
    assert arranged.select(cohort, include_locked=True) == {'a1', 'a2'}


def test_a_re_verify_turns_back_machine_boxes_and_keeps_a_persons_rejection_and_box(
    arranged: Arranged,
) -> None:
    """The lock clause: with ``source IS DISTINCT FROM 'human'`` or the reason test removed from
    ``_REPROPOSE`` a person's box or rejection is proposed again and this fails."""
    keys = arranged.k
    with arranged.conn() as conn:
        analyser = conn.execute(
            "SELECT analyser_id FROM analysers WHERE name = 'profile_p1'"
        ).fetchone()[0]
        for n, (tag, source, reason) in enumerate(
            (('a1', None, 'weak'), ('a1', 'human', 'weak'), ('a2', None, REJECT_REASON_HUMAN))
        ):
            conn.execute(
                'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, '
                "bbox, state, source, rejection_reason) VALUES (%s, %s, %s, %s, 1, %s, 'rejected', "
                '%s, %s)',
                (
                    arranged.project,
                    keys[tag],
                    f'rb{n}',
                    analyser,
                    [0.1, 0.1, 0.2, 0.2],
                    source,
                    reason,
                ),
            )

    async def run() -> list[int]:
        async with async_session_factory()() as session, project_tx(session, arranged.project):
            return await repropose_rejected_boxes(session, [keys['a1'], keys['a2'], keys['b1']])

    assert arranged.names(asyncio.run(run())) == {'a1'}
    with arranged.conn() as conn:
        states = dict(conn.execute('SELECT box_id, state FROM region_boxes').fetchall())
    assert states == {'rb0': 'proposed', 'rb1': 'rejected', 'rb2': 'rejected'}


def _crop_of(arranged: Arranged, tag: str) -> str:
    with arranged.conn() as conn:
        (crop,) = conn.execute(
            "SELECT replace(crop_id::text, '-', '') FROM items WHERE item_key = %s",
            (arranged.k[tag],),
        ).fetchone()
    return crop


def _vlm_answer(arranged: Arranged, tags: list[str]) -> None:
    keys = [arranged.k[t] for t in tags]

    async def write() -> None:
        async with async_session_factory()() as session, project_tx(session, arranged.project):
            analyser = await get_or_create_analyser(
                session, kind='vlm', name='m', version='1', params={}
            )
            rows = [
                {
                    'item_key': k,
                    'analyser_id': analyser,
                    **opinion_row(
                        outcome='matched', class_name='car', class_id_hint=0, raw_label='car'
                    ),
                }
                for k in keys
            ]
            await apply(
                session,
                arranged.project,
                results=[ResultWrite('class_opinions', rows)],
                item_keys=keys,
                context=await fold_context(session, arranged.project),
            )

    asyncio.run(write())


def _opinions(arranged: Arranged) -> set[str]:
    with arranged.conn() as conn:
        rows = conn.execute("SELECT item_key FROM class_opinions WHERE source = 'vlm'").fetchall()
    return arranged.names([r[0] for r in rows])


def test_the_vlm_scope_clears_the_answer_of_an_unlocked_item_and_never_a_holdout_item(
    arranged: Arranged,
) -> None:
    """The lock clause: with ``NOT {CLASS_LOCKED}`` removed from ``rerun_reads._VLM_ELIGIBLE`` the
    holdout item's answer is cleared too and this fails."""
    _vlm_answer(arranged, ['a1', 'a2'])
    with arranged.conn() as conn:
        conn.execute(
            'UPDATE item_state SET holdout = true WHERE item_key = %s', (arranged.k['a2'],)
        )
    where = keys_where([arranged.k['a1'], arranged.k['a2'], arranged.k['b1']])

    plan = asyncio.run(plan_vlm(where))
    cleared = asyncio.run(apply_vlm(where))

    assert (plan.selected, plan.locked_skipped, plan.detail['eligible']) == (3, 1, 1)
    assert cleared == 1
    assert _opinions(arranged) == {'a2'}


SET = decode_open_vocab_set('street', {'targets': [{'prompt': 'cone', 'class_name': 'cone'}]})


def test_an_open_vocabulary_plan_reads_a_persons_item_as_locked_and_never_overrides_it(
    arranged: Arranged,
) -> None:
    """The lock clause: with ``ITEM_LOCKED`` taken out of ``rerun_reads._ITEMS_OF_PHOTO`` the labelled
    item is not counted locked and this fails. The segmenter finds a box on the labelled item and a
    new one elsewhere on the photo; only the new one is kept."""
    labelled = _crop_of(arranged, 'a1')
    restores._label(labelled)
    with arranged.conn() as conn:
        (photo_key,) = conn.execute(
            'SELECT photo_key FROM items WHERE item_key = %s', (arranged.k['a1'],)
        ).fetchone()
        (box,) = conn.execute(
            'SELECT bbox FROM item_state WHERE item_key = %s', (arranged.k['a1'],)
        ).fetchone()
    on_it = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    elsewhere = (0.6, 0.6, 0.9, 0.9)

    async def segment(
        _jpeg: bytes, prompts: Sequence[SegmentPrompt], *, return_masks: bool
    ) -> list[list[RegionCandidate]]:
        return [
            [
                RegionCandidate(bbox_norm=on_it, score=0.9, source='sam3'),
                RegionCandidate(bbox_norm=elsewhere, score=0.8, source='sam3'),
            ]
            for _ in prompts
        ]

    async def plan() -> Any:
        return await plan_open_vocab_image(
            photo_key, b'', SET, SET.enabled_targets, segment=segment
        )

    planned = asyncio.run(plan())

    assert planned.locked_untouched == 1
    assert [h.candidate.bbox_norm for h in planned.selection.kept] == [elsewhere]
    assert _crop_of(arranged, 'a1') in planned.existing_ids
