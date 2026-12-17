"""Plans and answers of the statements of the assist loop's review queues (pending the wave run: needs
PostgreSQL 18; card F14).

The world is one project of 20,000 items beside a neighbour of the same shape, analysed, the planner on
its defaults. One loop run holds four propagated nodes (each the label operation of 3,000 items through
``class_opinions.op_id``), 2,000 sampled items the VLM answered, 500 decisions already made and 400
items a person owns. Pass rule: the labels of a run are read from its nodes through ``ix_class_opinions_op``
and its proposals through an index that leads with the run (the primary key or ``ix_assist_loop_proposals_request``),
never by a scan of ``class_opinions`` or ``assist_loop_proposals``;
the decided labels are an anti-join on the unique key of the reviews; the item state is read by its key.

Besides the plans, the cases that need real rows: the seeded hash is stable and puts about 5 percent of the
labels in the random share, the blind sample is the first labels by the seeded hash and does not move when
one is decided, a decided or a person-owned label leaves the queues, one insert writes a batch and a second
insert of the same decisions writes nothing, and the sums cap a decision at two minutes and fall back to the
serve-to-decision time.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import uuid
from typing import Any

import psycopg
import pytest
from _plan_seed import analyse, library
from _research_seed import make_project
from _site_plan import assert_plan, run
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import assist_loop_record as rows, assist_loop_reviews as reviews
from src.domain import assist_loop_review as rules
from src.domain.assist_loop_metrics import ACTIVE_CAP_MS


pytestmark = pytest.mark.db

ITEMS = 20_000
NODES = 4
PER_NODE = 3_000
DIRECT = 2_000
DECIDED = 500
OWNED = 400
SEED = 42
RUN = uuid.UUID(int=0x5EED)
TABLES = (
    'items', 'item_state', 'class_opinions', 'assist_loop_nodes', 'assist_loop_proposals',
    'assist_loop_reviews',
)  # fmt: skip


def _world(conn: Any, project: uuid.UUID, run: uuid.UUID) -> list[str]:
    """Items, one run and its labels; the wire ids of the items in item-key order."""
    library(conn, project, ITEMS)
    conn.execute(
        'INSERT INTO assist_loop_runs (id, project_id, job_id, request, strategy, seed, pinned, created_by) '
        "VALUES (%s, %s, gen_random_uuid(), '{}', 'cluster_sampled', %s, '{}', 'test')",
        (run, project, SEED),
    )
    conn.execute(
        "INSERT INTO assist_loop_iterations (run_id, ordinal, status) VALUES (%s, 1, 'open')",
        (run,),
    )
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT item_key FROM items WHERE project_id = %s ORDER BY item_key', (project,)
        ).fetchall()
    ]
    ops = [uuid.uuid4() for _ in range(NODES)]
    conn.execute(
        'INSERT INTO assist_loop_nodes (run_id, path, iteration, parent_path, level, member_count, '
        'eligible_count, membership_digest, snapshot_storage_key, step, decision, class_name, answered, '
        "agree, label_op_id, items_propagated) SELECT %s, 'r' || n, 1, NULL, 0, %s, %s, 'd', 'k', 'done', "
        "'pass', CASE WHEN n %% 2 = 0 THEN 'car' ELSE 'truck' END, 40, 40 - n, op, %s "
        'FROM unnest(%s::uuid[]) WITH ORDINALITY AS t(op, n)',
        (run, PER_NODE, PER_NODE, PER_NODE, ops),
    )
    conn.execute(
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('classifier', "
        "'assist_propagate', '1', 'plan-seed') ON CONFLICT DO NOTHING"
    )
    analyser = conn.execute(
        "SELECT analyser_id FROM analysers WHERE name = 'assist_propagate' AND config_sha256 = 'plan-seed'"
    ).fetchone()
    assert analyser is not None
    for n, op in enumerate(ops):
        part = keys[n * PER_NODE : (n + 1) * PER_NODE]
        conn.execute(
            'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, class_name, outcome, '
            "op_id) SELECT k, %s, 'assist_propagated', %s, 'car', 'matched', %s FROM unnest(%s::bigint[]) k",
            (project, analyser[0], op, part),
        )
    direct = keys[NODES * PER_NODE : NODES * PER_NODE + DIRECT]
    wire = dict(
        conn.execute(
            'SELECT item_key, replace(crop_id::text, %s, %s) FROM items WHERE project_id = %s',
            ('-', '', project),
        ).fetchall()
    )
    conn.execute(
        'INSERT INTO assist_loop_proposals (run_id, item_id, role, proposer_kind, proposer_ref, '
        "request_id, outcome, class_name) SELECT %s, h, 'primary', 'vlm', 'x', gen_random_uuid(), "
        "'answered', 'bus' FROM unnest(%s::text[]) h",
        (run, [wire[k] for k in direct]),
    )
    labelled = [wire[k] for k in keys[: NODES * PER_NODE + DIRECT]]
    conn.execute(
        'INSERT INTO assist_loop_reviews (run_id, item_id, queue, machine_source, machine_class_name, '
        "shown_class_name, decision, served_at, reviewer) SELECT %s, h, 'verify', 'propagated', 'car', 'car', "
        "'skip', now(), 'api' FROM unnest(%s::text[]) h",
        (run, labelled[:DECIDED]),
    )
    conn.execute(
        "UPDATE item_state SET class_source = 'human_batch' WHERE item_key = ANY(%s::bigint[])",
        (keys[DECIDED : DECIDED + OWNED],),
    )
    return labelled


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = make_project(conn, f'rv-{uuid.uuid4().hex[:6]}')
    other = make_project(conn, f'rvo-{uuid.uuid4().hex[:6]}')
    conn.execute('SET session_replication_role = replica')
    labelled = _world(conn, project, RUN)
    _world(conn, other, uuid.uuid4())
    conn.execute('RESET session_replication_role')
    analyse(conn, *TABLES)
    return {'project': str(project), 'labelled': labelled}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def world(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project']), handle['labelled']


def _verify(s: Any, project: uuid.UUID, **kw: Any) -> Any:
    args = {
        'flag_salt': rules.flag_salt(SEED),
        'order_salt': rules.order_salt(SEED, 'verify'),
        'blind_salt': rules.order_salt(SEED, 'blind_audit'),
        'sample': 60,
        'cut': rules.RANDOM_CUT,
        'limit': 50,
        'random_limit': 50,
        'after_priority': None,
        'after_random': None,
        **kw,
    }
    return rows.verify_rows(s, RUN, project, **args)


def _blind(s: Any, project: uuid.UUID, **kw: Any) -> Any:
    args = {
        'salt': rules.order_salt(SEED, 'blind_audit'),
        'sample': 60,
        'limit': 20,
        'after': None,
        **kw,
    }
    return rows.blind_rows(s, RUN, project, **args)


def _plan_of(plans: list[str]) -> str:
    assert len(plans) == 1, f'one statement expected, got {len(plans)}'
    return plans[0]


# ------------------------------------------------------------------------------------ plans


def test_a_verify_page_is_one_statement_reading_the_labels_through_their_keys(world) -> None:
    conn, project, _labelled = world
    _found, plans = run(conn, project, lambda s: _verify(s, project), sync=True)
    plan = _plan_of(plans)
    # The proposals of a run are an equality on ``run_id``, the leading column of both the primary key
    # (run_id, item_id, role) and ix_assist_loop_proposals_request (run_id, request_id); either bounds the read
    # to the run (PostgreSQL docs, "Multicolumn Indexes"), and the planner takes the narrower one by cost.
    assert_plan(
        plan,
        (
            'ix_class_opinions_op',
            'pk_assist_loop_proposals|assist_loop_proposals_pkey|ix_assist_loop_proposals_request',
        ),
        never_scanned=('class_opinions', 'assist_loop_proposals'),
    )
    assert 'Seq Scan on item_state' not in plan, plan


def test_the_blind_sample_page_reads_the_labels_the_same_way(world) -> None:
    conn, project, _labelled = world
    _found, plans = run(conn, project, lambda s: _blind(s, project), sync=True)
    assert_plan(_plan_of(plans), ('ix_class_opinions_op',), never_scanned=('class_opinions',))


def test_the_facts_of_given_items_are_read_by_the_crop_key_not_by_a_scan(world) -> None:
    conn, project, labelled = world
    ids = [uuid.UUID(h) for h in labelled[1000:1010]]
    found, plans = run(conn, project, lambda s: rows.machine_facts(s, RUN, project, ids), sync=True)
    assert set(found) == set(labelled[1000:1010])
    assert_plan(_plan_of(plans), ('uq_items_crop_id',), never_scanned=('items',))


def test_the_count_and_the_queue_sizes_read_the_labels_through_the_same_indexes(world) -> None:
    conn, project, _labelled = world
    count, plans_a = run(conn, project, lambda s: rows.machine_count(s, RUN, project), sync=True)
    sizes, plans_b = run(
        conn,
        project,
        lambda s: rows.pending_sizes(
            s,
            RUN,
            project,
            flag_salt=rules.flag_salt(SEED),
            blind_salt=rules.order_salt(SEED, 'blind_audit'),
            sample=60,
        ),
        sync=True,
    )
    assert count == NODES * PER_NODE + DIRECT
    left = NODES * PER_NODE + DIRECT - DECIDED - OWNED
    assert left - 60 <= sizes[0] <= left, (
        'decided and owned, and the unseen audit sample, leave verify'
    )
    assert 0 < sizes[1] <= 60
    for plan in (_plan_of(plans_a), _plan_of(plans_b)):
        assert_plan(plan, ('ix_class_opinions_op',), never_scanned=('class_opinions',))


def test_the_decisions_of_given_items_are_read_by_the_unique_key(world) -> None:
    conn, project, labelled = world
    found, plans = run(conn, project, lambda s: reviews.stored(s, RUN, labelled[:20]), sync=True)
    assert len(found) == 20
    assert_plan(
        _plan_of(plans),
        ('uq_assist_loop_reviews_item_queue',),
        never_scanned=('assist_loop_reviews',),
    )


def test_the_metric_sums_are_one_statement_over_the_runs_reviews(world) -> None:
    conn, project, _labelled = world
    sums, plans = run(
        conn, project, lambda s: reviews.metric_sums(s, RUN, cap_ms=ACTIVE_CAP_MS), sync=True
    )
    assert sums.reviewed_items == DECIDED
    assert_plan(
        _plan_of(plans),
        ('uq_assist_loop_reviews_item_queue',),
        never_scanned=('assist_loop_reviews',),
    )


def test_a_batch_is_one_insert_on_the_unique_constraint(world) -> None:
    conn, project, labelled = world
    batch = [_new(i) for i in labelled[1000:1003]]
    done, plans = run(
        conn,
        project,
        lambda s: reviews.insert_reviews(s, RUN, batch, reviewer='api', reviewer_user_key=None),
        sync=True,
    )
    assert len(done) == 3
    assert len(plans) == 1


# ------------------------------------------------------------------------------- the answers


def _new(item: str, **kw: Any) -> reviews.NewReview:
    base = {
        'item_id': item,
        'queue': 'verify',
        'machine_source': 'propagated',
        'machine_class_name': 'car',
        'shown_class_name': 'car',
        'decision': 'accept',
        'human_class_name': 'car',
        'served_at': dt.datetime.now(dt.UTC) - dt.timedelta(seconds=30),
        'active_ms': 3000,
        'label_op_id': None,
    }
    return reviews.NewReview(**{**base, **kw})


def _bucket(item: str) -> int:
    """The seeded 16-bit bucket of an item id, computed outside the database."""
    digest = hashlib.md5(f'{rules.flag_salt(SEED)}{item}'.encode()).hexdigest()  # nosec B324 - a seeded bucket, not security
    return int(digest[:4], 16)


def test_the_random_share_is_the_seeded_five_percent_and_matches_the_python_hash(world) -> None:
    conn, project, _labelled = world
    # every pending label: a page cut short on the priority side would inflate the random share
    (priority, random), _ = run(
        conn, project, lambda s: _verify(s, project, limit=20_000, random_limit=20_000), sync=True
    )
    assert random
    assert priority
    assert all(_bucket(r.item_id) < rules.RANDOM_CUT for r in random)
    assert all(_bucket(r.item_id) >= rules.RANDOM_CUT for r in priority)
    total = len(priority) + len(random)
    assert abs(len(random) / total - 0.05) < 0.02, (len(random), total)
    assert [r.sort_key for r in random] == sorted(r.sort_key for r in random)


def test_the_verify_order_is_stable_and_serves_a_class_as_one_group_largest_node_first(
    world,
) -> None:
    conn, project, _labelled = world

    def twice(s: Any) -> Any:
        return _verify(s, project, limit=20_000)[0], _verify(s, project, limit=20_000)[0]

    (first, again), _ = run(conn, project, twice, sync=True)
    assert [r.item_id for r in first] == [r.item_id for r in again]
    classes = [r.machine_class for r in first]
    assert len(set(classes)) == len(
        [1 for i, c in enumerate(classes) if i == 0 or c != classes[i - 1]]
    ), 'each class is one run of the page'
    for a, b in itertools.pairwise(first):
        if a.machine_class == b.machine_class:
            assert (-a.node_size, a.agreement) <= (-b.node_size, b.agreement)


def test_a_decided_or_person_owned_label_is_in_no_queue(world) -> None:
    conn, project, labelled = world

    def both(s: Any) -> Any:
        sample = {r.item_id for r in _blind(s, project, limit=200)}
        return sample, _verify(s, project, limit=20_000, random_limit=20_000)

    (sample, (priority, random)), _ = run(conn, project, both, sync=True)
    served = {r.item_id for r in (*priority, *random)}
    assert not served & set(labelled[:DECIDED]), 'decided in the verify queue'
    # the unanswered blind sample is held out of verify until it is answered (its own test)
    assert len(served) == NODES * PER_NODE + DIRECT - DECIDED - OWNED - len(sample)


def test_the_keyset_resumes_after_the_last_row_without_a_gap_or_a_repeat(world) -> None:
    conn, project, _labelled = world

    def both(s: Any) -> Any:
        everything = _verify(s, project, limit=20_000)[0]
        last = everything[99]
        rest = _verify(
            s,
            project,
            limit=20_000,
            after_priority=rows.PriorityAfter(
                -last.class_size, last.machine_class, -last.node_size, last.agreement, last.item_id
            ),
        )[0]
        return everything, rest

    (everything, rest), _ = run(conn, project, both, sync=True)
    assert [r.item_id for r in rest] == [r.item_id for r in everything[100:]]


def test_the_blind_sample_is_the_first_labels_by_the_seeded_hash_and_paging_covers_it(
    world,
) -> None:
    conn, project, _labelled = world

    def pages(s: Any) -> Any:
        whole = _blind(s, project, limit=200)
        paged: list[Any] = []
        after = None
        while True:
            got = _blind(s, project, limit=25, after=after)
            paged += got
            if len(got) < 25:
                break
            after = got[-1]
        return whole, paged

    (whole, paged), _ = run(conn, project, pages, sync=True)
    assert 0 < len(whole) <= 60
    assert paged == whole
    assert whole == sorted(whole, key=lambda r: (r.sort_key, r.item_id))


def test_the_verify_queue_never_serves_a_label_of_the_unanswered_blind_sample(world) -> None:
    conn, project, _labelled = world

    def both(s: Any) -> Any:
        sample = {r.item_id for r in _blind(s, project, limit=200)}
        (priority, random) = _verify(s, project, limit=20_000, random_limit=20_000)
        served = {r.item_id for r in (*priority, *random)}
        first = sorted(sample)[0]
        reviews.insert_reviews(
            s,
            RUN,
            [_new(first, queue='blind_audit', shown_class_name=None)],
            reviewer='api',
            reviewer_user_key=None,
        )
        (p2, r2) = _verify(s, project, limit=20_000, random_limit=20_000)
        return sample, served, first, {r.item_id for r in (*p2, *r2)}

    (sample, served, first, served_after), _ = run(conn, project, both, sync=True)
    assert sample
    assert not sample & served, 'an audit label reached the verify queue'
    assert first in served_after, 'an answered audit label is an ordinary verify label again'


def test_a_label_decided_in_the_verify_queue_leaves_the_blind_sample_queue(world) -> None:
    conn, project, _labelled = world

    def decide(s: Any) -> Any:
        before = [r.item_id for r in _blind(s, project, limit=200)]
        reviews.insert_reviews(
            s,
            RUN,
            [_new(before[0])],
            reviewer='api',
            reviewer_user_key=None,
        )
        return before, [r.item_id for r in _blind(s, project, limit=200)]

    (before, after), _ = run(conn, project, decide, sync=True)
    assert after == before[1:]


def test_the_blind_sample_does_not_move_when_a_label_in_it_is_decided(world) -> None:
    conn, project, _labelled = world

    def decide_one(s: Any) -> Any:
        before = _blind(s, project, limit=200)
        reviews.insert_reviews(
            s,
            RUN,
            [_new(before[0].item_id, queue='blind_audit', shown_class_name=None)],
            reviewer='api',
            reviewer_user_key=None,
        )
        return before, _blind(s, project, limit=200)

    (before, after), _ = run(conn, project, decide_one, sync=True)
    assert [r.item_id for r in after] == [r.item_id for r in before[1:]]


def test_a_decision_inserts_once_and_a_second_insert_of_it_writes_nothing(world) -> None:
    conn, project, labelled = world
    batch = [_new(i) for i in labelled[5000:5003]] + [
        _new(labelled[5000], queue='blind_audit', shown_class_name=None)
    ]

    def twice(s: Any) -> Any:
        first = reviews.insert_reviews(s, RUN, batch, reviewer='api', reviewer_user_key=None)
        second = reviews.insert_reviews(s, RUN, batch, reviewer='api', reviewer_user_key=None)
        return first, second, reviews.stored(s, RUN, labelled[5000:5003])

    (first, second, kept), _ = run(conn, project, twice, sync=True)
    assert len(first) == 4
    assert second == set()
    assert set(kept) == {(i, 'verify') for i in labelled[5000:5003]} | {
        (labelled[5000], 'blind_audit')
    }


def test_the_sums_cap_a_decision_at_two_minutes_and_fall_back_to_the_serve_time(world) -> None:
    conn, project, labelled = world
    blind = {'queue': 'blind_audit', 'shown_class_name': None}
    batch = [
        _new(labelled[6000], active_ms=125_000),  # counts 120 s
        _new(labelled[6001], active_ms=5_000),  # counts 5 s
        _new(
            labelled[6002],
            active_ms=None,
            served_at=dt.datetime.now(dt.UTC) - dt.timedelta(seconds=40),
        ),  # counts about 40 s shared by the 6 decisions of its batch
        _new(labelled[6003], decision='accept', **blind),
        _new(labelled[6004], decision='correct', human_class_name='truck', **blind),
        _new(labelled[6005], decision='skip', human_class_name=None, **blind),
    ]

    def both(s: Any) -> Any:
        before = reviews.metric_sums(s, RUN, cap_ms=ACTIVE_CAP_MS)
        reviews.insert_reviews(s, RUN, batch, reviewer='api', reviewer_user_key=None)
        return before, reviews.metric_sums(s, RUN, cap_ms=ACTIVE_CAP_MS)

    (before, after), _ = run(conn, project, both, sync=True)
    added = after.counted_ms - before.counted_ms
    assert 120_000 + 5_000 + 3 * 3_000 + 6_000 <= added <= 120_000 + 5_000 + 3 * 3_000 + 8_000
    assert after.reviewed_items - before.reviewed_items == 6
    assert after.blind_answered - before.blind_answered == 2, 'a skip takes no position'
    assert after.blind_agreed - before.blind_agreed == 1
