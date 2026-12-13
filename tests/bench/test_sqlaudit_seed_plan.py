"""Offline tests of the seed tools of plan 18 (``scripts/bench/sqlaudit/seed_*.py``, ``real_vectors.py``,
``size_check.py``): the shape of a seeded project (box counts, claim mix, holdout share, cluster sizes), determinism,
the guards, the real-embedding checks and the stop rule on recorded sizes. No database."""

from __future__ import annotations

import itertools
from collections import Counter
from typing import Any

import numpy as np
import pytest

from scripts.bench.sqlaudit import (
    real_vectors,
    seed_clusters,
    seed_plan as plan,
    seed_project,
    seed_records,
    size_check,
)
from scripts.validation import ch2_seed_rows as ch2


def test_a_photo_holds_one_to_six_items_with_a_mean_near_two_and_a_half() -> None:
    counts = [plan.items_on_photo(p) for p in range(100_000)]
    assert set(counts) == {1, 2, 3, 4, 5, 6}
    assert 2.4 < sum(counts) / len(counts) < 2.6


def test_the_core_seed_layout_matches_the_one_the_gate_writes() -> None:
    photos = list(range(100, 130))
    on_photo = Counter(ch2.item_photos(100, photos))
    assert all(on_photo.get(p, 0) == plan.core_items_on_photo(p - 100 + 100) for p in photos)


def test_the_extension_tops_every_photo_up_to_its_plan_and_never_removes_an_item() -> None:
    for p in range(5_000):
        assert plan.core_items_on_photo(p) + plan.extra_items_on_photo(p) >= plan.items_on_photo(p)
        assert plan.extra_items_on_photo(p) >= 0
    assert 2.4 < plan.total_items(100_000) / 100_000 < 2.65


def test_the_class_registry_has_the_p1_shape() -> None:
    rows = plan.class_rows(plan.CLASSES_P1)
    assert len(rows) == 300
    assert sum(r.merged_into is not None for r in rows) == 20
    assert sum(r.deprecated for r in rows) == 30  # 20 merged (deprecated by rule) and 10 deprecated
    assert sum(r.hotkey is not None for r in rows) == 26
    by_id = {r.class_id: r for r in rows}
    assert len({r.hotkey for r in rows if r.hotkey}) == 26
    for r in rows:
        assert r.name.replace('_', '').isalnum()
        assert r.name == r.name.lower()
        if r.merged_into is not None:
            assert r.deprecated
            assert not by_id[r.merged_into].deprecated
            assert r.merged_into < r.class_id
        if r.hotkey:
            assert not r.deprecated


def test_class_use_is_a_power_law_over_the_active_classes_only() -> None:
    count = plan.CLASSES_P1
    use = plan.ClassUse.of(plan.active_classes(count))
    picks = Counter(plan.detector_class(use, i) for i in range(200_000))
    deprecated = {r.class_id for r in plan.class_rows(count) if r.deprecated}
    assert not set(picks) & deprecated
    assert picks[0] > 4 * picks[10] > 4 * 4 * picks[100] // 2  # decreasing steeply with rank
    assert picks[0] > 20 * picks[plan.active_classes(count) - 1]
    assert plan.human_class(use, 5) in range(plan.active_classes(count))


def test_the_claim_mix_is_two_five_ten_and_one_percent_and_never_overlaps_a_person() -> None:
    n = 100_000
    human = sum(ch2.plan_item(i).human_class for i in range(n)) / n
    excluded = sum(ch2.plan_item(i).excluded for i in range(n)) / n
    box = sum(plan.has_box_edit(i) for i in range(n)) / n
    imp = sum(plan.has_import_claim(i) for i in range(n)) / n
    assert (round(human, 3), round(excluded, 3), round(box, 3), round(imp, 3)) == (
        0.1,
        0.01,
        0.02,
        0.05,
    )
    assert not any(plan.has_import_claim(i) and ch2.plan_item(i).human_class for i in range(n))
    assert not any(plan.has_box_edit(i) and plan.has_import_claim(i) for i in range(n))
    assert plan.HOLDOUT_PERCENT == 5.0


def test_near_duplicate_groups_are_two_to_five_and_about_five_percent_and_share_a_real_vector() -> (
    None
):
    items = 280_000
    groups = plan.near_dup_groups(items)
    assert {size for _, size in groups} <= {2, 3, 4, 5}
    assert 0.045 < sum(size for _, size in groups) / items < 0.055
    first, size = groups[3]
    assert len({plan.base_vector(first + k, 50_000) for k in range(size)}) == 1
    assert plan.noise_norm(first) == plan.NOISE_GROUPED
    lone = next(i for i in range(first + size, first + 10_000) if plan.group_anchor(i) is None)
    assert plan.noise_norm(lone) == plan.NOISE_UNGROUPED


def test_cluster_sizes_fall_by_a_power_law_and_nothing_is_lost() -> None:
    shape = plan.ClusterShape.of(plan.clusters_for(2_500_000))
    edges = (0.0, *shape.cumulative)
    sizes = [round((b - a) * 2_500_000) for a, b in itertools.pairwise(edges)]
    assert len(sizes) == 20_000
    assert abs(sum(sizes) - 2_500_000) < 20_000
    assert sizes[0] > 50 * sizes[-1]
    assert sizes == sorted(sizes, reverse=True)
    picked = Counter(shape.pick(plan.unit(plan.S_CLUSTER, b)) for b in range(200_000))
    assert picked.most_common(1)[0][0] == 0


def test_a_partition_marks_a_third_of_the_clusters_for_review_and_moves_only_its_own_share() -> (
    None
):
    shape = plan.ClusterShape.of(plan.clusters_for(2_500_000))
    review = sum(plan.cluster_in_review(r) for r in range(20_000)) / 20_000
    assert 0.27 < review < 0.33
    bases = range(50_000)
    serving = [plan.cluster_of(shape, 'serving', b) for b in bases]
    for role, share in plan.PARTITION_MOVE_SHARE.items():
        other = [plan.cluster_of(shape, role, b) for b in bases]
        moved = sum(
            a != b for a, b in zip(serving, other, strict=True) if a is not None and b is not None
        )
        assert abs(moved / len(serving) - share) < 0.02
    assert abs(serving.count(None) / len(serving) - plan.UNASSIGNED_SHARE) < 0.004
    states = Counter(plan.membership(shape, 'serving', b, b)[1] for b in bases)
    assert set(states) == {'assigned', 'review', 'unassigned'}


def test_every_choice_is_deterministic_and_independent_of_the_order_it_is_asked_in() -> None:
    first = [plan.items_on_photo(p) for p in range(1000)]
    again = [plan.items_on_photo(p) for p in reversed(range(1000))][::-1]
    assert first == again
    assert plan.mix(1, 2, 3) == plan.mix(1, 2, 3) != plan.mix(1, 2, 4)
    assert all(0.0 <= plan.unit(7, i) < 1.0 for i in range(1000))


def test_the_p1_plan_is_the_plan_table_and_a_small_one_keeps_the_shape() -> None:
    p1 = plan.plan_for_photos(plan.P1_PHOTOS)
    assert (p1.classes, p1.jobs, p1.events) == (300, 200_000, 2_000_000)
    assert 19_500 < p1.clusters < 20_500  # about 20,000: it follows the realised item count
    assert (p1.label_ops, p1.label_ops_undone, p1.import_entries) == (20_000, 500, 100_000)
    assert (p1.exports, p1.training_runs, p1.bakeoff_runs) == (10, 20, 10)
    assert 2_450_000 < p1.items < 2_650_000
    small = plan.plan_for_photos(400)
    assert small.classes == 10
    assert small.clusters >= 2
    assert small.jobs >= 100
    assert small.label_ops >= 20
    with pytest.raises(ValueError, match='at least one photo'):
        plan.plan_for_photos(0)


def test_the_neighbours_are_twenty_small_projects_and_one_of_a_hundred_thousand_items() -> None:
    nb = plan.neighbour_photos()
    assert len(nb) == 21
    assert all(slug.startswith('bench-') for slug, _ in nb)
    small = [plan.total_items(p) for _, p in nb[:20]]
    assert min(small) > 900
    assert max(small) < 11_000
    assert small == sorted(small)
    assert 90_000 < plan.total_items(nb[20][1]) < 110_000
    assert len({slug for slug, _ in nb}) == 21


def test_a_slug_without_bench_is_refused_and_so_is_a_database_with_a_foreign_project() -> None:
    assert seed_project.check_slug('bench-p1') == 'bench-p1'
    for bad in ('p1', 'bench', 'bench-', 'Bench-p1'):
        with pytest.raises(seed_project.SeedError, match='bench-'):
            seed_project.check_slug(bad)
    assert seed_project.foreign_projects(
        ['bench-a', 'lib-source', 'default'], keep=['lib-source']
    ) == ['default']
    assert seed_project.foreign_projects(['bench-a', 'bench-b']) == []

    class Conn:
        def __init__(self, slugs: list[str]) -> None:
            self.slugs = slugs

        def execute(self, _query: str) -> Any:
            rows = [(s,) for s in self.slugs]
            return type('R', (), {'fetchall': lambda _self: rows})()

    seed_project.check_database(Conn(['bench-a', 'src']), 'bench-p1', ['src'])
    with pytest.raises(seed_project.SeedError, match='exists'):
        seed_project.check_database(Conn(['bench-p1']), 'bench-p1', [])
    with pytest.raises(seed_project.SeedError, match='did not make'):
        seed_project.check_database(Conn(['bench-a', 'prod']), 'bench-p1', [])


# ---------------------------------------------------------------- real embeddings


def _unit_pool(rows: int, dim: int = 64, seed: int = 1) -> np.ndarray:
    pool = np.random.default_rng(seed).standard_normal((rows, dim)).astype(np.float32)
    return pool / np.linalg.norm(pool, axis=1, keepdims=True)


def test_the_embedding_checks_refuse_a_small_pool_a_wrong_width_and_vectors_that_are_not_unit() -> (
    None
):
    real_vectors.check_pool(_unit_pool(2_000), 64)
    with pytest.raises(real_vectors.RealVectorError, match='small repeated pool'):
        real_vectors.check_pool(_unit_pool(500), 64)
    with pytest.raises(real_vectors.RealVectorError, match='dimensions'):
        real_vectors.check_pool(_unit_pool(2_000), 128)
    with pytest.raises(real_vectors.RealVectorError, match='L2-normalised'):
        real_vectors.check_pool(_unit_pool(2_000) * 3, 64)
    broken = _unit_pool(2_000)
    broken[5, 5] = np.nan
    with pytest.raises(real_vectors.RealVectorError, match='finite'):
        real_vectors.check_pool(broken, 64)
    repeated = np.tile(_unit_pool(10), (200, 1))
    with pytest.raises(real_vectors.RealVectorError, match='equal'):
        real_vectors.check_pool(repeated, 64)


def test_a_missing_export_is_refused_with_the_command_that_makes_it(tmp_path: Any) -> None:
    with pytest.raises(real_vectors.RealVectorError, match='export_embeddings'):
        real_vectors.RealVectors(tmp_path, 64)


def test_replicas_are_unit_norm_repeatable_and_a_group_is_closer_than_two_copies() -> None:
    pool = _unit_pool(5_000, 128)
    first, size = plan.near_dup_groups(10_000)[2]
    items = list(range(first, first + size))
    block = real_vectors.noisy_block(pool, items)
    assert np.allclose(np.linalg.norm(block, axis=1), 1.0, atol=1e-4)
    assert np.array_equal(block, real_vectors.noisy_block(pool, items))
    assert (block @ block.T)[0, 1] > 0.99
    pair = real_vectors.noisy_block(pool, [4_001, 4_001])
    assert (pair @ pair.T)[0, 1] < 0.995  # two copies of one real vector differ


def test_a_vector_text_is_pgvectors_bracket_form() -> None:
    assert real_vectors.vector_text(np.array([0.5, -0.25], dtype=np.float32)) == '[0.5000,-0.2500]'


# ---------------------------------------------------------------- records, partitions, groups


def test_a_job_row_has_every_column_and_is_finished_exactly_when_it_is_not_open() -> None:
    import uuid

    rows = list(seed_records.job_rows(uuid.uuid4(), 'bench-x', 300, 20))
    assert len(rows) == 320
    assert all(len(r) == len(seed_records.JOB_COLUMNS) for r in rows)
    col = {c: i for i, c in enumerate(seed_records.JOB_COLUMNS)}
    open_rows = rows[300:]
    assert {r[col['status']] for r in open_rows} == set(seed_records.OPEN_STATUSES)
    assert all(r[col['finished_at']] is None for r in open_rows)
    assert all(r[col['finished_at']] is not None for r in rows[:300])
    assert all(r[col['pause_reason']] for r in open_rows if r[col['status']] == 'paused')
    assert len({r[col['idempotency_key']] for r in rows}) == 320
    assert all(8 <= len(r[col['idempotency_key']]) <= 200 for r in rows)
    mix = Counter(r[col['status']] for r in rows[:300])
    assert set(mix) <= {'completed', 'failed', 'cancelled', 'completed_with_errors'}


def test_events_fit_the_payload_cap_and_name_a_job_that_exists() -> None:
    import uuid

    rows = list(seed_records.event_rows(uuid.uuid4(), 'bench-x', 500, 120))
    assert len(rows) == 500
    jobs = {seed_records.job_id('bench-x', n) for n in range(120)}
    assert all(r[1] is None or r[1] in jobs for r in rows)
    assert all(len(r[3]) < 7000 for r in rows)


def test_label_operations_fit_the_products_caps_and_the_undone_share_follows() -> None:
    assert seed_records.label_op_counts(20_000, 200, 1_000) == (200, 1_000)
    assert seed_records.label_op_counts(40, 200, 1_000) == (8, 32)
    bulk, single = seed_records.label_op_counts(20_000, 200, 1_000)
    undone = round((bulk + single) * 500 / 20_000)
    assert (
        sum(seed_records.op_is_undone(n, bulk + single, undone) for n in range(bulk + single))
        == undone
    )


def test_fifty_config_documents_with_one_to_four_revisions_each() -> None:
    docs = seed_records.document_counts()
    assert len(docs) == plan.CONFIG_DOCS == 50
    assert {r for _, _, r in docs} == {1, 2, 3, 4}
    assert len({(k, i) for k, i, _ in docs}) == 50


def test_a_partition_member_is_unassigned_exactly_when_it_has_no_cluster() -> None:
    import uuid

    shape = plan.ClusterShape.of(50)
    uids = {r: uuid.uuid4() for r in range(50)}
    subjects = [(1000 + i, i, plan.base_vector(i, 5_000)) for i in range(2_000)]
    members = seed_clusters.partition_members('retired', subjects, shape, uids)
    assert len(members) == 2_000
    assert all((m.state == 'unassigned') == (m.cluster_uid is None) for m in members)
    assert {m.state for m in members} <= {'assigned', 'review', 'unassigned'}
    assert members == seed_clusters.partition_members('retired', subjects, shape, uids)


def test_a_near_duplicate_group_names_its_first_item_as_the_representative() -> None:
    keys = list(range(500, 700))
    members, cosines = seed_clusters.near_dup_members(keys, 28, 3)
    assert members == [528, 529, 530]
    assert cosines[528] == 1.0
    assert all(0.98 <= c < 1.0 for k, c in cosines.items() if k != 528)


# ---------------------------------------------------------------- disk sizes and the stop rule

RECORDED = {
    'photos': {'bytes': 200_000_000, 'rows': 100_000},
    'items': {'bytes': 300_000_000, 'rows': 100_000},
    'claims': {'bytes': 40_000_000, 'rows': 100_000},
    'vec.v1_i_pe_core_v1': {'bytes': 250_000_000, 'rows': 100_000},
    'jobs': {'bytes': 0, 'rows': 0},
}


def test_bytes_per_row_come_from_the_measured_tables_of_each_part() -> None:
    per = size_check.bytes_per_row_by_part(RECORDED)
    assert per['photos_items'] == 2_500.0
    assert per['claims_results'] == 400.0
    assert per[size_check.VECTOR_PART] == 2_500.0
    assert 'jobs_events_others' not in per


def test_the_rederived_table_uses_measured_bytes_where_it_has_them_and_the_plan_where_not() -> None:
    p1 = plan.plan_for_photos(plan.P1_PHOTOS)
    parts = {p.name: p for p in size_check.estimate_parts(p1, RECORDED)}
    assert parts['claims_results'].measured
    assert not parts['jobs_events_others'].measured
    assert parts['partitions'].bytes_per_row == 100
    rows = size_check.table_rows(list(parts.values()))
    assert rows[-3]['part'] == 'WAL headroom, dump, logs'
    assert rows[-2]['part'] == 'primary total'
    assert rows[-1]['gb'] == pytest.approx(rows[-2]['gb'] * 75 / 49, rel=0.01)
    assert size_check.estimate_for(p1) > size_check.estimate_for(plan.plan_for_photos(10_000))


def test_the_stop_rule_stops_a_step_whose_estimate_exceeds_the_free_space() -> None:
    p1 = plan.plan_for_photos(plan.P1_PHOTOS)
    need = size_check.estimate_for(p1, RECORDED)
    size_check.check_free(need, need, 'P1')
    with pytest.raises(size_check.StopRuleError, match='stopping before it starts'):
        size_check.check_free(need, need - 1, 'P1')
    with pytest.raises(size_check.StopRuleError):
        size_check.check_free(need, int(need * 0.5), 'P1')


def test_the_second_project_runs_only_with_twice_its_estimate_free_after_the_first() -> None:
    assert size_check.p2_allowed(160, 80)
    assert not size_check.p2_allowed(159, 80)


def test_the_neighbours_estimate_is_the_sum_of_theirs_plus_one_headroom() -> None:
    from scripts.bench.sqlaudit import seed_neighbours

    each = [
        size_check.estimate_for(plan.plan_for_photos(p)) - size_check.WAL_HEADROOM_BYTES
        for _, p in plan.neighbour_photos()
    ]
    assert seed_neighbours.total_estimate() == sum(each) + size_check.WAL_HEADROOM_BYTES


# ---------------------------------------------------------------- the shared seed helper's class hook


class _Conn:
    pass


def _context(classes: Any = None) -> ch2.SeedContext:
    import uuid

    return ch2.SeedContext(_Conn(), uuid.uuid4(), 'bench-t', 100, 8, [], classes=classes)


def test_the_gate_keeps_its_twenty_classes_unless_a_scheme_is_given() -> None:
    ctx = _context()
    det, opn, clm = ch2.item_rows(ctx, 0, [11] * 100, list(range(100)), (1, 2))
    assert {d[5] for d in det} == {ch2.class_name(i) for i in range(20)}
    assert len(det) == 100
    assert len(opn) == 50
    assert len(clm) == 10 + 1


def test_a_class_scheme_names_the_detector_class_and_the_class_a_person_gives() -> None:
    scheme = ch2.ClassScheme(
        names=[f'c{i}' for i in range(300)],
        detector_class=lambda i: 250 + i % 5,
        human_class=lambda i: 7,
    )
    ctx = _context(scheme)
    det, opn, clm = ch2.item_rows(ctx, 0, [11] * 100, list(range(100)), (1, 2))
    assert {d[5] for d in det} == {f'c{250 + k}' for k in range(5)}
    assert {o[4] for o in opn} <= {f'c{250 + k}' for k in range(5)}
    human = [c for c in clm if c[4] == 'class_set']
    assert human
    assert all('"class_name": "c7"' in c[10] for c in human)


def test_a_p2_sized_seed_needs_twice_its_estimate_free_even_when_it_fits_once(
    tmp_path: Any,
) -> None:
    need = size_check.estimate_for(plan.plan_for_photos(plan.P2_PHOTOS))
    with pytest.raises(size_check.StopRuleError, match='twice'):
        seed_project.seed('bench-p2', plan.P2_PHOTOS, tmp_path, 1024, [], int(need * 1.5))
