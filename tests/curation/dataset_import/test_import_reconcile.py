"""A newer dataset version over an earlier import: items it no longer has are removed unless a
human or a holdout freeze touched them, and undoing the newer import puts them back.

The removal is an ``excluded`` claim of the newer import under its own operation; nothing of the
earlier import is withdrawn or deleted. The first block is the claim log and the fold (offline);
the rest runs a whole import (``db``)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from curation.dataset_import.harness import Harness, map_all, write_yolo
from src.config.region_fields import get_region_fields
from src.domain.claim_builders import label
from src.domain.claim_builders_import import IMPORT_DROPPED_REASON, import_label
from src.domain.claim_kinds import ActorKind, ClaimKind
from src.services.curation.dataset_import import reconcile, undo
from src.services.curation.dataset_import.mapping import ClassMappingEntry
from src.services.curation.dataset_import.scan import ScanEntry
from src.services.record.human import Seen
from tests.domain.fold_support import CROP, IDS, VIEW, Log, folded, inputs


if TYPE_CHECKING:
    from pathlib import Path

CAR = '0 0.3 0.3 0.2 0.2'
TRUCK = '1 0.7 0.7 0.2 0.2'
V1 = '0191d5a0-0000-7000-8000-0000000000a1'
V2 = '0191d5a0-0000-7000-8000-0000000000a2'


def _seen(log: Log) -> Seen:
    inp = inputs(log.claims)
    return Seen(key=1, view=VIEW, inputs=inp, fold=folded(inp))


def _v1_truck() -> Log:
    log = Log()
    log.add(
        import_label(VIEW, import_id=V1, class_name='truck', class_id_hint=IDS['truck'], op_id=V1)
    )
    return log


def _reconcile(log: Log, removed: set[str] | None = None) -> list[Any]:
    act = reconcile._remover(V2, set() if removed is None else removed)(_seen(log))
    return log.add(act.claims)


def test_the_removal_is_an_import_exclusion_under_the_new_imports_operation() -> None:
    log = _v1_truck()
    removed: set[str] = set()
    [claim] = _reconcile(log, removed)
    assert (claim.kind, claim.actor_kind) == (ClaimKind.EXCLUDED, ActorKind.IMPORT)
    assert (claim.actor, str(claim.op_id)) == (f'import:{V2}', V2)
    assert claim.payload.reason == IMPORT_DROPPED_REASON
    assert removed == {CROP}
    state = folded(inputs(log.claims)).state
    assert (state.excluded, state.class_validated) == (True, False)
    # the earlier import's own claim is still live: nothing of it was withdrawn or deleted
    assert [c.kind for c in log.claims] == [ClaimKind.CLASS_SET, ClaimKind.EXCLUDED]


def test_a_second_pass_over_a_removed_item_writes_nothing_and_still_counts_it() -> None:
    log = _v1_truck()
    _reconcile(log)
    removed: set[str] = set()
    assert _reconcile(log, removed) == []
    assert removed == {CROP}


@pytest.mark.parametrize(
    'state',
    [
        {'region_validated': True, 'region_verifier': 'human'},
        {'region_validated': False, 'region_verifier': None},
    ],
)
def test_an_item_whose_region_a_person_validated_or_boxed_is_never_reconciled(
    state: dict[str, Any],
) -> None:
    """The class is still the import's; a person's region box or validated region keeps the item."""
    fields = {
        'crop_id': 'c1',
        'bbox': (0.1, 0.1, 0.5, 0.5),
        'class_id': 1,
        'class_name': 'truck',
        'class_source': 'external_label',
        'label_source': 'external_label',
        'holdout': False,
        'excluded': False,
        'import_ids': (V1,),
        'label_locked': False,
        'geometry_locked': False,
        **state,
    }
    human_box = SimpleNamespace(source='human')
    boxes = (human_box,) if not state['region_validated'] else ()
    seen = SimpleNamespace(
        state=SimpleNamespace(**fields),
        view=SimpleNamespace(machine_bbox=None),
        fold=SimpleNamespace(boxes=boxes),
    )
    assert not reconcile.reconcilable(reconcile.plain(seen), V2)  # type: ignore[arg-type]


def test_a_person_who_labelled_the_item_is_never_reconciled() -> None:
    log = _v1_truck()
    log.add(label(VIEW, class_name='car', class_id_hint=IDS['car'], op_id='h1'))
    removed: set[str] = set()
    assert _reconcile(log, removed) == []
    assert removed == set()


def test_a_human_edit_between_the_decision_and_the_delete_wins() -> None:
    """The decision (the planned list) saw an untouched import item; the person's claim lands
    before the write. The builder reads the fresh item under its lock and skips it."""
    log = _v1_truck()
    assert reconcile.reconcilable(reconcile.plain(_seen(log)), V2)
    log.add(label(VIEW, class_name='car', class_id_hint=IDS['car'], op_id='h1'))
    assert _reconcile(log) == []
    state = folded(inputs(log.claims)).state
    assert (state.class_name, state.excluded) == ('car', False)


def test_undoing_the_newer_import_puts_the_removed_item_back() -> None:
    log = _v1_truck()
    before = folded(inputs(log.claims)).state
    _reconcile(log)
    assert folded(inputs(log.claims)).state.excluded

    report = undo.UndoReport(import_id=V2, dry_run=False)
    log.add(undo._withdrawer(V2, report)(_seen(log)).claims)

    after = folded(inputs(log.claims)).state
    assert (after.excluded, after.class_name, after.class_source, after.class_validated) == (
        False,
        before.class_name,
        before.class_source,
        before.class_validated,
    )
    assert (report.items_reinstated, report.items_restored) == (1, 1)


def test_reinstate_never_overwrites_a_doc_recreated_after_the_check() -> None:
    """What a person did to the removed item after the removal survives the undo of the newer
    import: it withdraws only its own exclusion, never the person's claim."""
    log = _v1_truck()
    _reconcile(log)
    log.add(label(VIEW, class_name='car', class_id_hint=IDS['car'], op_id='h1'))

    report = undo.UndoReport(import_id=V2, dry_run=False)
    log.add(undo._withdrawer(V2, report)(_seen(log)).claims)

    state = folded(inputs(log.claims)).state
    assert (state.class_name, state.class_source, state.excluded) == ('car', 'human', False)
    withdrawn = {c.withdraws_claim_id for c in log.claims if c.kind is ClaimKind.WITHDRAW}
    assert withdrawn == {2}  # only the exclusion; the person's claim (3) is untouched


async def _v1(tmp_path: Path, monkeypatch: Any) -> tuple[Harness, Path]:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    h.registry.add('truck')
    v1 = tmp_path / 'v1'
    write_yolo(v1, names=['car', 'truck'], images={'a': [CAR, TRUCK]})
    await h.run(h.request(v1, map_all(h.registry, 'car', 'truck')))
    assert len(h.items) == 2
    return h, tmp_path


def _truck(h: Harness) -> str:
    return next(cid for cid, d in h.items.items() if d['class_name'] == 'truck')


def _v2(root: Path, rows: list[str] | None, name: str = 'v2') -> Path:
    path = root / name
    write_yolo(path, names=['car', 'truck'], images={'a': rows})
    return path


def _names(h: Harness) -> list[str]:
    return sorted(d['class_name'] for d in h.items.values())


@pytest.mark.asyncio
@pytest.mark.db
async def test_an_item_the_new_version_no_longer_has_is_removed(tmp_path, monkeypatch) -> None:
    h, root = await _v1(tmp_path, monkeypatch)
    store, _ = await h.run(h.request(_v2(root, [CAR]), map_all(h.registry, 'car')))
    assert _names(h) == ['car']
    assert store.job.read()['report']['items_reconciled_removed'] == 1


@pytest.mark.asyncio
@pytest.mark.db
@pytest.mark.parametrize('field', ['class_source', 'label_source'])
async def test_a_human_edited_item_is_kept(tmp_path, monkeypatch, field: str) -> None:
    h, root = await _v1(tmp_path, monkeypatch)
    h.items[_truck(h)][field] = 'human'
    await h.run(h.request(_v2(root, [CAR]), map_all(h.registry, 'car')))
    assert _names(h) == ['car', 'truck']


@pytest.mark.asyncio
@pytest.mark.db
async def test_an_item_with_a_human_region_box_is_kept(tmp_path, monkeypatch) -> None:
    h, root = await _v1(tmp_path, monkeypatch)
    human_box = {'box_id': 'b1', 'bbox_norm': [0.7, 0.7, 0.8, 0.8], 'state': 'accepted'}
    h.items[_truck(h)][get_region_fields().boxes] = [{**human_box, 'source': 'human'}]
    await h.run(h.request(_v2(root, [CAR]), map_all(h.registry, 'car')))
    assert _names(h) == ['car', 'truck']


@pytest.mark.asyncio
@pytest.mark.db
async def test_a_holdout_item_is_kept(tmp_path, monkeypatch) -> None:
    h, root = await _v1(tmp_path, monkeypatch)
    h.items[_truck(h)]['test_holdout'] = True
    await h.run(h.request(_v2(root, [CAR]), map_all(h.registry, 'car')))
    assert _names(h) == ['car', 'truck']


@pytest.mark.asyncio
@pytest.mark.db
async def test_an_item_whose_regions_a_human_validated_is_kept(tmp_path, monkeypatch) -> None:
    h, root = await _v1(tmp_path, monkeypatch)
    F = get_region_fields()
    h.items[_truck(h)].update({F.validated: True, F.verifier: 'human'})
    await h.run(h.request(_v2(root, [CAR]), map_all(h.registry, 'car')))
    assert _names(h) == ['car', 'truck']


@pytest.mark.asyncio
@pytest.mark.db
async def test_a_box_mapped_to_skip_still_keeps_its_item(tmp_path, monkeypatch) -> None:
    h, root = await _v1(tmp_path, monkeypatch)
    mapping = [
        *map_all(h.registry, 'car'),
        ClassMappingEntry(dataset_class='truck', action='skip'),
    ]
    await h.run(h.request(_v2(root, [CAR, TRUCK]), mapping))
    assert _names(h) == ['car', 'truck']


@pytest.mark.asyncio
@pytest.mark.db
async def test_a_frame_without_a_label_file_removes_nothing(tmp_path, monkeypatch) -> None:
    h, root = await _v1(tmp_path, monkeypatch)
    await h.run(h.request(_v2(root, None), []))
    assert _names(h) == ['car', 'truck']


@pytest.mark.asyncio
@pytest.mark.db
async def test_a_redone_image_keeps_what_the_crashed_attempt_recorded(
    tmp_path, monkeypatch
) -> None:
    """The items a crashed attempt already excluded are no longer reconcilable (they name the
    import), so only the ledger row still names them."""
    h, root = await _v1(tmp_path, monkeypatch)
    _store, ctx = await h.run(h.request(_v2(root, [CAR]), map_all(h.registry, 'car')))
    recorded = {'crop_id': 'gone', 'action': reconcile.ACTION}
    entry = ScanEntry(
        rel_path='a.jpg',
        source_stem='a',
        abs_image_path=root / 'a.jpg',
        split='train',
        label_state='labeled',
    )
    carried = await reconcile.dropped_entries(
        ctx, [], entry, [], image_id='img', prior={'items': [recorded]}
    )
    assert carried == [recorded]
