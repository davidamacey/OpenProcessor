"""A label follows the class the person chose: a rename never loses it and never moves it to a class
that later took the old name; where the truth cannot be known the item is unresolved (plan
``docs/design/class_rename_resolution_plan.md``, whose section 3 numbers the rows below). No database:
the registry is a value and ``update_class`` runs against stubbed reads."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import random
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.db.repos import classes as repo
from src.domain import claim_builders as cb, claim_builders_import as cbi
from src.domain.claim_payloads import MachineClass
from src.domain.fold import fold_item
from src.domain.fold_class import freeze_machine_class
from src.domain.label_ops import UndoOutcome
from src.domain.results import ItemInputs, RegistryClass, RegistrySnapshot
from src.services.curation.label_ops.undo import _outcome_of
from tests.domain.fold_support import (
    IDS,
    REGISTRY,
    SETTINGS,
    VIEW,
    Log,
    RefusedError,
    detection,
    folded,
    inputs,
    opinion,
)
from tests.domain.fold_world import FoldWorld
from tests.domain.world_acts import CLASS_NAMES, random_act


IMPORT_ID = str(uuid.UUID(int=3))


def _class(class_id: int, name: str, *former: str, into: int | None = None, gone: bool = False):
    return RegistryClass(class_id, name, not (gone or into is not None), into, former)


def _registry(*classes: RegistryClass) -> RegistrySnapshot:
    return RegistrySnapshot(classes)


RENAMED = _class(1, 'automobile', 'car')
TRUCK = _class(2, 'truck')

# Row of the plan's table -> its registry and (claim name, claim hint, class id it means).
ROWS: dict[str, tuple[RegistrySnapshot, list[tuple[str, int | None, int | None]]]] = {
    '01-rename': (_registry(RENAMED), [('car', 1, 1), ('car', None, 1)]),
    '02-chain': (
        _registry(_class(1, 'c', 'a', 'b')),
        [('a', 1, 1), ('b', 1, 1), ('a', None, 1), ('b', None, 1)],
    ),
    '03-rename-back': (
        _registry(_class(1, 'car', 'automobile')),
        [('car', 1, 1), ('automobile', 1, 1), ('car', None, 1), ('automobile', None, 1)],
    ),
    '04-name-reused': (
        _registry(RENAMED, _class(9, 'car')),
        [('car', 1, 1), ('car', 9, 9), ('car', None, None)],
    ),
    '05-two-former-owners': (
        _registry(RENAMED, _class(9, 'vehicle', 'car')),
        [('car', 1, 1), ('car', 9, 9), ('car', None, None)],
    ),
    '06-rename-then-merge': (
        _registry(_class(1, 'automobile', 'car', into=2), TRUCK),
        [('car', 1, 2), ('car', None, 2)],
    ),
    '07-merge-then-rename': (
        _registry(_class(1, 'car', into=2), _class(2, 'lorry', 'truck')),
        [('car', 1, 2), ('truck', 2, 2), ('car', None, 2), ('truck', None, 2)],
    ),
    '08-renamed-deprecated': (
        _registry(_class(1, 'automobile', 'car', gone=True)),
        [('car', 1, 1), ('car', None, 1)],
    ),
    '09-class-row-gone': (_registry(TRUCK), [('car', 1, None), ('car', None, None)]),
    '10-foreign-hint': (
        _registry(RENAMED, _class(5, 'truck')),
        [('car', 5, 1), ('car', None, 1)],
    ),
    '11-unknown-name': (_registry(RENAMED), [('boat', 5, None), ('boat', None, None)]),
    '12-nothing-recorded': (
        _registry(_class(1, 'automobile')),
        [('car', 1, None), ('car', None, None)],
    ),
    '13-merged-then-reused': (
        _registry(_class(1, 'car', into=2), TRUCK, _class(9, 'car')),
        [('car', 1, 2), ('car', None, None)],
    ),
    '14-deprecated-then-reused': (
        _registry(_class(1, 'car', gone=True), _class(9, 'car')),
        [('car', 1, 1), ('car', None, None)],
    ),
    '15-deprecated-then-renamed-to-name': (
        _registry(_class(1, 'car', gone=True), _class(9, 'car', 'van')),
        [('car', 1, 1), ('car', None, None)],
    ),
    '16-swap': (
        _registry(_class(1, 'truck', 'car'), _class(2, 'car', 'truck')),
        [('car', 1, 1), ('truck', 2, 2), ('car', None, None), ('truck', None, None)],
    ),
    '17-merged-into-the-name-taker': (
        _registry(_class(1, 'automobile', 'car', into=9), _class(9, 'car')),
        [('car', 1, 9), ('car', None, 9)],
    ),
    '19-two-retired-holders': (
        _registry(_class(1, 'car', into=2), TRUCK, _class(3, 'car', gone=True)),
        [('car', 1, 2), ('car', 3, 3), ('car', None, None)],
    ),
    '20-two-retired-holders-one-end': (
        _registry(_class(1, 'car', into=2), TRUCK, _class(3, 'car', into=2)),
        [('car', None, 2)],
    ),
    '21-renamed-merged-then-reused': (
        _registry(_class(1, 'automobile', 'car', into=2), TRUCK, _class(9, 'car')),
        [('car', 1, 2), ('car', 9, 9), ('car', None, None)],
    ),
}
CASES = [
    pytest.param(registry, name, hint, meant, id=f'{row}-{name}-{hint}')
    for row, (registry, claims) in ROWS.items()
    for name, hint, meant in claims
]


@pytest.mark.parametrize(('registry', 'name', 'hint', 'meant'), CASES)
def test_the_class_a_claim_means(
    registry: RegistrySnapshot, name: str, hint: int | None, meant: int | None
) -> None:
    ref = registry.resolve(name, hint)
    assert (None if ref is None else ref.class_id) == meant


@pytest.mark.parametrize(
    ('classes', 'meant'),
    [
        ([RegistryClass(1, 'car'), RegistryClass(2, 'van', former_keys=('car',))], 1),
        ([RegistryClass(1, 'car', active=False, merged_into=2), RegistryClass(2, 'truck')], 2),
        ([RegistryClass(1, 'automobile', former_keys=('car',))], 1),
        (
            [
                RegistryClass(1, 'automobile', former_keys=('car',)),
                RegistryClass(2, 'van', former_keys=('car',)),
            ],
            None,
        ),
        ([RegistryClass(1, 'bus')], None),
    ],
    ids=['holds-it', 'retired-holder', 'one-former-owner', 'two-former-owners', 'nobody'],
)
def test_the_class_a_bare_label_feeds(classes: list[RegistryClass], meant: int | None) -> None:
    found = RegistrySnapshot(tuple(classes)).class_of_label('Car')
    assert (None if found is None else found.class_id) == meant


# ---- every source of a class, through the fold --------------------------------------------


def _claimed(drafts: list[Any]) -> ItemInputs:
    log = Log()
    log.add(drafts)
    return inputs(log.claims)


def _frozen(hint: int | None, *, opinions: tuple[Any, ...] = ()) -> ItemInputs:
    log = Log()
    machine = MachineClass(class_name='car', class_id_hint=hint, source='detector', confidence=0.9)
    log.add(cb.holdout_freeze(VIEW, freeze_id='f', machine_class=machine, op_id='o'))
    return inputs(log.claims, opinions=opinions)


SOURCES = {
    'human-claim': lambda: _claimed(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='o')),
    'import-claim': lambda: _claimed(
        cbi.import_label(VIEW, import_id=IMPORT_ID, class_name='car', class_id_hint=1, op_id='o')
    ),
    'detector-opinion': lambda: inputs(
        opinions=[opinion('adopted_detector', 'car', class_id_hint=1)]
    ),
    'vlm-opinion': lambda: inputs(opinions=[opinion('vlm', 'car', class_id_hint=1)]),
    'import-suggestion': lambda: inputs(
        opinions=[opinion('import_suggestion', 'car', class_id_hint=1)]
    ),
    'frozen-with-hint': lambda: _frozen(1),
    'frozen-without-hint': lambda: _frozen(None),
}
AFTER = {
    'renamed': (_registry(RENAMED, TRUCK), (1, 'automobile')),
    'renamed-back': (_registry(_class(1, 'car', 'automobile'), TRUCK), (1, 'car')),
    'renamed-then-merged': (
        _registry(_class(1, 'automobile', 'car', into=2), TRUCK),
        (2, 'truck'),
    ),
}


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('after', AFTER)
def test_every_class_source_follows_the_rename(source: str, after: str) -> None:
    registry, meant = AFTER[after]
    state = folded(SOURCES[source](), registry).state
    assert (state.class_id, state.class_name) == meant
    assert state.class_unresolved is False


@pytest.mark.parametrize('source', [s for s in SOURCES if s != 'frozen-without-hint'])
def test_a_new_class_with_the_old_name_takes_no_label(source: str) -> None:
    state = folded(SOURCES[source](), _registry(RENAMED, _class(9, 'car'))).state
    assert (state.class_id, state.class_name) == (1, 'automobile')


# ---- unresolved is said, not silent ---------------------------------------------------------


def test_an_old_freeze_that_two_classes_could_mean_is_unresolved_and_says_so() -> None:
    state = folded(_frozen(None), _registry(RENAMED, _class(9, 'car'))).state
    assert (state.class_id, state.class_unresolved) == (None, True)


def test_a_machine_class_that_no_class_means_is_unresolved_and_says_so() -> None:
    inp = inputs(opinions=[opinion('vlm', 'car', class_id_hint=1)])
    state = folded(inp, _registry(TRUCK)).state
    assert (state.class_id, state.class_unresolved) == (None, True)


@pytest.mark.parametrize(
    ('row', 'meant'),
    [
        ('04-name-reused', 1),
        ('13-merged-then-reused', 2),
        ('14-deprecated-then-reused', 1),
        ('15-deprecated-then-renamed-to-name', 1),
    ],
)
def test_an_old_freeze_borrows_the_hint_the_items_own_opinions_agree_on(
    row: str, meant: int
) -> None:
    opinions = (opinion('adopted_detector', 'car', class_id_hint=1),)
    state = folded(_frozen(None, opinions=opinions), ROWS[row][0]).state
    assert (state.class_id, state.class_unresolved) == (meant, False)


@pytest.mark.parametrize(
    'opinions',
    [
        # a re-detect after the freeze names the new class by the old name
        (opinion('adopted_detector', 'car', class_id_hint=9, at=500),),
        # an opinion replaced in place keeps the time of its first write
        (opinion('adopted_detector', 'car', class_id_hint=9, at=1),),
        # written after the freeze, whatever class it names
        (opinion('adopted_detector', 'car', class_id_hint=1, at=500),),
    ],
    ids=['newer-class-after', 'newer-class-before', 'old-class-after'],
)
def test_an_old_freeze_never_borrows_the_new_holder_or_a_later_opinion(
    opinions: tuple[Any, ...],
) -> None:
    state = folded(_frozen(None, opinions=opinions), ROWS['04-name-reused'][0]).state
    assert (state.class_id, state.class_unresolved) == (None, True)


@pytest.mark.parametrize(
    'newer',
    [
        (_class(9, 'car'),),
        (_class(9, 'car', gone=True),),
        (_class(9, 'sedan', 'car'),),
        (_class(9, 'car', into=2), TRUCK),
        (_class(9, 'sedan', 'car'), _class(12, 'car')),
    ],
    ids=['holds-it', 'retired', 'renamed', 'merged', 'renamed-and-taken-again'],
)
def test_an_old_freeze_never_jumps_to_a_newer_class_whatever_became_of_it(
    newer: tuple[RegistryClass, ...],
) -> None:
    """The item's one opinion is the newer class's (a re-detect wrote it in place), frozen as
    class 1's ``car``."""
    opinions = (opinion('adopted_detector', 'car', class_id_hint=9, at=1),)
    state = folded(_frozen(None, opinions=opinions), _registry(RENAMED, *newer)).state
    assert (state.class_id, state.class_unresolved) == (None, True)


@pytest.mark.parametrize(
    ('classes', 'meant'),
    [
        ((RENAMED, _class(9, 'car', into=1)), 1),
        ((_class(1, 'automobile', 'car', into=9), _class(9, 'car')), 9),
    ],
    ids=['newer-into-renamed', 'renamed-into-newer'],
)
def test_merging_the_two_classes_a_name_could_mean_resolves_an_old_freeze(
    classes: tuple[RegistryClass, ...], meant: int
) -> None:
    state = folded(_frozen(None), _registry(*classes)).state
    assert (state.class_id, state.class_unresolved) == (meant, False)


def test_an_old_freeze_keeps_the_borrow_beside_a_later_opinion_of_the_new_class() -> None:
    opinions = (
        opinion('adopted_detector', 'car', class_id_hint=1),
        opinion('vlm', 'car', class_id_hint=9, at=500),
    )
    state = folded(_frozen(None, opinions=opinions), ROWS['04-name-reused'][0]).state
    assert (state.class_id, state.class_unresolved) == (1, False)


def test_an_old_freeze_borrows_nothing_when_the_opinions_disagree() -> None:
    opinions = (
        opinion('adopted_detector', 'car', class_id_hint=1),
        opinion('vlm', 'car', class_id_hint=9),
    )
    registry = _registry(RENAMED, _class(9, 'vehicle', 'car'))  # neither holds the name now
    state = folded(_frozen(None, opinions=opinions), registry).state
    assert (state.class_id, state.class_unresolved) == (None, True)


def test_a_freeze_records_the_id_of_the_class_it_froze() -> None:
    inp = inputs(opinions=[opinion('adopted_detector', 'car', class_id_hint=1)])
    frozen = freeze_machine_class(inp, REGISTRY, SETTINGS)
    assert frozen is not None
    assert (frozen.class_name, frozen.class_id_hint) == ('car', 1)


# ---- comparisons are by class, not by name -----------------------------------------------------


@pytest.mark.parametrize(
    ('detector', 'sampled', 'registry', 'outcome'),
    [
        # both said the old name of the class the person then chose
        ('car', 'car', _registry(RENAMED, TRUCK), 'agree'),
        ('truck', 'car', _registry(RENAMED, TRUCK), 'detector_wrong'),
        # the old name is held by a new class now: a bare ``car`` means that one
        ('car', 'automobile', _registry(RENAMED, _class(9, 'car')), 'detector_wrong'),
    ],
)
def test_an_audit_judges_by_class_after_a_rename(
    detector: str, sampled: str, registry: RegistrySnapshot, outcome: str
) -> None:
    log = Log()
    log.add(cb.audit_sample(VIEW, batch_id='b', label_name=sampled, label_source='vlm', op_id='a'))
    log.add(cb.label(VIEW, class_name='automobile', class_id_hint=1, op_id='h'))
    inp = inputs(log.claims, detections=(detection(class_name=detector),))
    state = folded(inp, registry).state
    assert state.audit_outcome == outcome


@pytest.mark.parametrize(
    ('target', 'answer', 'hint', 'suggested'),
    [
        ('car', 'automobile', 1, None),  # the same class under its two names
        ('automobile', 'car', 1, None),
        ('car', 'truck', 2, 'truck'),
        ('car', 'lorry', None, 'lorry'),  # no class of that name: the answer as given
        ('truck', 'car', 1, 'automobile'),  # another class, by the name it has now
    ],
)
def test_a_vlm_answer_naming_the_targets_own_class_is_no_suggestion(
    target: str, answer: str, hint: int | None, suggested: str | None
) -> None:
    opinions = [
        opinion('open_vocab_target', target, at=1, class_id_hint=2 if target == 'truck' else 1),
        opinion('vlm', answer, at=2, class_id_hint=hint),
    ]
    state = folded(inputs(opinions=opinions), _registry(RENAMED, TRUCK)).state
    assert state.vlm_suggestion_name == suggested


@pytest.mark.parametrize(
    'registry',
    [
        _registry(_class(1, 'car'), TRUCK),
        _registry(RENAMED, TRUCK),
        _registry(RENAMED, TRUCK, _class(9, 'car')),  # a new class takes the old name
    ],
    ids=['before', 'renamed', 'renamed-and-reused'],
)
def test_a_dismissed_name_only_suggestion_stays_dismissed_through_a_rename(
    registry: RegistrySnapshot,
) -> None:
    log = Log()
    log.add(cb.vlm_dismiss(VIEW, class_name='car', class_id_hint=None, op_id='o'))
    opinions = [
        opinion('open_vocab_target', 'truck', class_id_hint=2),
        opinion('vlm', 'car', class_id_hint=1),
    ]
    state = folded(inputs(log.claims, opinions=opinions), registry).state
    assert state.vlm_suggestion_dismissed is True


def test_a_dismissed_suggestion_stays_dismissed_when_its_class_is_merged() -> None:
    log = Log()
    log.add(cb.vlm_dismiss(VIEW, class_name='car', class_id_hint=9, op_id='o'))
    registry = _registry(_class(9, 'car', into=1), _class(1, 'automobile'), TRUCK)
    opinions = [opinion('vlm', 'car', class_id_hint=9)]
    state = folded(inputs(log.claims, opinions=opinions), registry).state
    assert (state.vlm_suggestion_name, state.vlm_suggestion_dismissed) == ('automobile', True)


def test_a_dismissal_of_one_suggestion_does_not_hide_another() -> None:
    log = Log()
    log.add(cb.vlm_dismiss(VIEW, class_name='car', class_id_hint=None, op_id='o'))
    opinions = [
        opinion('open_vocab_target', 'truck', class_id_hint=2),
        opinion('vlm', 'bus', class_id_hint=3),
    ]
    registry = _registry(RENAMED, TRUCK, _class(3, 'bus'))
    state = folded(inputs(log.claims, opinions=opinions), registry).state
    assert (state.vlm_suggestion_name, state.vlm_suggestion_dismissed) == ('bus', False)


# ---- undo ------------------------------------------------------------------------------------


def _undo_of_the_second(log: Log, registry: RegistrySnapshot, **kw: Any) -> UndoOutcome:
    seen = SimpleNamespace(inputs=inputs(log.claims, **kw))
    context = SimpleNamespace(settings=SETTINGS)
    return _outcome_of(cast('Any', seen), 'b', registry, cast('Any', context))


def test_an_undo_restores_a_label_of_a_class_renamed_since() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='a'))
    log.add(cb.label(VIEW, class_name='truck', class_id_hint=2, op_id='b'))
    assert _undo_of_the_second(log, _registry(RENAMED, TRUCK)) is UndoOutcome.RESTORED


def test_an_undo_to_a_machine_class_that_is_gone_keeps_the_label() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='truck', class_id_hint=2, op_id='b'))
    opinions = (opinion('adopted_detector', 'car', class_id_hint=1),)
    outcome = _undo_of_the_second(log, _registry(TRUCK), opinions=opinions)
    assert outcome is UndoOutcome.KEPT_STALE_CLASS


# ---- seeded histories ------------------------------------------------------------------------


def _renamed_registry(variant: str) -> RegistrySnapshot:
    """Every class of the fold world renamed (``alone``), renamed twice (``chain``) or renamed and
    renamed back (``back``)."""
    names = {
        'alone': lambda n: (f'{n}_new', (n,)),
        'chain': lambda n: (f'{n}_newer', (n, f'{n}_new')),
        'back': lambda n: (n, (f'{n}_new',)),
    }[variant]
    renamed = []
    for c in REGISTRY.classes:
        name, former = names(c.name)
        renamed.append(RegistryClass(c.class_id, name, former_keys=former))
    return RegistrySnapshot(tuple(renamed))


def _seeded_item(seed: int) -> ItemInputs:
    """A history of an audited item: people and machines in turn, each machine answer carrying the
    id of the class it named."""
    rng = random.Random(seed)
    world = FoldWorld('van' if seed % 2 else None)
    world.log.add(
        cb.audit_sample(
            world.view(), batch_id='a', label_name=CLASS_NAMES[seed % 4], label_source='vlm',
            op_id='audit',
        )
    )  # fmt: skip
    imported = False
    for _ in range(14):
        act = random_act(rng, machine_share=0.5)
        if act[0] == 'region_write' or (act[0] == 'import_label' and imported):
            continue
        imported = imported or act[0] == 'import_label'
        with contextlib.suppress(RefusedError):
            world.apply(act)
    inp = world.inputs()
    hinted = tuple(
        dataclasses.replace(o, class_id_hint=IDS.get(o.class_name or '')) for o in inp.opinions
    )
    return dataclasses.replace(inp, opinions=hinted)


def _by_class(inp: ItemInputs, registry: RegistrySnapshot) -> tuple[Any, ...]:
    """The whole folded item, every class name in it replaced by the id of the class it means."""
    fold = fold_item(inp, registry, SETTINGS)
    assert fold is not None

    def meant(name: str | None) -> str | None:
        found = None if name is None else registry.class_of_label(name)
        return name if found is None else f'#{found.class_id}'

    state = dataclasses.replace(
        fold.state,
        class_name=meant(fold.state.class_name),
        vlm_suggestion_name=meant(fold.state.vlm_suggestion_name),
    )
    return state, fold.boxes


SEEDED = range(400)


@pytest.mark.parametrize('seed', SEEDED)
def test_a_rename_changes_nothing_but_the_names_of_a_seeded_item(seed: int) -> None:
    inp = _seeded_item(seed)
    before = _by_class(inp, REGISTRY)
    for variant in ('alone', 'chain', 'back'):
        assert _by_class(inp, _renamed_registry(variant)) == before, variant


@pytest.mark.parametrize('seed', SEEDED)
def test_no_item_with_an_id_changes_class_when_every_old_name_is_taken(seed: int) -> None:
    inp = _seeded_item(seed)
    taken = RegistrySnapshot(
        _renamed_registry('alone').classes
        + tuple(RegistryClass(100 + c.class_id, c.name) for c in REGISTRY.classes)
    )
    before, after = (fold_item(inp, r, SETTINGS) for r in (REGISTRY, taken))
    assert before is not None
    assert after is not None
    decided = ('class_id', 'class_validated', 'class_unresolved', 'label_locked')
    assert [getattr(after.state, f) for f in decided] == [getattr(before.state, f) for f in decided]


def test_the_seeded_items_cover_what_a_rename_could_change() -> None:
    states = [folded(_seeded_item(seed)).state for seed in SEEDED]
    assert any(s.vlm_suggestion_dismissed and s.vlm_suggestion_class_id is None for s in states)
    assert any(s.audit_outcome is not None for s in states)
    assert any(s.class_validated for s in states)
    assert any(s.holdout for s in states)


# ---- the rename records the old name --------------------------------------------------------


class _Session:
    @asynccontextmanager
    async def begin_nested(self):
        yield

    async def execute(self, _statement: Any) -> None:
        return None


@pytest.mark.parametrize(
    ('change', 'recorded'),
    [
        ({'name': 'Automobile'}, [(1, 'car', 'car', 'automobile')]),
        ({'name': 'Car'}, []),  # same key: a spelling is no former name
        ({'group': 'road'}, []),
    ],
)
def test_update_class_records_the_name_it_replaces(
    monkeypatch: pytest.MonkeyPatch, change: dict[str, Any], recorded: list[tuple[Any, ...]]
) -> None:
    calls: list[tuple[Any, ...]] = []
    row = SimpleNamespace(class_id=1, name='car', name_key='car')

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def fetch(*_a: Any, **_k: Any) -> Any:
        return row

    async def record(_s: Any, _p: Any, class_id: int, *, old_name, old_slug, new_slug) -> None:
        calls.append((class_id, old_name, old_slug, new_slug))

    for name in ('_lock', '_bump', 'find_by_name'):
        monkeypatch.setattr(repo, name, nothing)
    monkeypatch.setattr(repo, '_fetch', fetch)
    monkeypatch.setattr(repo, 'get_class', fetch)
    monkeypatch.setattr(repo.class_former_names, 'record_rename', record)
    asyncio.run(repo.update_class(cast('Any', _Session()), uuid.UUID(int=1), 1, **change))
    assert calls == recorded
