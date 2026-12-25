"""A detector label feeds the class that had it: after a rename, ingest gives the item the renamed
class and creates none under the old name (plan ``docs/design/class_rename_resolution_plan.md``)."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from _class_registry_fake import InMemoryRegistry

from curation.ingest_fakes import FakeClassRegistry, _FakeClassEntry
from src.db.repos import classes as classes_repo
from src.domain.results import RegistryClass, RegistrySnapshot
from src.services.curation import detector_class_map, open_vocab_run
from src.services.curation.ingest_items import IngestItemsMixin
from src.services.curation.item_doc import DetectedItem
from src.services.library.video import analyse_ports, send_stills


if TYPE_CHECKING:
    from collections.abc import Sequence


RENAMED = _FakeClassEntry(1, 'automobile', former_names=['car'])

# registry -> (the class the detector label 'car' gets, the class names ingest asks to create)
CASES = {
    'renamed': ([RENAMED], (1, 'automobile'), []),
    'a-new-class-holds-the-name': ([RENAMED, _FakeClassEntry(9, 'car')], (9, 'car'), []),
    'renamed-then-merged': (
        [
            _FakeClassEntry(1, 'automobile', deprecated=True, merged_into=2, former_names=['car']),
            _FakeClassEntry(2, 'truck'),
        ],
        (2, 'truck'),
        [],
    ),
    'renamed-then-deprecated': (
        [_FakeClassEntry(1, 'automobile', deprecated=True, former_names=['car'])],
        None,
        [],
    ),
    'two-former-owners': (
        [RENAMED, _FakeClassEntry(2, 'vehicle', former_names=['car'])],
        (7, 'car'),
        ['car'],
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize('case', CASES)
async def test_a_detector_label_after_a_rename(case: str) -> None:
    entries, meant, created = CASES[case]
    asked: list[str] = []

    async def ensure(wanted: Sequence[tuple[str, str]]) -> dict[str, tuple[int, str]]:
        asked.extend(name for name, _label in wanted)
        return {name: (7, name) for name, _label in wanted}

    service = IngestItemsMixin()
    service.registry = cast('Any', FakeClassRegistry(entries))
    service.policy = cast(
        'Any', SimpleNamespace(detect=SimpleNamespace(class_resolution='by_name'))
    )
    service.profile = cast('Any', SimpleNamespace(name='primary'))
    service.ensured_classes = {}
    service.class_ensurer = ensure
    item = DetectedItem((0.0, 0.0, 9.0, 9.0), 0.9, proposal_name='car')

    errors = await service.resolve_classes([[item]])

    assert errors == [None]
    assert asked == created
    assert (None if item.class_id is None else (item.class_id, item.class_name)) == meant


def _renamed_and_retired() -> InMemoryRegistry:
    """``automobile`` was ``car``; ``human`` was ``person`` and is retired."""
    registry = InMemoryRegistry()
    registry.seed(['automobile'], former_names=['car'])
    registry.seed(['human'], former_names=['person'], deprecated=True)
    return registry


@pytest.mark.asyncio
async def test_the_detector_classes_of_a_writer_make_nothing_under_a_former_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _renamed_and_retired()
    monkeypatch.setattr(detector_class_map, 'get_class_registry', lambda: registry)

    classes = await detector_class_map.ensure_detector_classes(
        [('car', 'car'), ('person', 'person'), ('boat', 'boat')]
    )

    assert classes == {'car': (0, 'automobile'), 'boat': (2, 'boat')}
    assert [c.class_name for c in registry.load().classes] == ['automobile', 'human', 'boat']


@pytest.mark.asyncio
async def test_a_stored_open_vocabulary_target_does_not_bring_back_a_renamed_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _renamed_and_retired()
    monkeypatch.setattr(open_vocab_run, 'get_class_registry', lambda: registry)

    classes = await open_vocab_run.resolve_target_classes(['car', 'person'])

    assert {n: (c.class_id, c.class_name) for n, c in classes.items()} == {'car': (0, 'automobile')}
    assert [c.class_name for c in registry.load().classes] == ['automobile', 'human']


def test_a_sent_still_keeps_the_label_of_a_retired_class_as_its_proposal() -> None:
    box = SimpleNamespace(
        analyser_id=1,
        analyser_name='primary',
        analyser_version='1',
        source='detector',
        class_name='person',
        box=(0.1, 0.1, 0.5, 0.5),
        score=0.9,
        keypoints=None,
        mask_polygon=None,
        track_no=None,
    )

    [item] = send_stills._items(cast('Any', SimpleNamespace(boxes=[box])), {}, 100, 100)

    assert (item.class_id, item.class_name, item.proposal_name) == (None, None, 'person')


@pytest.mark.parametrize(
    ('accept_former', 'name', 'answer'),
    [
        (True, 'car', (4, False)),  # the class that had the name
        (True, 'boat', ('new', True)),  # nothing had it
        (False, 'car', ('new', True)),  # a name a person adds is new again
    ],
)
def test_ensure_class_answers_a_former_name_only_when_asked_to(
    monkeypatch: pytest.MonkeyPatch, accept_former: bool, name: str, answer: tuple[Any, bool]
) -> None:
    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def registry(*_a: Any) -> RegistrySnapshot:
        return RegistrySnapshot((RegistryClass(4, 'automobile', former_keys=('car',)),))

    async def get(_session: Any, _project: Any, class_id: int) -> int:
        return class_id

    async def insert(*_a: Any) -> str:
        return 'new'

    monkeypatch.setattr(classes_repo, 'find_by_name', nothing)
    monkeypatch.setattr(classes_repo, '_lock', nothing)
    monkeypatch.setattr(classes_repo, 'load_registry', registry)
    monkeypatch.setattr(classes_repo, 'get_class', get)
    monkeypatch.setattr(classes_repo, '_insert_class', insert)

    got = asyncio.run(
        classes_repo.ensure_class(
            cast('Any', None), uuid.UUID(int=1), name, accept_former=accept_former
        )
    )

    assert got == answer


@pytest.mark.asyncio
async def test_a_tracker_label_of_a_retired_class_keeps_the_engines_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _renamed_and_retired()
    monkeypatch.setattr(detector_class_map, 'get_class_registry', lambda: registry)

    spelled = await analyse_ports._class_names(['Car', 'Person'])

    assert spelled == {'Car': 'automobile', 'Person': 'Person'}
