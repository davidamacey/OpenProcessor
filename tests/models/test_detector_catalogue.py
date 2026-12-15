"""The detector catalogue (plan 22, card PD2): the box detectors the bound project may name, for photos and video.

The model repository is a real folder (a manifest and a ``labels.txt`` per model, read by the code under test); the engine's
index, the deployment's model rows and the promotion registry are fixed answers. The allowed set is fail closed: a model
that is in the repository but in none of the three allowed sets (the deployment's, the project's own promotions, the
promotions shared with it) is never listed.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import pytest
from _curation_app import mark_config_store_loaded
from _detector_repo import write_detector

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.config.settings import TritonModelConfig
from src.domain.class_registry import ClassRegistryFile, RegistryClassEntry
from src.services.models import detector_catalogue as catalogue_module
from src.services.models.detector_catalogue import (
    MAX_OFFERED_DETECTORS,
    ModelUnreadableError,
    detector_catalogue,
)
from src.services.models.model_control import ModelControlService
from src.utils.class_names import clear_class_name_cache
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.asyncio

DEFAULT = 'video_default'


class World:
    """A model repository folder, the engine's index over it and the deployment's rows."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.index: list[dict[str, str]] = []
        self.index_down = False
        self.deployment: dict[str, str] = {}

    def add(
        self,
        name: str,
        labels: tuple[str, ...] = ('car',),
        *,
        task: str = 'detect',
        size: int = 640,
        indexed: bool = True,
        state: str = 'READY',
    ) -> None:
        write_detector(self.root, name, labels, task=task, size=size)
        if indexed:
            self.index.append({'name': name, 'version': '1', 'state': state})


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    from src.services.config_store.store import reset_config_stores
    from src.services.detection import profile_registry

    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    monkeypatch.setenv('OP_VIDEO_OBJECT_MODEL', DEFAULT)
    monkeypatch.setattr(TritonModelConfig, 'YOLO_MODEL', 'photo_default')
    clear_class_name_cache()
    reset_config_stores()
    mark_config_store_loaded()
    profile_registry._reset_registry_for_tests()
    found = World(tmp_path)

    async def deployment_models() -> dict[str, str]:
        return dict(found.deployment)

    async def repository_index(_self: object) -> list[dict[str, str]]:
        if found.index_down:
            raise UpstreamError('frame_engine', 'engine_unavailable')
        return list(found.index)

    monkeypatch.setattr(catalogue_module, 'deployment_models', deployment_models)
    monkeypatch.setattr(ModelControlService, 'get_repository_index', repository_index)
    yield found
    clear_class_name_cache()
    reset_config_stores()
    profile_registry._reset_registry_for_tests()


def _names(catalogue: Any) -> list[str]:
    return [e.name for e in catalogue.entries]


async def test_an_uploaded_detector_is_offered_with_its_classes_in_id_order(world: World) -> None:
    world.add('plates_v1', ('plate', 'car'), size=1280)
    world.deployment['plates_v1'] = 'uploaded'

    entry = (await detector_catalogue(include_shared=False)).entries[0]

    assert (entry.name, entry.source, entry.owner_project) == ('plates_v1', 'uploaded', None)
    assert entry.class_names == ('plate', 'car')
    assert (entry.input_size, entry.ready, entry.state) == (1280, True, 'READY')


async def test_the_names_the_settings_use_are_shipped_and_the_video_default_is_first(
    world: World,
) -> None:
    world.add('aaa_uploaded')
    world.deployment['aaa_uploaded'] = 'uploaded'
    world.add('photo_default')
    world.add(DEFAULT)

    catalogue = await detector_catalogue(include_shared=False)

    assert _names(catalogue) == [DEFAULT, 'aaa_uploaded', 'photo_default']
    sources = {e.name: e.source for e in catalogue.entries}
    assert sources == {DEFAULT: 'shipped', 'aaa_uploaded': 'uploaded', 'photo_default': 'shipped'}


async def test_a_repository_model_in_no_allowed_set_is_never_listed(world: World) -> None:
    for stray in ('clip_encoder', 'ocr_reader', 'face_model', 'unknown_folder'):
        world.add(stray)
    world.add(DEFAULT)

    assert _names(await detector_catalogue(include_shared=True)) == [DEFAULT]


async def test_another_projects_unshared_promotion_is_not_offered_and_a_shared_one_only_when_asked(
    world: World, model_registry_fake: Any
) -> None:
    for name in ('own__det', 'other__private', 'other__shared'):
        world.add(name)
    model_registry_fake.promote('own__det', owner='default')
    model_registry_fake.promote('other__private', owner='other')
    model_registry_fake.promote('other__shared', owner='other', shared_with=['default'])

    own_only = await detector_catalogue(include_shared=False)
    with_shared = await detector_catalogue(include_shared=True)

    assert _names(own_only) == ['own__det']
    assert own_only.entries[0].source == 'promoted'
    assert _names(with_shared) == ['other__shared', 'own__det']
    shared = with_shared.entries[0]
    assert (shared.source, shared.owner_project) == ('shared', 'other')


async def test_a_model_of_another_task_is_not_listed_but_is_known_as_not_a_detector(
    world: World,
) -> None:
    world.add(DEFAULT)
    world.add('photo_default', task='pose')

    catalogue = await detector_catalogue(include_shared=False)

    assert _names(catalogue) == [DEFAULT]
    assert catalogue.not_detect == {'photo_default'}


async def test_a_model_the_engine_does_not_list_is_not_offered(world: World) -> None:
    world.add(DEFAULT)
    world.add('photo_default', indexed=False)

    assert _names(await detector_catalogue(include_shared=False)) == [DEFAULT]


async def test_a_name_with_no_folder_in_the_repository_is_not_offered(world: World) -> None:
    world.add(DEFAULT)
    world.deployment['ghost'] = 'uploaded'

    assert _names(await detector_catalogue(include_shared=False)) == [DEFAULT]


async def test_an_engine_that_cannot_answer_leaves_the_state_unknown_not_the_list_empty(
    world: World,
) -> None:
    world.add(DEFAULT)
    world.index_down = True

    entry = (await detector_catalogue(include_shared=False)).entries[0]

    assert (entry.name, entry.state, entry.ready) == (DEFAULT, None, False)


async def test_a_manifest_that_cannot_be_read_refuses_naming_the_model(world: World) -> None:
    world.add(DEFAULT)
    (world.root / DEFAULT / '1' / 'model.json').write_text('{not json', encoding='utf-8')

    with pytest.raises(ModelUnreadableError) as err:
        await detector_catalogue(include_shared=False)

    assert err.value.model == DEFAULT


async def test_a_name_that_is_not_a_model_name_is_not_offered(world: World) -> None:
    world.add(DEFAULT)
    world.deployment['../escape'] = 'uploaded'

    assert _names(await detector_catalogue(include_shared=False)) == [DEFAULT]


async def test_more_than_the_bound_are_cut_with_the_default_first_and_the_cut_said(
    world: World,
) -> None:
    for i in range(MAX_OFFERED_DETECTORS + 1):
        name = f'up{i:03d}'
        world.add(name)
        world.deployment[name] = 'uploaded'
    world.add(DEFAULT)

    catalogue = await detector_catalogue(include_shared=False)

    assert len(catalogue.entries) == MAX_OFFERED_DETECTORS == 64
    assert catalogue.entries[0].name == DEFAULT
    assert catalogue.more_not_listed is True


async def test_exactly_the_bound_is_listed_whole(world: World) -> None:
    for i in range(MAX_OFFERED_DETECTORS):
        name = f'up{i:03d}'
        world.add(name)
        world.deployment[name] = 'uploaded'

    catalogue = await detector_catalogue(include_shared=False)

    assert len(catalogue.entries) == MAX_OFFERED_DETECTORS
    assert catalogue.more_not_listed is False


@pytest.mark.parametrize('kind', ['workspace', 'library'])
async def test_a_library_is_offered_the_same_uploaded_detector_as_a_workspace(
    world: World, kind: Literal['workspace', 'library']
) -> None:
    world.add('plates_v1', ('plate',))
    world.deployment['plates_v1'] = 'uploaded'
    record = replace(new_project_record('bound-one', base_curation_config()), kind=kind)

    with bind_project(record):
        mark_config_store_loaded()
        catalogue = await detector_catalogue(include_shared=True)

    assert _names(catalogue) == ['plates_v1']
    assert catalogue.entries[0].class_names == ('plate',)


def _registry(*names: str) -> ClassRegistryFile:
    return ClassRegistryFile(
        classes=[RegistryClassEntry(class_id=10 + i, class_name=n) for i, n in enumerate(names)]
    )


async def test_two_detectors_with_the_same_names_in_other_orders_feed_the_same_registry_classes(
    world: World,
) -> None:
    from src.config import DetectionProfile
    from src.services.curation.detector_class_map import registry_class_for
    from src.services.curation.ingest_policy import registry_name_index

    world.add('order_a', ('car', 'truck', 'bus'))
    world.add('order_b', ('bus', 'car', 'truck'))
    by_name = registry_name_index(_registry('car', 'truck', 'bus'))

    def mapped(model: str) -> list[tuple[int, str] | None]:
        profile = DetectionProfile(name='item', detector_model=model)
        return [registry_class_for(profile, i, by_name) for i in range(3)]

    # box ids 0, 1, 2 mean other things in the two models; the registry class is the one of the NAME
    assert [m[1] for m in mapped('order_a') if m] == ['car', 'truck', 'bus']
    assert [m[1] for m in mapped('order_b') if m] == ['bus', 'car', 'truck']
    assert dict(zip(['car', 'truck', 'bus'], mapped('order_a'), strict=True)) == {
        m[1]: m for m in mapped('order_b') if m
    }


async def test_a_plate_class_at_id_zero_and_at_id_three_both_feed_the_plate_class(
    world: World,
) -> None:
    from src.config import DetectionProfile
    from src.services.curation.detector_class_map import registry_class_for
    from src.services.curation.ingest_policy import registry_name_index

    world.add('plates_only', ('plate',))
    world.add('plates_late', ('car', 'truck', 'bus', 'plate'))
    by_name = registry_name_index(_registry('car', 'plate'))

    first = registry_class_for(DetectionProfile(name='a', detector_model='plates_only'), 0, by_name)
    late = registry_class_for(DetectionProfile(name='b', detector_model='plates_late'), 3, by_name)

    assert first == late == (11, 'plate')
