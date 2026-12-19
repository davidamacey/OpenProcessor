"""``head_of`` parses a version's ``model.json`` once and still sees a model that was replaced or removed; stored
settings are held against the head when a plan is built."""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING

import pytest

from src.config.projects import PROJECT_SLUG_MAX_LEN, new_project_names
from src.domain.suppression import SuppressionRefusedError, SuppressionSettings
from src.services.models import suppression as service
from src.services.models.model_repository import checked_model_name
from tests._suppression_fake import NMS, TOPK, write_model


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    service._parsed_head.cache_clear()
    return tmp_path


@pytest.fixture
def parses(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real = json.loads

    def counting(text: str) -> object:
        seen.append(text)
        return real(text)

    monkeypatch.setattr(service.json, 'loads', counting)
    return seen


@pytest.mark.asyncio
async def test_a_model_is_read_and_parsed_once_however_many_requests_ask(
    repo: Path, parses: list[str]
) -> None:
    write_model(repo, 'det', NMS)
    heads = [await service.head_of('det') for _ in range(5)]
    assert all(h == heads[0] for h in heads)
    assert heads[0].has_nms is True
    assert len(parses) == 1


@pytest.mark.asyncio
async def test_a_model_a_hyphenated_project_promoted_is_read(repo: Path) -> None:
    """RR11: ``acc-r3__acc_acc_r3`` was refused by the export's slug rule and /detect answered 500."""
    name = f'{new_project_names("acc-r3").model_prefix}acc_acc_r3'
    write_model(repo, name, NMS)
    assert (await service.head_of(name)).has_nms is True


@pytest.mark.asyncio
@pytest.mark.parametrize('name', ['../det', 'a/b', '', '.hidden', 'Det', 'x' * 129])
async def test_a_name_no_model_can_have_is_not_found_not_a_crash(repo: Path, name: str) -> None:
    with pytest.raises(service.ModelHeadError) as refused:
        await service.head_of(name)
    assert refused.value.code == 'model_not_found'


def test_the_longest_promoted_name_is_a_repository_name() -> None:
    """The promote's name (64 characters) under the longest project slug, with hyphens."""
    slug = 'a' + '-b' * ((PROJECT_SLUG_MAX_LEN - 1) // 2)
    assert len(slug) <= PROJECT_SLUG_MAX_LEN
    name = f'{new_project_names(slug).model_prefix}my-model_' + 'x' * 55
    assert checked_model_name(name) == name


@pytest.mark.asyncio
async def test_a_model_deleted_and_uploaded_again_at_the_same_version_is_read_again(
    repo: Path, parses: list[str]
) -> None:
    write_model(repo, 'det', NMS)
    assert (await service.head_of('det')).has_nms is True
    shutil.rmtree(repo / 'det')
    with pytest.raises(service.ModelHeadError) as gone:
        await service.head_of('det')
    assert gone.value.code == 'model_not_found'
    write_model(repo, 'det', TOPK)
    assert (await service.head_of('det')).has_nms is False
    assert len(parses) == 2


@pytest.mark.asyncio
async def test_a_new_version_is_read_and_the_served_one_is_the_highest(
    repo: Path, parses: list[str]
) -> None:
    write_model(repo, 'det', NMS)
    assert (await service.head_of('det')).has_nms is True
    second = repo / 'det' / '2'
    second.mkdir()
    (second / 'model.json').write_text(
        json.dumps({'task': 'detect', 'spec': {'postprocess': TOPK}})
    )
    assert (await service.head_of('det')).has_nms is False
    assert len(parses) == 2


@pytest.mark.asyncio
async def test_a_stored_iou_on_a_model_that_became_a_top_k_head_is_refused_naming_the_field(
    repo: Path,
) -> None:
    write_model(repo, 'was_nms', TOPK)
    write_model(repo, 'still_nms', NMS)
    with pytest.raises(SuppressionRefusedError, match='iou') as refused:
        await service.refuse_stored_unusable(
            {
                'still_nms': SuppressionSettings(iou=0.4, agnostic=True),
                'was_nms': SuppressionSettings(conf=0.3, iou=0.4),
            }
        )
    assert refused.value.field == 'iou'
    assert 'was_nms' in str(refused.value)


@pytest.mark.asyncio
async def test_the_settings_a_head_can_take_and_a_model_not_served_pass(
    repo: Path,
) -> None:  # smoke: the settings a head can take and a model not served pass
    write_model(repo, 'top_k', TOPK)
    await service.refuse_stored_unusable(
        {
            'top_k': SuppressionSettings(conf=0.3, max_det=10),
            'nowhere': SuppressionSettings(iou=0.4),
        }
    )
