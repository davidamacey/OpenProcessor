"""What the readers ask the registry for: the item vector field, the excludes."""

from __future__ import annotations

import pytest
from _embedding_registry_fake import new_space

from src.config.cluster_profile import default_profile_body
from src.domain.embedding_spaces import EmbeddingSpaceError, Target
from src.services.embedding_spaces import readers


@pytest.mark.asyncio
async def test_the_default_project_reads_the_zero_six_fields() -> None:
    assert await readers.item_vector_field() == 'pe_embedding'


@pytest.mark.asyncio
async def test_a_flipped_primary_moves_every_reader_to_the_new_field(embedding_registry) -> None:
    embedding_registry.add(new_space(Target.ITEM, 'mobileclip2_s2'), primary=True)
    assert await readers.item_vector_field() == 'vec_mobileclip2_s2_v1'


@pytest.mark.asyncio
async def test_a_project_without_a_primary_space_refuses(embedding_registry) -> None:
    embedding_registry.primary.pop(Target.ITEM)
    with pytest.raises(EmbeddingSpaceError) as excinfo:
        await readers.item_vector_field()
    assert excinfo.value.code == 'embedding_space_not_found'


def test_the_default_cluster_profile_names_the_space_it_clusters() -> None:
    body = default_profile_body('item', 'vec_x_v1')
    assert body['embedding_field'] == 'vec_x_v1'
    assert default_profile_body('item', 'pe_embedding')['embedding_field'] == 'pe_embedding'


@pytest.mark.asyncio
async def test_the_box_limit_is_the_configured_value_and_not_lowered_by_box_spaces(
    embedding_registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.config.curation_accessors as curation_config_mod

    assert await readers.max_boxes_per_write() == 74
    embedding_registry.add(new_space(Target.BOX, 'mobileclip2_s2'))
    embedding_registry.add(new_space(Target.BOX, 'other_model'))
    assert await readers.max_boxes_per_write() == 74
    monkeypatch.setenv('OP_REGION_MAX_BOXES_PER_WRITE', '30')
    monkeypatch.setattr(curation_config_mod, '_default_curation_config', None)
    assert await readers.max_boxes_per_write() == 30
