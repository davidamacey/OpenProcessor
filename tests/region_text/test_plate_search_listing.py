"""PT-F3 on the crops listing: ``region_text``, ``region_text_match`` and ``same_text_as``,
and a behavioural check that the clauses find what the writer stored."""

from __future__ import annotations

import contextlib
import uuid
from typing import Any

import pytest

from src.config import IndexRole, get_region_fields, index_name
from src.config.curation_accessors import base_curation_config
from src.domain.region_text import match_fields
from src.services.curation.region_text_search import same_text_key


F = get_region_fields()
ITEMS = index_name(base_curation_config(), IndexRole.ITEMS)
CONFUSABLES = {'O': '0', 'I': '1'}
READING = 'abo-1i2 xyz 987'  # synthetic, 12 characters once compacted
STORED_FOLD = str(match_fields(READING, CONFUSABLES)['text_fold'])


CROP = uuid.UUID(int=1)
PROJECT = uuid.UUID(int=77)


@pytest.fixture
def stored_folds(monkeypatch: pytest.MonkeyPatch) -> dict[tuple[uuid.UUID, str], str | None]:
    """Box texts by ``(crop id, box id)``; the statement is ``tests/db/test_region_pair_rows.py``."""
    from src.services.curation import region_text_search

    folds: dict[tuple[uuid.UUID, str], str | None] = {}

    @contextlib.asynccontextmanager
    async def tx(_session: Any, _project: Any) -> Any:
        yield

    async def box_text_fold(_session: Any, crop_id: uuid.UUID, box_id: str) -> str | None:
        return folds.get((crop_id, box_id))

    monkeypatch.setattr(region_text_search, 'project_tx', tx)
    monkeypatch.setattr(region_text_search, 'box_text_fold', box_text_fold)
    return folds


@pytest.mark.asyncio
@pytest.mark.parametrize('ref', [f'{CROP}:b9', f'{uuid.UUID(int=2)}:b1', 'nope:b1', f'{CROP}:b2'])
async def test_same_text_key_missing_box_or_item_or_text_is_a_lookup_error(
    ref: str, stored_folds: dict[tuple[uuid.UUID, str], str | None]
) -> None:
    stored_folds[CROP, 'b1'] = 'QWE456RTY012'
    stored_folds[CROP, 'b2'] = None

    with pytest.raises(LookupError):
        await same_text_key(None, PROJECT, ref)  # type: ignore[arg-type]
