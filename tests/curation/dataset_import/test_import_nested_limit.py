"""An import never writes onto an item at the nested-document limit (OpenSearch k-NN issue
3623): the image is reported failed with the reason, nothing is truncated, and an undo does not
put such an item back."""

from __future__ import annotations

import pytest

from src.config.region_fields import get_region_fields
from src.domain.nested_limit import NestedLimitError
from src.services.curation.dataset_import.undo import check_reinstate


F = get_region_fields()


def _boxes(n: int) -> list[dict[str, str]]:
    return [{'box_id': f'b{i}'} for i in range(n)]


def test_an_item_at_the_limit_is_not_put_back_by_an_undo() -> None:
    with pytest.raises(NestedLimitError):
        check_reinstate('c1', {F.boxes: _boxes(75)}, F)
    check_reinstate('c1', {F.boxes: _boxes(74)}, F)
