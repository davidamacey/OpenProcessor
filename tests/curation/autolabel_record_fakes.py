"""The record seams of an auto-label run as plain Python, for tests of the flow around them.

``AutolabelRecord`` stands in for what the run reads: the project's items (their class, cluster,
validation and vector), the VLM policy and the budget. The statements themselves (the page, the
count, the sweep rules) are tested where they are written: their text in
``tests/curation/test_autolabel_selection.py``, what they pick and their plans in
``tests/db/test_vlm_work_list_plans.py``. Here the flow is under test: which items are walked, in
which order, and what the run reports.

The fake reads the class and cluster a ``WHERE`` asks for out of its bound values, so a change to how
the filter binds them fails the tests that use it.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

from src.db.queries.item_filter import FilterScope, FilterSql
from src.domain.fold_locks import is_locked_class
from src.services.curation.vlm_policy import VlmPolicy


if TYPE_CHECKING:
    import pytest

PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
VECTOR_TABLE = 'vec.v1_i_pe_abc'
_CLASS = re.compile(r's\.class_id = ANY\(CAST\(:(\w+) AS integer\[\]\)\)')
_CLUSTER = re.compile(r'm\.cluster_uid = ANY\(CAST\(:(\w+) AS uuid\[\]\)\)')


@dataclass
class Item:
    key: int
    crop_id: str
    class_id: int | None = None
    cluster_uid: uuid.UUID | None = None
    class_source: str | None = 'item_proposal'
    validated: bool = False
    holdout: bool = False
    excluded: bool = False
    embedded: bool = True
    swept_out: bool = False
    """Left out of the global sweep by its rules (a confident classifier, an empty answer...)."""

    @property
    def eligible(self) -> bool:
        """What ``vlm_work.eligible_sql`` says on the columns: not validated, not excluded, class not
        locked (the same predicate as the folded state's, ``fold_locks.is_locked_class``)."""
        locked = is_locked_class(
            class_source=self.class_source, class_validated=self.validated, holdout=self.holdout
        )
        return not (self.validated or self.excluded or locked)


@dataclass
class AutolabelRecord:
    """Items by class: ``AutolabelRecord({3: ['a', 'b'], 7: ['c']})`` is three plain items."""

    by_class: dict[int | None, list[str]] = field(default_factory=dict)
    items: list[Item] = field(default_factory=list)
    policy: VlmPolicy = field(default_factory=lambda: VlmPolicy(scope='all'))
    budget: int | None = None
    wheres: list[FilterSql] = field(default_factory=list)
    pages: list[tuple[int, int]] = field(default_factory=list)
    """``(after_key, limit)`` of every page read."""

    def __post_init__(self) -> None:
        for class_id, crops in self.by_class.items():
            for crop_id in crops:
                self.items.append(Item(len(self.items) + 1, crop_id, class_id))

    def _class_of(self, where: FilterSql) -> list[int] | None:
        found = _CLASS.search(where.where)
        return list(cast('list[int]', where.params[found.group(1)])) if found else None

    def _cluster_of(self, where: FilterSql) -> list[str] | None:
        found = _CLUSTER.search(where.where)
        return list(cast('list[str]', where.params[found.group(1)])) if found else None

    def _match(self, where: FilterSql, *, eligible: bool) -> list[Item]:
        classes, clusters = self._class_of(where), self._cluster_of(where)
        sweep = 'al_skip_conf' in where.params
        out = []
        for item in self.items:
            if eligible and not item.eligible:
                continue
            if not eligible and item.validated:
                continue
            if classes is not None and item.class_id not in classes:
                continue
            if clusters is not None and str(item.cluster_uid) not in clusters:
                continue
            if f'FROM {VECTOR_TABLE}' in where.where and not item.embedded:
                continue
            if sweep and item.swept_out:
                continue
            out.append(item)
        return sorted(out, key=lambda i: i.key)

    async def page(
        self, _session: Any, _project: Any, *, where: FilterSql, after_key: int, limit: int
    ) -> list[tuple[int, str]]:
        self.wheres.append(where)
        self.pages.append((after_key, limit))
        rows = [i for i in self._match(where, eligible=True) if i.key > after_key]
        return [(i.key, i.crop_id) for i in rows[:limit]]

    async def count(
        self, _session: Any, _project: Any, *, where: FilterSql, eligible: bool = True
    ) -> int:
        return len(self._match(where, eligible=eligible))

    def install(self, monkeypatch: pytest.MonkeyPatch) -> AutolabelRecord:
        """Replace the seams of ``selection`` and the run's health snapshot; returns ``self``."""
        from src.services.curation import auto_label_run
        from src.services.curation.autolabel import selection

        async def read(call: Any) -> Any:
            return await call(object(), PROJECT)

        async def resolve_scope(_session: Any, _project: Any, f: Any) -> FilterScope:
            return FilterScope(
                class_id_family=() if f.class_id is None else (f.class_id,),
                class_family=(3,) if f.class_names else (),
                item_vector_table=VECTOR_TABLE,
                item_space_id=uuid.UUID(int=7),
            )

        async def budget_left(*_a: Any, **_k: Any) -> int | None:
            return self.budget

        async def policy() -> VlmPolicy:
            return self.policy

        monkeypatch.setattr(selection, '_read', read)
        monkeypatch.setattr(selection, 'resolve_scope', resolve_scope)
        monkeypatch.setattr(selection, 'get_vlm_policy', policy)
        monkeypatch.setattr(selection, 'budget_left', budget_left)
        monkeypatch.setattr(selection.vlm_work, 'autolabel_page', self.page)
        monkeypatch.setattr(selection.vlm_work, 'autolabel_count', self.count)
        monkeypatch.setattr(auto_label_run, 'pipeline_health_snapshot', AsyncMock(return_value={}))
        return self
