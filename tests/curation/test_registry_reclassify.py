"""The registry-growth reclassification: which unmatched answers resolve, and its operator script.

The reads and writes of the record are the db tests' (``tests/db/test_registry_reclassify.py``); here
the pass runs against stand-ins for its two database seams, so the resolver rules, the dry run and
the command line are checked offline.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from _class_registry_fake import InMemoryRegistry

from src.db.repos.reclassify_reads import UnmatchedLabel
from src.services.curation import registry_reclassify as module
from src.services.curation.registry_reclassify import reclassify_unmatched
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


if TYPE_CHECKING:
    from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK = dataclasses.replace(GENERIC_ITEM_PACK, synonyms={'thingamajig': 'gadget'})
LABELS = [
    UnmatchedLabel('Widget', 'high', 3),  # normalised match
    UnmatchedLabel('thingamajig', 'high', 2),  # synonym match
    UnmatchedLabel('no such thing', 'high', 4),
    UnmatchedLabel('retired', 'high', 1),  # a deprecated class is never a target
    UnmatchedLabel('Widget', 'low', 5),  # low confidence: exact match only
    UnmatchedLabel('widget', 'low', 6),
]


@pytest.fixture
def registry(tmp_path: Path) -> InMemoryRegistry:
    reg = InMemoryRegistry(tmp_path)
    reg.seed_rows(
        [
            {'class_id': 0, 'class_name': 'widget'},
            {'class_id': 1, 'class_name': 'gadget'},
            {'class_id': 2, 'class_name': 'retired', 'deprecated': True},
        ]
    )
    return reg


@pytest.fixture
def seams(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, int]]:
    """The label read and the chunk rewrite replaced; the list records each rewrite."""
    written: list[tuple[str, str, int]] = []
    left = {(lb.raw_label, lb.confidence): lb.items for lb in LABELS}

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    async def labels(_session: Any, _project: Any) -> list[UnmatchedLabel]:
        return LABELS

    async def rewrite(
        label: UnmatchedLabel, class_name: str, class_id: int, _skip: set[int]
    ) -> tuple[int, int]:
        n = left.pop((label.raw_label, label.confidence), 0)
        if n:
            written.append((label.raw_label, class_name, class_id))
        return n, n

    monkeypatch.setattr(module, 'current_project_id', lambda: uuid.uuid4())
    monkeypatch.setattr(module, 'async_session_factory', lambda: session)
    monkeypatch.setattr(module, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(module, 'unmatched_labels', labels)
    monkeypatch.setattr(module, '_rewrite_chunk', rewrite)
    return written


@pytest.mark.asyncio
async def test_apply_promotes_only_resolvable_labels(
    registry: InMemoryRegistry, seams: list[tuple[str, str, int]]
) -> None:
    result = await reclassify_unmatched(registry=registry, pack=PACK, dry_run=False)

    assert sorted(seams) == [
        ('Widget', 'widget', 0),
        ('thingamajig', 'gadget', 1),
        ('widget', 'widget', 0),
    ]
    assert (result.matched, result.converted) == (3 + 2 + 6, 3 + 2 + 6)
    assert result.by_class == {'widget': 9, 'gadget': 2}


@pytest.mark.asyncio
async def test_a_dry_run_counts_without_writing(
    registry: InMemoryRegistry, seams: list[tuple[str, str, int]]
) -> None:
    result = await reclassify_unmatched(registry=registry, pack=PACK)

    assert seams == []
    assert (result.matched, result.converted, result.dry_run) == (11, 0, True)


@pytest.mark.asyncio
async def test_default_pack_resolves_through_the_store_not_the_env_file_default(
    monkeypatch: pytest.MonkeyPatch, registry: InMemoryRegistry, seams: list[tuple[str, str, int]]
) -> None:
    """A caller who passes no ``pack`` gets the config-store-aware :func:`active_prompt_pack`."""
    calls: list[object] = []

    def active(cfg: Any = None) -> Any:
        calls.append(cfg)
        return PACK

    monkeypatch.setattr('src.services.labeling.vlm_prompts.active_prompt_pack', active)

    result = await reclassify_unmatched(registry=registry)

    assert calls, 'active_prompt_pack was never consulted'
    assert result.by_class['gadget'] == 2, 'the pack synonym resolved'


@pytest.mark.asyncio
async def test_a_registry_with_no_active_class_does_nothing(
    tmp_path: Path, seams: list[tuple[str, str, int]]
) -> None:
    reg = InMemoryRegistry(tmp_path)
    reg.seed_rows([{'class_id': 2, 'class_name': 'retired', 'deprecated': True}])

    result = await reclassify_unmatched(registry=reg, pack=PACK, dry_run=False)

    assert (result.labels, result.converted, seams) == (0, 0, [])


def _load_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    path = REPO_ROOT / 'scripts' / 'curation' / 'reclassify_after_registry_growth.py'
    spec = importlib.util.spec_from_file_location('curation_reclassify_cli_test', path)
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    async def without_engine(awaitable: Any, _name: str, **_: Any) -> Any:
        return await awaitable

    monkeypatch.setattr(script, 'run_with_engine', without_engine)
    monkeypatch.setattr(script, 'bind_script_project', lambda _project: None)
    return script


def test_cli_defaults_to_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _load_script(monkeypatch)
    captured: dict[str, Any] = {}

    async def fake_async_main(args: Any) -> int:
        captured['args'] = args
        return 0

    monkeypatch.setattr(script, '_async_main', fake_async_main)
    monkeypatch.setattr(sys, 'argv', ['reclassify_after_registry_growth.py'])
    assert script.main() == 0
    assert captured['args'].dry_run is True


def test_cli_apply_writes_and_a_registry_without_classes_is_refused(
    monkeypatch: pytest.MonkeyPatch, registry: InMemoryRegistry, tmp_path: Path
) -> None:
    script = _load_script(monkeypatch)
    calls: list[bool] = []

    async def reclassify(*, registry: Any, dry_run: bool) -> Any:
        calls.append(dry_run)
        return module.ReclassifyResult(dry_run=dry_run)

    monkeypatch.setattr(script, 'reclassify_unmatched', reclassify)
    monkeypatch.setattr(script, 'get_class_registry', lambda: registry)
    monkeypatch.setattr(sys, 'argv', ['x', '--apply'])
    assert script.main() == 0
    assert calls == [False]

    empty = InMemoryRegistry(tmp_path / 'empty')
    monkeypatch.setattr(script, 'get_class_registry', lambda: empty)
    assert script.main() == 2
    assert calls == [False]


def test_review_router_points_at_the_real_script() -> None:
    """``GET /review/unmatched_terms`` tells operators to run a reclassification script: the
    pointer must name a file that exists."""
    source = (REPO_ROOT / 'src' / 'routers' / 'curation' / 'review_terms.py').read_text()
    ref = 'scripts/curation/reclassify_after_registry_growth.py'
    assert ref in source
    assert (REPO_ROOT / ref).is_file()
