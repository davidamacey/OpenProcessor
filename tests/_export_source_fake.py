"""An export source for offline tests: it writes the manifest of a fixed list of rows.

The multi-class exporter reads its rows from the manifest file of ``write_export_manifest``; this
source writes the same file (JSON lines, same keys) from rows a test states, so a test of the
exporter runs without a database. ``manifest_row`` fills the keys a test does not care about.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from src.db.repos.export_reads import negatives_path
from src.services.curation.export_choice import ExportChoice
from src.services.curation.identity_text_mode import require_text_admitted
from src.services.curation.training_set import UnknownDetectorError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
    from pathlib import Path

    import pytest
    from fastapi import FastAPI

    from src.config.identity_text import IdentityTextMode
    from src.domain.item_filter import ItemFilter

EXPORT_ID = uuid.UUID('01930000-0000-7000-8000-000000000001')


def manifest_row(crop_id: str, class_id: int | None, **fields: Any) -> dict[str, Any]:
    """One manifest row: an item of the photo ``img-<crop_id>`` with one box."""
    row: dict[str, Any] = {
        'photo_key': 1,
        'item_key': 1,
        'image_id': f'img-{crop_id}',
        'crop_id': crop_id,
        'storage_key': f'/data/{crop_id}.jpg',
        'bbox': [0.1, 0.1, 0.5, 0.5],
        'class_id': class_id,
        'class_name': 'x',
        'holdout': False,
        'dataset_split': None,
        'source_stem': None,
        'stratum': None,
        'hard_negative': False,
        'photo_items': 1,
    }
    return {**row, **fields}


def negative_row(image_id: str, negative_for: Sequence[str], **fields: Any) -> dict[str, Any]:
    """One reviewed-negative frame of the manifest's negatives file."""
    row: dict[str, Any] = {
        'photo_key': 1,
        'image_id': image_id,
        'storage_key': f'/data/{image_id}.jpg',
        'negative_for': list(negative_for),
        'dataset_split': None,
        'source_stem': None,
        'stratum': None,
        'hard_negative': False,
    }
    return {**row, **fields}


def rows_from_docs(docs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Manifest rows for items-index style documents (the shape the older exporter tests state)."""
    per_image: dict[str, int] = {}
    for d in docs:
        per_image[str(d.get('image_id'))] = per_image.get(str(d.get('image_id')), 0) + 1
    return [
        manifest_row(
            str(d['crop_id']),
            d.get('class_id'),
            image_id=str(d.get('image_id')),
            storage_key=str(d.get('image_path') or ''),
            bbox=d.get('bbox_norm'),
            class_name=d.get('class_name') or str(d.get('class_id')),
            holdout=bool(d.get('test_holdout')),
            dataset_split=d.get('dataset_split'),
            source_stem=d.get('import_source_stem'),
            stratum=d.get('import_stratum'),
            hard_negative=bool(d.get('import_hard_negative')),
            photo_items=per_image[str(d.get('image_id'))],
            item_key=i + 1,
            photo_key=1000 + list(per_image).index(str(d.get('image_id'))),
            **(
                {'detector_analyser_id': d['detector_analyser_id']}
                if 'detector_analyser_id' in d
                else {}
            ),
            **(
                {
                    'region_status': d['region_status'],
                    'cluster_uid': d.get('cluster_uid'),
                    'boxes': [
                        {
                            'box_id': b.get('box_id'),
                            'bbox': b['bbox_norm'],
                            'state': b['state'],
                            'cluster_uid': b.get('cluster_uid'),
                            # the source holds a reading whether or not the export asks for it
                            **({'reading': _reading_of(b)} if 'text' in b else {}),
                        }
                        for b in d.get('region_boxes') or ()
                    ],
                }
                if 'region_status' in d
                else {}
            ),
        )
        for i, d in enumerate(docs)
        if d.get('image_id')
    ]


def _reading_of(box: Mapping[str, Any]) -> dict[str, Any]:
    return {k: box.get(k) for k in ('text', 'tier', 'reader', 'agreement')}


def negative_rows_from_docs(docs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Negative-frame rows for images-index style documents an import marked as negative."""
    return [
        negative_row(
            str(d['image_id']),
            d.get('negative_for') or [],
            storage_key=str(d.get('image_path') or ''),
            dataset_split=d.get('dataset_split'),
            source_stem=d.get('import_source_stem'),
            stratum=d.get('import_stratum'),
            hard_negative=bool(d.get('import_hard_negative')),
        )
        for d in docs
    ]


def install_exportable_count(
    monkeypatch: pytest.MonkeyPatch, app: FastAPI, exportable: int = 1
) -> None:
    """Fake the database behind ``GET /export/status``: the project, its session and the count of
    the export's selection (``exportable`` items)."""
    from src.core.db_session import get_db
    from src.domain.list_totals import Total
    from src.services.curation import export_readiness

    @asynccontextmanager
    async def no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    async def count(*_a: Any, **_k: Any) -> Total:
        return Total.exact(exportable)

    async def no_choice(*_a: Any, **_k: Any) -> ExportChoice:
        return ExportChoice((), ())

    monkeypatch.setattr(export_readiness, 'count_exportable', count)
    monkeypatch.setattr(export_readiness, 'resolve_export_choice', no_choice)
    monkeypatch.setattr(export_readiness, 'project_tx', no_tx)
    monkeypatch.setattr('src.routers.curation.export.current_project_id', lambda: EXPORT_ID)
    app.dependency_overrides[get_db] = lambda: None


class FakeExportSource:
    """Satisfies ``ExportSource``: the manifest is the rows the test gave, whatever the filter.

    The training-set choice is modelled as the real source does it: ``analysers`` maps each served
    detector id the project has to its analyser id, ``saved_excluded`` is the saved choice, and a
    row that carries a ``detector_analyser_id`` in the resolved ids is left out of the manifest
    (what ``detector_in_clause`` does in SQL). ``resolved`` and ``manifest_ids`` record what the
    exporter asked.
    """

    def __init__(
        self,
        rows: Sequence[dict[str, Any]] = (),
        negatives: Sequence[dict[str, Any]] = (),
        *,
        export_id: uuid.UUID = EXPORT_ID,
        analysers: Mapping[str, int] | None = None,
        saved_excluded: Sequence[str] = (),
        identity_text_mode: IdentityTextMode = 'raw',
    ) -> None:
        self.identity_text_mode = identity_text_mode
        self.rows, self.negatives, self.export_id = list(rows), list(negatives), export_id
        self.analysers = dict(analysers or {})
        self.saved_excluded = tuple(saved_excluded)
        self.filters: list[ItemFilter | None] = []
        self.recorded: list[dict[str, Any]] = []
        self.region_calls: list[dict[str, Any]] = []
        self.resolved: list[tuple[str, ...] | None] = []
        self.manifest_ids: list[tuple[int, ...]] = []

    async def resolve_choice(self, override: Sequence[str] | None) -> ExportChoice:
        self.resolved.append(None if override is None else tuple(override))
        ids = self.saved_excluded if override is None else tuple(override)
        unknown = [i for i in ids if i not in self.analysers]
        if override is not None and unknown:
            raise UnknownDetectorError(unknown, sorted(self.analysers))
        return ExportChoice(
            tuple(sorted(ids)), tuple(sorted(self.analysers[i] for i in ids if i in self.analysers))
        )

    def _in_choice(
        self, rows: Sequence[dict[str, Any]], ids: Sequence[int]
    ) -> list[dict[str, Any]]:
        self.manifest_ids.append(tuple(ids))
        return [r for r in rows if r.get('detector_analyser_id') not in set(ids)]

    async def record_export(
        self,
        export_id: uuid.UUID,
        *,
        kind: str,
        class_names: Sequence[str],
        manifest_sha256: str,
        artifact_prefix: str,
        split_seed: int,
        photo_keys: Iterable[int],
    ) -> int:
        """The export row as an exporter wrote it (the sorted photo keys, as the real repo does)."""
        keys = sorted(set(photo_keys))
        self.recorded.append(
            {
                'export_id': export_id,
                'kind': kind,
                'class_names': list(class_names),
                'manifest_sha256': manifest_sha256,
                'artifact_prefix': artifact_prefix,
                'split_seed': split_seed,
                'photo_keys': keys,
            }
        )
        return len(keys)

    async def new_export_id(self) -> uuid.UUID:
        return self.export_id

    async def require_identity_text_admitted(self) -> None:
        require_text_admitted(self.identity_text_mode, marked=True, action='exported')

    async def write_manifest(
        self,
        path: Path,
        item_filter: ItemFilter | None,
        *,
        excluded_detector_ids: Sequence[int],
        negatives: bool,
    ) -> int:
        self.filters.append(item_filter)
        rows = self._in_choice(self.rows, excluded_detector_ids)
        return self._write(path, rows, negatives=negatives)

    def _write(self, path: Path, rows: Sequence[dict[str, Any]], *, negatives: bool) -> int:
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        if negatives:
            negatives_path(path).write_text(
                ''.join(json.dumps(r) + '\n' for r in self.negatives), encoding='utf-8'
            )
        return len(rows)

    async def write_region_manifest(
        self,
        path: Path,
        *,
        statuses: Sequence[str],
        empty_statuses: Sequence[str],
        class_ids: Sequence[int],
        excluded_detector_ids: Sequence[int],
        empty_bg_ratio: float,
        sample_seed: int,
        negatives: bool,
        with_identity_text: bool = False,
    ) -> int:
        """The region manifest of the rows the test gave (rows with ``region_status`` and
        ``boxes``): what the real writer selects, without a database."""
        self.region_calls.append(
            {
                'statuses': list(statuses),
                'class_ids': list(class_ids),
                'excluded_detector_ids': list(excluded_detector_ids),
                'empty_bg_ratio': empty_bg_ratio,
                'sample_seed': sample_seed,
                'include_identity_text': with_identity_text,
            }
        )
        in_choice = self._in_choice(self.rows, excluded_detector_ids)
        keep = [r for r in in_choice if not class_ids or r['class_id'] in class_ids]
        main = [r for r in keep if r['region_status'] in statuses]
        boxed = sum(any(b['state'] == 'accepted' for b in r['boxes']) for r in main)
        wanted = round(boxed * max(0.0, empty_bg_ratio))
        pool = (
            sorted(
                (r for r in keep if r['region_status'] in empty_statuses),
                key=lambda r: hashlib.sha256(f'{sample_seed}:{r["item_key"]}'.encode()).digest(),
            )[: max(wanted * 6, 3000)]
            if wanted
            else []
        )
        return self._write(path, [*main, *pool], negatives=negatives)
