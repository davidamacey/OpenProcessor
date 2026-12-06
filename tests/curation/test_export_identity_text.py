"""The export option ``include_identity_text``.

A person trains a model on the labeled dataset of a region export. The reading of each exported
box (its text, tier, reader and the readers' agreement) goes into the export only when the person
asks for it: ``identity_text.jsonl`` next to the labels, one line per exported box with the class
by name. With the option off nothing of a reading reaches any exported file. The option is refused
(``identity_text_off``) while the project's effective mode is ``off``, by the gate every other
reader of the mode goes through. Synthetic marker readings only.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from _export_source_fake import FakeExportSource, rows_from_docs

from curation.export_fakes import make_item, make_region_item
from src.config import CurationConfig
from src.config.region_state import RegionStatus
from src.db.repos.export_reads import _line
from src.db.repos.item_records import BoxRecord
from src.services.curation.export_models import IDENTITY_TEXT_FILENAME, SingleClassExportProfile
from src.services.curation.export_single_class import SingleClassExportService
from src.services.curation.identity_text_mode import IdentityTextOffError


pytestmark = pytest.mark.usefixtures('export_store')

MARK = 'ZZ99QQ8LEAK'
OTHER = 'YY88PP7LEAK'


def _reading(text: str | None = MARK, **fields: Any) -> dict[str, Any]:
    return {
        'text': text,
        'tier': 'confident',
        'reader': 'identity_text_reader',
        'agreement': 'agree',
        **fields,
    }


def _docs(boxes: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """One detected item per entry of ``boxes`` (the boxes of that item), each box accepted."""
    docs = []
    for i, item_boxes in enumerate(boxes):
        doc = make_region_item(i, RegionStatus.DETECTED, region_bbox=[0.1, 0.1, 0.4, 0.4])
        doc['region_boxes'] = [
            {'box_id': f'b{i}-{j}', 'bbox_norm': [0.1, 0.1, 0.4, 0.4], 'state': 'accepted', **b}
            for j, b in enumerate(item_boxes)
        ]
        docs.append(doc)
    return docs


def _service(
    tmp_path: Path,
    docs: list[dict[str, Any]],
    *,
    mode: str = 'raw',
    region_class_name: str = 'plate',
    registry_names: list[str] | None = None,
) -> SingleClassExportService:
    from _class_registry_fake import make_registry

    cfg = CurationConfig(export_root=tmp_path / 'exports', export_keep_last=0)
    registry = make_registry(tmp_path / 'registry', registry_names or ['car'])
    return SingleClassExportService(
        source=FakeExportSource(rows_from_docs(docs), identity_text_mode=mode),
        profile=SingleClassExportProfile(box_source='region', region_class_name=region_class_name),
        config=cfg,
        registry=registry,
    )


def _region_calls(service: SingleClassExportService) -> list[dict[str, Any]]:
    assert isinstance(service.source, FakeExportSource)
    return service.source.region_calls


def _all_text(folder: Path) -> str:
    return ''.join(
        p.read_text(encoding='utf-8', errors='replace') for p in folder.rglob('*') if p.is_file()
    )


def _lines(folder: Path) -> list[dict[str, Any]]:
    path = folder / IDENTITY_TEXT_FILENAME
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]


# ---------------------------------------------------------------- the off-mode refusal


@pytest.mark.asyncio
async def test_the_option_is_refused_while_the_effective_mode_is_off(tmp_path: Path) -> None:
    service = _service(tmp_path, _docs([[_reading()]]), mode='off')

    with pytest.raises(IdentityTextOffError) as raised:
        await service.export(copy_images=False, include_identity_text=True, export_name='refused')

    assert raised.value.code == 'identity_text_off'
    assert 'exported' in str(raised.value)
    # refused before any folder is written
    assert not (tmp_path / 'exports').exists() or not list((tmp_path / 'exports').rglob('refused'))
    assert not _region_calls(service)


@pytest.mark.asyncio
async def test_an_export_without_the_option_is_not_refused_while_the_mode_is_off(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path, _docs([[_reading()]]), mode='off')

    result = await service.export(copy_images=False, empty_bg_ratio=0.0)

    assert result.positive_images == 1


@pytest.mark.asyncio
async def test_the_option_needs_region_boxes_an_item_box_has_no_reading(tmp_path: Path) -> None:
    from _class_registry_fake import make_registry

    cfg = CurationConfig(export_root=tmp_path / 'exports', export_keep_last=0)
    service = SingleClassExportService(
        source=FakeExportSource(rows_from_docs([make_item(0, 0)])),
        profile=SingleClassExportProfile(box_source='item', class_ids=(0,)),
        config=cfg,
        registry=make_registry(tmp_path / 'registry', ['car']),
    )

    with pytest.raises(ValueError, match='region'):
        await service.export(copy_images=False, include_identity_text=True)


# ---------------------------------------------------------------- the option-off canary


@pytest.mark.asyncio
async def test_canary_with_the_option_off_no_reading_is_in_any_exported_file(
    tmp_path: Path,
) -> None:
    # the source holds readings (the worst case): the option, not the data, decides
    docs = _docs([[_reading(MARK), _reading(OTHER)], [_reading(MARK)]])
    service = _service(tmp_path, docs)

    result = await service.export(copy_images=False, empty_bg_ratio=0.0)

    folder = Path(result.export_dir)
    assert not (folder / IDENTITY_TEXT_FILENAME).exists()
    written = _all_text(folder)
    assert MARK not in written
    assert OTHER not in written
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['include_identity_text'] is False
    assert [c['include_identity_text'] for c in _region_calls(service)] == [False]


def _box(text: str | None) -> BoxRecord:
    return BoxRecord(
        box_id='b1',
        box_key=7,
        bbox=[0.1, 0.1, 0.4, 0.4],
        state='accepted',
        score=0.9,
        detector='d',
        detector_version='1',
        source=None,
        bbox_correct=None,
        confidence=None,
        rejection_reason=None,
        text=text,
        text_source='line_reader',
        text_choice='readers_agree',
        text_disagreement=False,
        text_fold=None,
        ordinal=0,
        detected_at=None,
        text_tier='confident',
        text_reader='identity_text_reader',
    )


class _Row:
    photo_key = 1
    item_key = 2
    image_id = uuid.UUID(int=1)
    crop_id = uuid.UUID(int=2)
    storage_key = 'k'
    bbox = [0.1, 0.1, 0.4, 0.4]
    class_id = 0
    class_name = 'car'
    holdout = False
    dataset_split = None
    source_stem = None
    stratum = None
    hard_negative = False
    photo_items = 1
    region_status = 'detected'


def _record(box: BoxRecord) -> Any:
    from src.db.repos.item_records import ItemRecord

    record = ItemRecord.__new__(ItemRecord)
    object.__setattr__(record, 'boxes', (box,))
    return record


def test_canary_the_manifest_line_of_a_box_holds_no_reading_unless_asked() -> None:
    record = _record(_box(MARK))

    off = _line(_Row(), record)
    on = _line(_Row(), record, with_identity_text=True)

    assert MARK not in off
    assert json.loads(on)['boxes'][0]['reading'] == {
        'text': MARK,
        'tier': 'confident',
        'reader': 'identity_text_reader',
        'agreement': 'agree',
    }


# ---------------------------------------------------------------- the file


@pytest.mark.asyncio
async def test_the_option_writes_one_line_per_exported_box_next_to_the_labels(
    tmp_path: Path,
) -> None:
    docs = _docs(
        [
            [_reading(MARK), _reading(OTHER, tier='partial', agreement='disagree')],
            [_reading(None, tier=None, agreement=None, reader=None)],
        ]
    )
    service = _service(tmp_path, docs)

    result = await service.export(copy_images=False, empty_bg_ratio=0.0, include_identity_text=True)

    folder = Path(result.export_dir)
    lines = _lines(folder)
    assert len(lines) == 3
    by_box = {line['box_id']: line for line in lines}
    assert by_box['b0-0']['text'] == MARK
    assert by_box['b0-0']['tier'] == 'confident'
    assert by_box['b0-0']['reader'] == 'identity_text_reader'
    assert by_box['b0-0']['agreement'] == 'agree'
    assert by_box['b0-1']['text'] == OTHER
    assert by_box['b0-1']['agreement'] == 'disagree'
    assert by_box['b1-0']['text'] is None
    # each line says which label line it belongs to
    for line in lines:
        label = (folder / line['label']).read_text(encoding='utf-8').splitlines()
        assert len(label) > line['line']
    # a label file holds the boxes only, never a reading
    assert MARK not in ''.join(p.read_text() for p in (folder / 'labels').rglob('*.txt'))
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['include_identity_text'] is True
    assert MARK not in json.dumps(manifest)
    assert MARK not in (folder / 'data.yaml').read_text(encoding='utf-8')
    assert [c['include_identity_text'] for c in _region_calls(service)] == [True]


@pytest.mark.asyncio
async def test_the_file_does_not_change_the_dataset_sha(tmp_path: Path) -> None:
    docs = _docs([[_reading(MARK)], [_reading(OTHER)]])
    plain = await _service(tmp_path / 'a', docs).export(
        copy_images=False, empty_bg_ratio=0.0, export_name='e'
    )
    with_text = await _service(tmp_path / 'b', docs).export(
        copy_images=False, empty_bg_ratio=0.0, export_name='e', include_identity_text=True
    )

    assert plain.dataset_sha == with_text.dataset_sha
    assert plain.frozen_test_sha == with_text.frozen_test_sha


@pytest.mark.asyncio
async def test_the_item_crop_export_writes_a_line_for_each_box_it_keeps(tmp_path: Path) -> None:
    doc = make_region_item(0, RegionStatus.DETECTED, region_bbox=[0.5, 0.25, 0.75, 0.75])
    doc['bbox_norm'] = [0.25, 0.25, 0.75, 0.75]
    doc['image_id'] = 'ab' * 16
    doc['region_boxes'] = [
        {'box_id': 'in', 'bbox_norm': [0.5, 0.25, 0.75, 0.75], 'state': 'accepted', **_reading()},
        # entirely outside the parent crop: no label line, so no reading line
        {
            'box_id': 'out',
            'bbox_norm': [0.0, 0.0, 0.1, 0.1],
            'state': 'accepted',
            **_reading(OTHER),
        },
    ]
    service = _service(tmp_path, [doc])

    result = await service.export(
        image_mode='item_crop', copy_images=False, empty_bg_ratio=0.0, include_identity_text=True
    )

    lines = _lines(Path(result.export_dir))
    assert [line['box_id'] for line in lines] == ['in']
    assert OTHER not in _all_text(Path(result.export_dir))


# ---------------------------------------------------------------- class identity is the name


@pytest.mark.asyncio
async def test_a_line_names_its_class_never_an_index(tmp_path: Path) -> None:
    docs = _docs([[_reading()]])
    service = _service(tmp_path, docs, region_class_name='licence_plate', registry_names=['x', 'y'])

    result = await service.export(copy_images=False, empty_bg_ratio=0.0, include_identity_text=True)

    folder = Path(result.export_dir)
    (line,) = _lines(folder)
    assert line['class'] == 'licence_plate'
    assert not {'class_id', 'class_index', 'cls'} & set(line)
    # the name is the one the dataset's own vocabulary gives the label's id
    names = (folder / 'data.yaml').read_text(encoding='utf-8')
    label_id = (folder / line['label']).read_text(encoding='utf-8').splitlines()[line['line']][0]
    assert f'  {label_id}: {line["class"]}\n' in names
