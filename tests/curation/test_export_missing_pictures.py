"""A picture an export could not find or copy is not exported: it has no label file, it is not
counted, the response says how many there are, and ``current`` (what a training reads by default)
stays on the earlier export. Driven through the two export routes over a fake export source."""

from __future__ import annotations

import io
import json
import shutil
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from fixtures.fake_bucket import use_bucket_store
from PIL import Image

from curation.export_fakes import make_item
from curation.open_vocab_fixtures import install_cutting_engine
from src.clients import photo_path_keys
from src.routers.curation._export_models import ExportSingleClassRequest, ExportYoloRequest
from src.routers.curation.export import export_yolo, list_export_datasets
from src.routers.curation.export_single_class import export_single_class
from src.services.classes.registry import get_class_registry
from src.services.curation.export import resolve_current_export_dir
from src.services.curation.export_models import SingleClassExportProfile
from src.services.curation.export_single_class import resolve_current_single_class_dir
from src.services.curation.export_support import export_store, exports_key
from src.services.server_settings.model import ServerSettings
from tests._export_source_fake import FakeExportSource, negative_rows_from_docs, rows_from_docs


if TYPE_CHECKING:
    from _class_registry_fake import InMemoryRegistry


pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures('export_store')]

_PICTURE = io.BytesIO()
Image.new('RGB', (64, 48), (9, 80, 200)).save(_PICTURE, format='JPEG')
JPEG = _PICTURE.getvalue()
GONE = 'source/source_root/gone.jpg'


@pytest.fixture(autouse=True)
def _route_without_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """The routes over the fake source; keep-last pruning and the location policy read PostgreSQL."""

    async def keep_location() -> str:
        return 'keep'

    async def no_prune(_self: object) -> None:
        return None

    for module in ('export', 'export_single_class'):
        monkeypatch.setattr(
            f'src.routers.curation.{module}.current_project_id', lambda: uuid.UUID(int=5)
        )
    monkeypatch.setattr('src.routers.curation.export.get_location_policy', keep_location)
    monkeypatch.setattr(
        'src.services.curation.export.GenericYoloExportService._prune_old_exports', no_prune
    )


@pytest.fixture
def car() -> int:
    registry = cast('InMemoryRegistry', get_class_registry())  # the offline fake (conftest)
    registry.seed(['car'])
    return registry.load().classes[0].class_id


def _docs(car_id: int, keys: dict[int, str]) -> list[dict[str, Any]]:
    return [{**make_item(i, car_id), 'image_path': key} for i, key in keys.items()]


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    docs: list[dict[str, Any]],
    negatives: list[dict[str, Any]] | None = None,
) -> None:
    """Both routes read ``docs`` (and ``negatives``) as the project's export manifest."""
    for module in ('export', 'export_single_class'):
        monkeypatch.setattr(
            f'src.routers.curation.{module}.DbExportSource',
            lambda *_a: FakeExportSource(
                rows_from_docs(docs), negative_rows_from_docs(negatives or [])
            ),
        )


def _present(photo_front: Any, count: int) -> dict[int, str]:
    return {i: photo_path_keys.file_key(photo_front.put(f'{i}.jpg', JPEG)) for i in range(count)}


async def _multi(**body: Any) -> dict[str, Any]:
    return await export_yolo(ExportYoloRequest(**body), MagicMock(), ServerSettings())


def _files(export_dir: Path, kind: str) -> list[str]:
    return sorted(p.stem for p in (export_dir / kind).glob('*/*') if p.is_file())


def _manifest(export_dir: Path) -> dict[str, Any]:
    return json.loads((export_dir / 'manifest.json').read_text())


async def test_multi_class_with_every_picture_becomes_current_and_warns_of_nothing(
    monkeypatch: pytest.MonkeyPatch, photo_front: Any, car: int
) -> None:
    _serve(monkeypatch, _docs(car, _present(photo_front, 2)))

    response = await _multi(export_name='first')

    assert response['images_not_copied'] == 0
    assert response['warning'] is None
    assert response['image_count'] == 2
    assert resolve_current_export_dir().name == 'first'


async def test_multi_class_missing_and_uncopyable_pictures_are_not_exported(
    monkeypatch: pytest.MonkeyPatch, photo_front: Any, car: int
) -> None:
    keys = _present(photo_front, 3)
    _serve(monkeypatch, _docs(car, keys))
    await _multi(export_name='first')
    real_copy = shutil.copyfile

    def copy_but_one(src: Any, dst: Any) -> Any:
        if Path(src).name == '1.jpg':
            Path(dst).write_bytes(b'half a pict')  # a copy that stopped half way
            raise OSError('disk full')
        return real_copy(src, dst)

    monkeypatch.setattr(shutil, 'copyfile', copy_but_one)
    _serve(monkeypatch, _docs(car, {**keys, 2: GONE}))

    response = await _multi(export_name='second')

    assert response['images_not_copied'] == 2
    assert response['image_count'] == 1
    assert response['object_count'] == 1
    assert sum(response['split_counts'].values()) == 1
    assert sum(response['split_object_counts'].values()) == 1
    assert '2 images could not be found or copied' in response['warning']
    assert 'Train page' in response['warning']
    assert resolve_current_export_dir().name == 'first'
    second = resolve_current_export_dir().parent / 'second'
    assert _files(second, 'labels') == _files(second, 'images') == ['img-0']
    manifest = _manifest(second)
    assert manifest['images_not_copied'] == 2
    assert manifest['image_count'] == 1
    assert (
        sum(row['train'] + row['val'] + row['test'] for row in manifest['class_split_counts']) == 1
    )
    assert json.loads((second / 'label_stats.json').read_text()) == {'car': 1}


async def test_multi_class_missing_reviewed_negative_is_counted_too(
    monkeypatch: pytest.MonkeyPatch, photo_front: Any, car: int
) -> None:
    keys = _present(photo_front, 2)
    negative = {
        'image_id': 'neg',
        'image_path': GONE,
        'negative_for': ['car'],
        'import_label_state': 'negative',
    }
    _serve(monkeypatch, _docs(car, keys), [negative])

    response = await _multi(export_name='first')

    assert response['images_not_copied'] == 1
    assert response['image_count'] == 2
    assert sum(response['split_counts'].values()) == 2
    with pytest.raises(FileNotFoundError):
        resolve_current_export_dir()


async def test_multi_class_with_no_picture_at_all_is_refused_and_current_stays(
    monkeypatch: pytest.MonkeyPatch, photo_front: Any, car: int
) -> None:
    _serve(monkeypatch, _docs(car, _present(photo_front, 1)))
    await _multi(export_name='first')
    _serve(monkeypatch, _docs(car, {0: GONE, 1: GONE}))

    with pytest.raises(HTTPException) as refused:
        await _multi(export_name='second')

    assert refused.value.status_code == 422
    assert 'no image could be found or copied (2 tried)' in str(refused.value.detail)
    assert resolve_current_export_dir().name == 'first'


def _contents(export_dir: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(export_dir)): p.read_bytes() for p in export_dir.rglob('*') if p.is_file()
    }


@pytest.mark.parametrize('missing', [1, 2], ids=['one picture gone', 'every picture gone'])
async def test_an_export_name_in_use_is_refused_and_the_export_is_left_whole(
    monkeypatch: pytest.MonkeyPatch, photo_front: Any, car: int, missing: int
) -> None:
    keys = _present(photo_front, 2)
    _serve(monkeypatch, _docs(car, keys))
    await _multi(export_name='first')
    first = resolve_current_export_dir()
    before = _contents(first)
    _serve(monkeypatch, _docs(car, {i: GONE if i < missing else k for i, k in keys.items()}))

    with pytest.raises(HTTPException) as refused:
        await _multi(export_name='first')

    assert refused.value.status_code == 409
    assert cast('dict[str, str]', refused.value.detail)['error'] == 'export_name_taken'
    assert 'already exists or was left unfinished; choose another name' in str(refused.value.detail)
    assert resolve_current_export_dir() == first
    assert _contents(first) == before


async def test_a_refused_export_leaves_its_name_free(
    monkeypatch: pytest.MonkeyPatch, photo_front: Any, car: int
) -> None:
    _serve(monkeypatch, _docs(car, {0: GONE}))
    with pytest.raises(HTTPException) as refused:
        await _multi(export_name='first')
    assert refused.value.status_code == 422
    _serve(monkeypatch, _docs(car, _present(photo_front, 1)))

    response = await _multi(export_name='first')

    assert (response['image_count'], response['images_not_copied']) == (1, 0)


async def test_on_a_bucket_an_export_name_in_use_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, car: int
) -> None:
    use_bucket_store(monkeypatch, tmp_path)
    export_store().write_atomic(exports_key('first', 'manifest.json'), b'{}')
    _serve(monkeypatch, _docs(car, {0: GONE}))

    with pytest.raises(HTTPException) as refused:
        await _multi(export_name='first')

    assert refused.value.status_code == 409
    assert export_store().list_prefix(exports_key('first')) == [
        exports_key('first', 'manifest.json')
    ]


async def test_single_class_missing_picture_is_not_exported_and_current_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, car: int
) -> None:
    install_cutting_engine(tmp_path, monkeypatch)
    keys = _present(photo_front, 3)
    docs = [{**d, 'image_id': f'{i:032x}'} for i, d in enumerate(_docs(car, keys))]
    body = {'class_ids': [car], 'empty_bg_ratio': 0.0}
    _serve(monkeypatch, docs)
    whole = await export_single_class(
        ExportSingleClassRequest(export_name='first', **body), MagicMock()
    )
    assert (whole['images_not_copied'], whole['warning']) == (0, None)
    docs[2]['image_path'] = GONE
    _serve(monkeypatch, docs)

    response = await export_single_class(
        ExportSingleClassRequest(export_name='second', **body), MagicMock()
    )

    assert response['images_not_copied'] == 1
    assert response['image_count'] == 2
    assert response['positive_images'] == 2
    assert sum(response['split_counts'].values()) == 2
    assert '1 image could not be found or copied' in response['warning']
    profile = SingleClassExportProfile(name='single_class')
    assert resolve_current_single_class_dir(profile).name == 'first'
    second = resolve_current_single_class_dir(profile).parent / 'second'
    frames = [docs[0]['image_id'], docs[1]['image_id']]  # a whole-frame row is named by its frame
    assert _files(second, 'labels') == _files(second, 'images') == frames
    manifest = _manifest(second)
    assert manifest['images_not_copied'] == 1
    assert manifest['positive_images'] == 2
    assert sum(sum(splits.values()) for splits in manifest['stratum_distribution'].values()) == 2
    assert len(json.loads((second / 'stratum_map.json').read_text())) == 2


async def test_a_single_class_export_name_in_use_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any, car: int
) -> None:
    install_cutting_engine(tmp_path, monkeypatch)
    docs = [{**d, 'image_id': f'{0:032x}'} for d in _docs(car, _present(photo_front, 1))]
    request = ExportSingleClassRequest(export_name='first', class_ids=[car], empty_bg_ratio=0.0)
    _serve(monkeypatch, docs)
    await export_single_class(request, MagicMock())
    profile = SingleClassExportProfile(name='single_class')
    first = resolve_current_single_class_dir(profile)
    before = _contents(first)
    docs[0]['image_path'] = GONE

    with pytest.raises(HTTPException) as refused:
        await export_single_class(request, MagicMock())

    assert refused.value.status_code == 409
    assert _contents(first) == before


async def test_single_class_with_no_picture_at_all_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, car: int
) -> None:
    install_cutting_engine(tmp_path, monkeypatch)
    _serve(monkeypatch, _docs(car, {0: GONE}))

    with pytest.raises(HTTPException) as refused:
        await export_single_class(ExportSingleClassRequest(class_ids=[car]), MagicMock())

    assert refused.value.status_code == 422
    assert 'could be found or copied' in str(refused.value.detail)
    with pytest.raises(FileNotFoundError):
        resolve_current_single_class_dir(SingleClassExportProfile(name='single_class'))


async def test_the_list_of_exports_says_which_left_images_out(
    monkeypatch: pytest.MonkeyPatch, photo_front: Any, car: int
) -> None:
    keys = _present(photo_front, 2)
    _serve(monkeypatch, _docs(car, keys))
    await _multi(export_name='first')
    _serve(monkeypatch, _docs(car, {**keys, 1: GONE}))
    await _multi(export_name='second')

    rows = (await list_export_datasets(None, None))['datasets']

    assert {r['export_name']: (r['images_not_copied'], r['is_current']) for r in rows} == {
        'first': (0, True),
        'second': (1, False),
    }
