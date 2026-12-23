"""``scripts/library/_import_common.py``: putting files in through ``POST /ingest/upload`` in batches."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

from scripts.bench._eval_api import HttpApi
from scripts.library import _import_common as common
from tests.scripts._import_product import Product


if TYPE_CHECKING:
    from pathlib import Path


def files(folder: Path, n: int, size: int = 10) -> list[tuple[str, Path]]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        path = folder / f'p{i:03d}.jpg'
        path.write_bytes(f'{i:05d}'.encode().ljust(size, b'x'))
        out.append((f'album/p{i:03d}.jpg', path))
    return out


def test_files_go_up_in_calls_no_bigger_than_the_product_allows(tmp_path: Path) -> None:
    product = Product('takeout', max_images=2)
    done = common.ingest_files(product.factory('http://x', 'p', 5), files(tmp_path, 5), 's')
    assert [len(call) for call in product.uploads] == [2, 2, 1]
    assert all(image_id for image_id, _why in done.values())
    assert len(done) == 5


def test_a_call_stays_under_the_byte_limit_and_a_file_over_it_alone_is_refused(
    tmp_path: Path,
) -> None:
    product = Product('takeout', max_bytes=25)
    batch = files(tmp_path, 3, size=10)
    big = tmp_path / 'big.jpg'
    big.write_bytes(b'z' * 26)
    done = common.ingest_files(product.factory('http://x', 'p', 5), [*batch, ('big.jpg', big)], 's')
    assert [len(call) for call in product.uploads] == [
        2,
        1,
    ]  # 10 + 10 fits, the third starts a call
    assert done['big.jpg'][0] is None
    assert 'over the upload limit' in str(done['big.jpg'][1])


def test_equal_bytes_are_uploaded_once_and_every_name_gets_the_answer(tmp_path: Path) -> None:
    product = Product('takeout')
    one = tmp_path / 'a.jpg'
    one.write_bytes(b'same bytes')
    two = tmp_path / 'b.jpg'
    two.write_bytes(b'same bytes')
    done = common.ingest_files(
        product.factory('http://x', 'p', 5), [('year/a.jpg', one), ('album/b.jpg', two)], 's'
    )
    assert product.ingested == ['year/a.jpg']
    assert done['year/a.jpg'] == done['album/b.jpg']
    assert done['year/a.jpg'][0] is not None


def test_each_answer_is_matched_by_the_identifier_whatever_the_order(tmp_path: Path) -> None:
    product = Product('takeout')  # the recorded product answers in reverse order
    batch = files(tmp_path, 4)
    done = common.ingest_files(product.factory('http://x', 'p', 5), batch, 's')
    for ident, path in batch:
        assert done[ident][0] == product.ids_of(path.read_bytes())


def test_a_file_the_product_refuses_is_named_with_its_reason_and_the_rest_come_in(
    tmp_path: Path,
) -> None:
    product = Product('takeout')
    batch = files(tmp_path, 3)
    product.refuse.add(batch[1][0])
    done = common.ingest_files(product.factory('http://x', 'p', 5), batch, 's')
    assert done[batch[1][0]] == (None, 'unsupported')
    assert done[batch[0][0]][0] is not None
    assert done[batch[2][0]][0] is not None


def test_a_photo_the_engine_could_not_take_is_sent_again_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[int] = []
    inner = Product('takeout')

    def handler(request: httpx.Request) -> httpx.Response:
        answer = inner.handler(request)
        if not request.url.path.endswith('/ingest/upload'):
            return answer
        body = answer.json()
        sent.append(len(body['results']))
        if len(sent) == 1:
            body['results'][0] |= {'status': 'failed', 'error_kind': 'engine_unavailable'}
        return httpx.Response(200, json=body)

    slept: list[float] = []
    monkeypatch.setattr(common.time, 'sleep', slept.append)
    api = HttpApi('http://x', 'p', 5, transport=httpx.MockTransport(handler))
    batch = files(tmp_path, 3)
    done = common.ingest_files(api, batch, 's')
    assert all(done[ident][0] for ident, _ in batch), done
    assert (sent, slept) == ([3, 1], [5.0])


def test_a_failed_call_marks_its_files_and_the_next_call_still_goes(tmp_path: Path) -> None:
    calls = {'n': 0}
    inner = Product('takeout', max_images=2)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/ingest/upload'):
            calls['n'] += 1
            if calls['n'] == 1:
                return httpx.Response(413)
        return inner.handler(request)

    api = HttpApi('http://x', 'p', 5, transport=httpx.MockTransport(handler))
    batch = files(tmp_path, 3)
    done = common.ingest_files(api, batch, 's')
    assert done[batch[0][0]] == (None, 'HTTP 413')
    assert done[batch[1][0]] == (None, 'HTTP 413')
    assert done[batch[2][0]][0] is not None


def test_an_unreadable_file_is_reported_and_does_not_stop_the_others(tmp_path: Path) -> None:
    product = Product('takeout')
    batch = files(tmp_path, 2)
    done = common.ingest_files(
        product.factory('http://x', 'p', 5), [*batch, ('gone.jpg', tmp_path / 'gone.jpg')], 's'
    )
    assert done['gone.jpg'][0] is None
    assert 'unreadable' in str(done['gone.jpg'][1])
    assert done[batch[0][0]][0] is not None


@pytest.mark.parametrize('served', [{'enabled': False}, {}, {'max_images_per_request': 0}])
def test_a_product_that_takes_no_uploads_raises_before_anything_is_read(
    tmp_path: Path, served: dict[str, int | bool]
) -> None:
    upload = {'max_images_per_request': 8, 'max_bytes_per_request': 1000, **served}
    if not served:
        upload = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith('/ingest/config')
        return httpx.Response(200, json={'upload': upload})

    api = HttpApi('http://x', 'p', 5, transport=httpx.MockTransport(handler))
    with pytest.raises(common.UploadError):
        common.ingest_files(api, files(tmp_path, 1), 's')
