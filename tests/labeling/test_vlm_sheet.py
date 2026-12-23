"""The contact-sheet form of a class call: four crops at their own size, one number each, no guessed answer."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from src.domain.vlm_image_budget import CLAUDE_HIGH, CLAUDE_STANDARD, QWEN_VL, ImageLimit
from src.services.config_store.vlm_validation import check_crop_layout
from src.services.labeling.contact_sheet import build_label_sheet, label_sheet_size
from src.services.labeling.vlm_catalog import load_catalog
from src.services.labeling.vlm_endpoint_body import VlmEndpointBody
from src.services.labeling.vlm_labeler import VlmLabeler
from src.services.labeling.vlm_models import ItemCrop
from src.services.labeling.vlm_sheet import FULL_SHEET, SHEET_CROP_PX, documented_image_limit


COLOURS = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (200, 200, 30)]


def _jpeg(size: tuple[int, int], colour: tuple[int, int, int] = (10, 20, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new('RGB', size, colour).save(buf, 'JPEG', quality=95, subsampling=0)
    return buf.getvalue()


def _crops(n: int, size: tuple[int, int] = (936, 700)) -> list[ItemCrop]:
    return [ItemCrop(img_id=f'c{i}', jpeg_bytes=_jpeg(size)) for i in range(1, n + 1)]


def _entries(*numbers: Any) -> list[dict[str, Any]]:
    return [{'img': n, 'class': f'class{n}', 'confidence': 'high'} for n in numbers]


class _Server:
    """Answers every call with the same entries and keeps the calls."""

    def __init__(self, entries: list[dict[str, Any]] | None = None) -> None:
        self.calls: list[list[dict[str, Any]]] = []
        self._entries = entries or _entries(1, 2, 3, 4)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(json.loads(request.content)['messages'][1]['content'])
        message = {'content': json.dumps({'results': self._entries})}
        return httpx.Response(200, json={'choices': [{'message': message}]})

    def images(self) -> list[tuple[int, int]]:
        out = []
        for content in self.calls:
            for part in content[1:]:
                data = base64.b64decode(part['image_url']['url'].partition(',')[2])
                with Image.open(io.BytesIO(data)) as img:
                    out.append(img.size)
        return out


def _label(
    server: _Server, crops: list[ItemCrop], limit: ImageLimit | None, **kw: Any
) -> list[Any]:
    async def run() -> list[Any]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as client:
            labeler = VlmLabeler(
                base_url='http://vlm:8000/v1',
                model='m',
                client=client,
                usage_source=None,
                sheet_limit=limit,
                **kw,
            )
            return await labeler.label_or_propose_batch(crops, ['class1', 'class2'])

    return asyncio.run(run())


def test_each_crop_keeps_its_pixels_in_its_own_place() -> None:
    sizes = [(936, 500), (300, 700), (256, 256), (900, 936)]
    sheet = build_label_sheet([_jpeg(s, c) for s, c in zip(sizes, COLOURS, strict=True)])

    with Image.open(io.BytesIO(sheet)) as img:
        assert img.size == label_sheet_size(sizes)
        pixels = np.asarray(img).astype(int)
    # The area of each crop's colour is the area of the crop: none was resized or covered.
    for (width, height), colour in zip(sizes, COLOURS, strict=True):
        area = int((abs(pixels - colour) <= 6).all(axis=2).sum())
        assert area == pytest.approx(width * height, rel=0.01), colour


def test_the_largest_sheet_is_within_the_limit_it_was_sized_for() -> None:
    assert label_sheet_size([(SHEET_CROP_PX, SHEET_CROP_PX)] * 4) == FULL_SHEET
    assert CLAUDE_HIGH.holds(FULL_SHEET)
    assert QWEN_VL.holds(FULL_SHEET)
    assert not CLAUDE_STANDARD.holds(FULL_SHEET)
    assert not CLAUDE_HIGH.holds(label_sheet_size([(1024, 1024)] * 4))


def test_four_crops_go_on_one_image_and_come_back_by_number() -> None:
    server = _Server(_entries(3, 1, 4, 2))
    preds = _label(server, _crops(4), CLAUDE_HIGH)

    assert server.images() == [label_sheet_size([(936, 700)] * 4)]
    assert 'contact sheet of 4 numbered cells' in server.calls[0][0]['text']
    assert [(p.img_id, p.class_name) for p in preds] == [
        (f'c{i}', f'class{i}') for i in range(1, 5)
    ]


@pytest.mark.parametrize(
    'entries',
    [
        _entries(1, 2, 3),
        _entries(1, 2, 3, 3),
        _entries(1, 2, 3, 4, 4),
        _entries(1, 2, 3, 4, 5),
        _entries(1, 2, 3, 'four'),
        [{'class': 'a', 'confidence': 'high'}] * 4,
    ],
    ids=['missed', 'repeated', 'repeated-extra', 'invented', 'no-number', 'unnumbered'],
)
def test_a_reply_that_does_not_answer_each_cell_once_labels_nothing(entries: list[Any]) -> None:
    preds = _label(_Server(entries), _crops(4), CLAUDE_HIGH)

    assert [p.failure for p in preds] == ['unparseable'] * 4
    assert {p.class_name for p in preds} == {''}


def test_separate_images_stay_the_default() -> None:
    server = _Server(_entries(1, 2, 3))
    _label(server, _crops(3), None)

    assert VlmEndpointBody(base_url='http://v/v1', model='m').crop_layout == 'separate'
    assert server.images() == [(936, 700)] * 3
    assert 'contact sheet' not in server.calls[0][0]['text']


def test_crops_whose_sheet_would_be_resized_go_as_separate_images() -> None:
    big = _Server(_entries(1, 2, 3))
    _label(big, _crops(4), CLAUDE_STANDARD)
    assert big.images() == [(936, 700)] * 4

    small = _Server()
    _label(small, _crops(4, (500, 400)), CLAUDE_STANDARD)
    assert small.images() == [label_sheet_size([(500, 400)] * 4)]


def test_a_sheet_above_the_served_context_is_not_sent() -> None:
    server = _Server(_entries(1))
    _label(server, _crops(4), QWEN_VL, context_tokens=4096)
    assert set(server.images()) == {(936, 700)}


def _body(**kw: Any) -> VlmEndpointBody:
    fields = {'base_url': 'http://v/v1', 'model': 'm', 'crop_layout': 'sheet', **kw}
    return VlmEndpointBody.model_validate(fields)


def test_the_limit_is_the_one_documented_for_the_model() -> None:
    entries = load_catalog()
    for entry in entries:
        limit = documented_image_limit(_body(), entry.hf_repo)
        assert limit == (None if entry.fixed_image_tokens else QWEN_VL), entry.id
    assert {bool(e.fixed_image_tokens) for e in entries} == {True, False}
    assert documented_image_limit(_body(), 'someone/unknown-model') is None

    claude = {
        'claude-haiku-5-5': CLAUDE_HIGH,
        'claude-opus-4-7': CLAUDE_HIGH,
        'claude-fable-5': CLAUDE_HIGH,
        'claude-haiku-4-5-20251001': CLAUDE_STANDARD,
        'claude-opus-4-20250514': CLAUDE_STANDARD,
        'claude-next': CLAUDE_STANDARD,
    }
    for model, expected in claude.items():
        assert documented_image_limit(_body(provider='anthropic'), model) == expected, model


def test_the_form_says_when_a_sheet_cannot_be_used() -> None:
    fixed = next(e for e in load_catalog() if e.fixed_image_tokens)
    full = next(e for e in load_catalog() if not e.fixed_image_tokens)

    def codes(body: VlmEndpointBody) -> list[tuple[str, str]]:
        return [(i.code, i.severity) for i in check_crop_layout(body, None)]

    warned = [('vlm_sheet_unsupported', 'warning')]
    assert codes(_body(catalog_id=fixed.id)) == warned
    assert codes(_body(model='claude-haiku-4-5', provider='anthropic')) == warned
    assert codes(_body(catalog_id=full.id)) == []
    assert codes(_body(model='claude-haiku-5-5', provider='anthropic')) == []
    assert codes(_body(catalog_id=fixed.id, crop_layout='separate')) == []
