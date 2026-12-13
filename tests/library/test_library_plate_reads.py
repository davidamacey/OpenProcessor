"""A library photo's plate readings: the wire of a stored box, the summary line, and every refusal and
write of the four routes (offline: the repository and the human-act service are faked; the statements
are proved by ``tests/db/test_plate_text_library_search_plans.py``, pending the wave run)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from _plate_text_library import bound_library
from fastapi import HTTPException

from src.domain.typed_plate_text import TypedTextError
from src.routers.curation import library_plate_text as routes
from src.schemas.curation.library_photo_plate_text import PlateTextCorrection, PlateTextDraw
from src.services.curation.plate_text_mode import PlateTextOffError
from src.services.library import plate_readings as served


IMAGE_ID = uuid.UUID(int=7).hex
CROP = uuid.UUID(int=21)
VEHICLE = CROP.hex
PROJECT = uuid.UUID(int=3)


def _row(**over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'crop_id': CROP,
        'box_id': 'b1',
        'bbox': [0.42, 0.55, 0.61, 0.63],
        'text': 'AB-123-CD',
        'text_tier': 'confident',
        'text_source': 'ocr',
        'text_choice': 'readers_agree',
        'text_disagreement': None,
        'text_reader': 'line_reader',
        'texts': None,
    }
    row.update(over)
    return row


def test_two_readers_that_agree_are_a_confident_reading_with_one_text() -> None:
    reading = served.reading_wire(_row())
    assert (reading.agreement, reading.tier, reading.source) == ('agree', 'confident', 'machine')
    assert reading.texts is None
    assert reading.vehicle_item == VEHICLE
    assert reading.bbox_norm == pytest.approx([0.42, 0.55, 0.61, 0.63])


def test_readers_that_disagree_serve_both_texts() -> None:
    both = {'line_reader': 'AB-123-CD', 'ocr': 'A8-123-CD'}
    reading = served.reading_wire(
        _row(
            text_tier='partial', text_choice='readers_disagree', text_disagreement=True, texts=both
        )
    )
    assert reading.agreement == 'disagree'
    assert reading.texts == both
    assert reading.tier == 'partial'


def test_one_reader_alone_is_a_single_reading() -> None:
    reading = served.reading_wire(_row(text_tier='partial', text_choice='ocr_only'))
    assert reading.agreement == 'single'
    assert reading.texts is None


def test_a_persons_text_has_no_tier_reader_or_second_text() -> None:
    reading = served.reading_wire(
        _row(text_source='human', text_choice='human', text_tier=None, text_disagreement=True)
    )
    assert (reading.source, reading.tier, reading.reader) == ('person', None, None)
    assert (reading.agreement, reading.texts) == ('single', None)


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The routes over a bound library with the repository and the act runner faked."""
    state: dict[str, Any] = {
        'rows': [_row()],
        'writes': [],
        'holds': True,
        'vehicles': [(CROP, [0.3, 0.4, 0.8, 0.9])],
        'styles': {},
    }

    async def styles(*_a: Any) -> dict[str, str]:
        return state['styles']

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    async def found(_s: Any, _p: Any, image_id: str) -> Any:
        return SimpleNamespace(photo_key=11)

    async def rows(_s: Any, _p: Any, key: int) -> list[dict[str, Any]]:
        assert key == 11
        return state['rows']

    async def holds(*_a: Any) -> bool:
        return state['holds']

    async def vehicles(*_a: Any) -> list[tuple[uuid.UUID, list[float]]]:
        return state['vehicles']

    async def run_one(project: uuid.UUID, crop: str, **kw: Any) -> Any:
        builder = await kw['build_for'](None, 'op-1')
        state['writes'].append((crop, kw['created_by'], kw['params'], builder))
        return SimpleNamespace(status='written')

    for module in (routes, served):
        monkeypatch.setattr(module, 'project_tx', tx)
    monkeypatch.setattr(routes, 'find_photo', found)
    monkeypatch.setattr(routes, 'surface_styles', styles)
    monkeypatch.setattr(served.reads, 'readings', rows)
    monkeypatch.setattr(served.reads, 'holds_box', holds)
    monkeypatch.setattr(served.reads, 'vehicles_of_photo', vehicles)
    monkeypatch.setattr(served, 'run_one', run_one)
    monkeypatch.setattr(routes, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(served, 'current_project_id', lambda: PROJECT)
    return state


async def _refused(call: Any) -> HTTPException:
    with pytest.raises(HTTPException) as caught:
        await call
    return caught.value


@pytest.mark.asyncio
async def test_a_library_with_no_policy_row_serves_its_readings(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with bound_library(monkeypatch, PROJECT):
        got = await routes.get_photo_plate_text(IMAGE_ID, SimpleNamespace())  # type: ignore[arg-type]
    assert got.image_id == IMAGE_ID
    assert [r.text for r in got.readings] == ['AB-123-CD']


@pytest.mark.asyncio
async def test_no_reading_is_served_while_the_in_app_action_of_plates_is_not_show(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    stubbed['styles'] = {'plate': 'blur'}
    with bound_library(monkeypatch, PROJECT):
        got = await routes.get_photo_plate_text(IMAGE_ID, SimpleNamespace())  # type: ignore[arg-type]
    assert (got.readings, got.hidden) == ([], True)
    stubbed['styles'] = {'face': 'blur'}
    with bound_library(monkeypatch, PROJECT):
        got = await routes.get_photo_plate_text(IMAGE_ID, SimpleNamespace())  # type: ignore[arg-type]
    assert [r.text for r in got.readings] == ['AB-123-CD']
    assert not got.hidden


@pytest.mark.asyncio
@pytest.mark.parametrize('how', ['row', 'ceiling'])
async def test_every_route_is_400_plate_text_off_while_the_mode_is_off(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    with bound_library(monkeypatch, PROJECT) as library:
        if how == 'row':
            library['row'] = 'off'
        else:
            monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'off')
        sess: Any = SimpleNamespace()
        calls = [
            routes.get_photo_plate_text(IMAGE_ID, sess),
            routes.put_photo_plate_text(
                IMAGE_ID, 'b1', VEHICLE, PlateTextCorrection(text='AB123'), sess
            ),
            routes.delete_photo_plate_text(IMAGE_ID, 'b1', VEHICLE, sess),
            routes.post_photo_plate_text(
                IMAGE_ID,
                PlateTextDraw(bbox_norm=[0.4, 0.5, 0.5, 0.6], text='AB123'),
                sess,
            ),
        ]
        for call in calls:
            refused = await _refused(call)
            assert refused.status_code == 400
            assert refused.detail['error'] == 'plate_text_off'  # type: ignore[index]
    assert stubbed['writes'] == []


@pytest.mark.asyncio
async def test_a_correction_is_one_typed_claim_of_the_trimmed_text(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with bound_library(monkeypatch, PROJECT):
        await routes.put_photo_plate_text(
            IMAGE_ID,
            'b1',
            VEHICLE,
            PlateTextCorrection(text=' ab-123-cd '),
            SimpleNamespace(),  # type: ignore[arg-type]
        )
    ((crop, writer, params, builder),) = stubbed['writes']
    assert (crop, writer, params['box_id']) == (VEHICLE, served.WRITER, 'b1')
    assert builder.__closure__ is not None  # the patch builder of one box


@pytest.mark.asyncio
@pytest.mark.parametrize(('text', 'code'), [('AB;1', 'text_charset'), ('A' * 17, 'text_length')])
async def test_a_text_the_rules_refuse_is_422_and_writes_nothing(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch, text: str, code: str
) -> None:
    with bound_library(monkeypatch, PROJECT):
        refused = await _refused(
            routes.put_photo_plate_text(
                IMAGE_ID,
                'b1',
                VEHICLE,
                PlateTextCorrection(text=text),
                SimpleNamespace(),  # type: ignore[arg-type]
            )
        )
    assert (refused.status_code, refused.detail['error']) == (422, code)  # type: ignore[index]
    assert stubbed['writes'] == []


@pytest.mark.asyncio
async def test_a_box_the_vehicle_does_not_hold_is_404_reading_not_found(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    stubbed['holds'] = False
    with bound_library(monkeypatch, PROJECT):
        for call in (
            routes.put_photo_plate_text(
                IMAGE_ID,
                'b9',
                VEHICLE,
                PlateTextCorrection(text='AB123'),
                SimpleNamespace(),  # type: ignore[arg-type]
            ),
            routes.delete_photo_plate_text(IMAGE_ID, 'b9', VEHICLE, SimpleNamespace()),  # type: ignore[arg-type]
        ):
            refused = await _refused(call)
            assert (refused.status_code, refused.detail['error']) == (404, 'reading_not_found')  # type: ignore[index]
    assert stubbed['writes'] == []


@pytest.mark.asyncio
async def test_not_a_plate_rejects_the_box_with_the_person_as_writer(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with bound_library(monkeypatch, PROJECT):
        await routes.delete_photo_plate_text(IMAGE_ID, 'b1', VEHICLE, SimpleNamespace())  # type: ignore[arg-type]
    ((_crop, writer, params, _builder),) = stubbed['writes']
    assert writer.startswith('human:')
    assert params['box_id'] == 'b1'


@pytest.mark.asyncio
async def test_a_drawn_plate_inside_its_vehicle_is_one_created_box(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    body = PlateTextDraw(bbox_norm=[0.45, 0.6, 0.55, 0.65], text='ZZ 99')
    with bound_library(monkeypatch, PROJECT):
        await routes.post_photo_plate_text(IMAGE_ID, body, SimpleNamespace())  # type: ignore[arg-type]
    assert [(w[0], w[2]) for w in stubbed['writes']] == [(VEHICLE, {'selected': 1, 'drawn': 1})]


@pytest.mark.asyncio
async def test_a_drawn_plate_outside_its_vehicle_is_422_and_writes_nothing(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    body = PlateTextDraw(bbox_norm=[0.0, 0.0, 0.1, 0.1], text='ZZ99')
    with bound_library(monkeypatch, PROJECT):
        refused = await _refused(routes.post_photo_plate_text(IMAGE_ID, body, SimpleNamespace()))  # type: ignore[arg-type]
    assert (refused.status_code, refused.detail['error']) == (422, 'box_outside_vehicle')  # type: ignore[index]
    assert stubbed['writes'] == []


@pytest.mark.asyncio
async def test_a_photo_with_no_vehicle_takes_no_drawn_plate(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    stubbed['vehicles'] = []
    body = PlateTextDraw(bbox_norm=[0.45, 0.6, 0.55, 0.65], text='ZZ99')
    with bound_library(monkeypatch, PROJECT):
        refused = await _refused(routes.post_photo_plate_text(IMAGE_ID, body, SimpleNamespace()))  # type: ignore[arg-type]
    assert (refused.status_code, refused.detail['error']) == (422, 'box_outside_vehicle')  # type: ignore[index]
    assert stubbed['writes'] == []


@pytest.mark.asyncio
async def test_a_drawn_plate_goes_to_the_smallest_vehicle_it_lies_inside(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    inner = uuid.UUID(int=77)
    stubbed['vehicles'] = [(inner, [0.4, 0.5, 0.7, 0.8]), (CROP, [0.3, 0.4, 0.8, 0.9])]
    body = PlateTextDraw(bbox_norm=[0.45, 0.6, 0.55, 0.65], text='ZZ99')
    with bound_library(monkeypatch, PROJECT):
        await routes.post_photo_plate_text(IMAGE_ID, body, SimpleNamespace())  # type: ignore[arg-type]
    assert [w[0] for w in stubbed['writes']] == [inner.hex]


@pytest.mark.asyncio
async def test_the_summary_line_follows_the_mode_the_counts_and_the_ledger(
    stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = {'n': (0, 0)}
    ledger: dict[str, str] = {}

    async def summary(*_a: Any) -> tuple[int, int]:
        return counts['n']

    async def states(*_a: Any) -> dict[str, str]:
        return ledger

    monkeypatch.setattr(served.reads, 'summary', summary)
    monkeypatch.setattr(served.reads, 'ledger_states', states)
    with bound_library(monkeypatch, PROJECT) as library:

        async def line() -> tuple[str, int, int]:
            got = await served.photo_summary(None, PROJECT, 11)  # type: ignore[arg-type]
            return got.state, got.count, got.to_check

        assert await line() == ('pending', 0, 0)
        ledger.update(plate_boxes='done')
        assert await line() == ('pending', 0, 0)
        ledger.update(plate_read='skipped')
        assert await line() == ('none_found', 0, 0)
        counts['n'] = (2, 1)
        assert await line() == ('done', 2, 1)
        hidden = await served.photo_summary(None, PROJECT, 11, hidden=True)  # type: ignore[arg-type]
        assert (hidden.state, hidden.count, hidden.to_check, hidden.hidden) == ('done', 0, 0, True)
        library['row'] = 'off'
        assert await line() == ('off', 0, 0)


def test_the_service_names_its_own_refusals() -> None:
    assert issubclass(PlateTextOffError, ValueError)
    assert issubclass(TypedTextError, ValueError)


_PHOTO = '/curation/projects/{project}/library/photos/{image_id}/plate_text'
_ROUTES = [
    ('GET', _PHOTO, 'library.read'),
    ('POST', _PHOTO, 'library.write'),
    ('PUT', _PHOTO + '/{box_id}', 'library.write'),
    ('DELETE', _PHOTO + '/{box_id}', 'library.write'),
]


@pytest.mark.parametrize(('method', 'path', 'scope'), _ROUTES)
def test_each_route_is_a_member_route_of_the_library_with_its_scope(
    method: str, path: str, scope: str
) -> None:
    """Who may call (gate row G-16): a caller who is not a member of the library, and a share link, are
    refused by the one project binding every ``member`` route has (``project_not_found``); a key needs
    the library scope of the method."""
    from src.routers._access import required_scope, route_class

    klass = route_class(method, path)
    assert klass == 'member'
    assert required_scope(klass, method, path) == scope


@pytest.mark.parametrize(('method', 'path', 'scope'), _ROUTES)
def test_each_route_is_served_by_the_app_and_open_to_a_library(
    method: str, path: str, scope: str
) -> None:
    from _route_helpers import api_routes

    from src.main import app
    from src.routers.curation._library_routes import library_may_use

    del scope
    served_by = {(m, r.path) for r in api_routes(app) for m in r.methods}
    assert (method, path) in served_by
    assert library_may_use(path.removeprefix('/curation/projects/{project}'))
