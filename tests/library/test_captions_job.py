"""The caption job and its tick (plan 23 card F18a), without a database or a model.

Red first, per the card: with the endpoint off this host the tick queues nothing and the job writes nothing; a hidden or
locked photo gets no caption; a person's caption is untouched; the switch off stops the job; a run is bounded by 200
photos or ten minutes.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import datetime as dt
import json
import uuid
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.services.curation.derived_files import DerivedRenderError
from src.services.labeling import vlm_client
from src.services.labeling.vlm_labeler import VlmLabeler
from src.services.library import captions, settings
from src.services.periodic import library_captions
from src.services.periodic.runner import TickProject, TickReport
from tests._fake_args import fake_job_context, fake_project_record


PROJECT = uuid.UUID(int=9)


class _Labeler:
    """A vision model of this host that answers every photo with ``caption`` (or nothing)."""

    def __init__(self, reply: dict[str, Any] | None) -> None:
        self.reply = reply
        self.asked: list[bytes] = []

    async def answer_about(self, jpeg: bytes, _system: str, _user: str) -> dict[str, Any] | None:
        self.asked.append(jpeg)
        return self.reply


class _Bound:
    """``bound_job_project`` of the test: the library the job runs in."""

    async def __aenter__(self) -> uuid.UUID:
        return PROJECT

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _Ctx:
    def __init__(self) -> None:
        self.job_id = uuid.UUID(int=1)
        self.params: dict[str, Any] = {}
        self.stop_after: int | None = None
        self.checks = 0

    def cancelled(self) -> bool:
        self.checks += 1
        return self.stop_after is not None and self.checks > self.stop_after

    async def progress(self, *_a: object, **_k: object) -> None:
        return None


class _World:
    """The seams of the job, replaced by the test: what the library holds and what the run stored."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        on: bool = True,
        indexed_on: bool = True,
        photos: int = 5,
        hidden: frozenset[int] = frozenset(),
        labeler: _Labeler | VlmLabeler | None = None,
        on_host: bool = True,
    ) -> None:
        self.stored: list[captions.MachineCaption] = []
        self.refreshed: list[int] = []
        self.marker: list[bool] = []
        self.labeler: Any = labeler or _Labeler({'caption': 'a dog on a beach'})
        self.keys = list(range(1, photos + 1))
        self.values = settings.values_of(
            {'machine_captions': on, 'captions_indexed_on': indexed_on}
        )
        for name, fake in {
            '_values': self._values,
            '_candidates': self._candidates,
            '_visible': lambda _p, keys: [k for k in keys if k not in hidden],
            '_eligible': self._eligible,
            '_describe': self._describe,
            '_store': self._store,
            '_captioned': self._captioned,
            '_keep_position': self._keep_position,
            '_refresh_documents': self._refresh,
            '_mark_indexed': self._mark,
        }.items():
            monkeypatch.setattr(captions, name, _async(fake), raising=False)
        self.hidden = hidden

        async def labeler_here() -> tuple[Any, bool]:
            return self.labeler, on_host

        monkeypatch.setattr(captions.settings, 'active_labeler_here', labeler_here)
        monkeypatch.setattr(captions, 'model_label', lambda: 'Qwen3-VL-4B')

        monkeypatch.setattr(captions, 'bound_job_project', lambda _ctx: _Bound())

    async def _values(self, _project: uuid.UUID) -> Any:
        return self.values

    async def _candidates(
        self, _project: uuid.UUID, after: int, limit: int
    ) -> list[tuple[int, str]]:
        done = {c.photo_key for c in self.stored}
        return [(k, f'img{k}') for k in self.keys if k > after and k not in done][:limit]

    async def _eligible(self, _project: uuid.UUID, keys: list[int]) -> list[int]:
        return [k for k in keys if k not in self.hidden]

    async def _describe(self, _project: uuid.UUID, image_id: str) -> bytes:
        return image_id.encode()

    async def _store(self, _project: uuid.UUID, rows: list[captions.MachineCaption]) -> None:
        self.stored.extend(rows)

    async def _keep_position(self, _project: uuid.UUID, value: int) -> None:
        self.values = dataclasses.replace(self.values, captions_after=value)

    async def _captioned(self, _project: uuid.UUID, after: int, limit: int) -> list[int]:
        return [k for k in sorted({c.photo_key for c in self.stored}) if k > after][:limit]

    async def _refresh(self, _project: uuid.UUID, keys: list[int]) -> None:
        self.refreshed.extend(keys)

    async def _mark(self, _project: uuid.UUID, value: bool) -> None:
        self.marker.append(value)


def _async(fn: Any) -> Any:
    async def run(*args: Any) -> Any:
        out = fn(*args)
        return await out if asyncio.iscoroutine(out) else out

    return run


def _run(ctx: _Ctx | None = None) -> dict[str, Any]:
    return asyncio.run(captions.run_captions_job(fake_job_context(ctx or _Ctx())))


def test_a_run_writes_one_caption_for_each_visible_photo_with_the_model_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, photos=3)
    result = _run()
    assert [(c.photo_key, c.text, c.model_label) for c in world.stored] == [
        (1, 'a dog on a beach', 'Qwen3-VL-4B'),
        (2, 'a dog on a beach', 'Qwen3-VL-4B'),
        (3, 'a dog on a beach', 'Qwen3-VL-4B'),
    ]
    assert result['captioned'] == 3
    assert len(world.labeler.asked) == 3


def test_a_hidden_or_locked_photo_gets_no_caption_and_is_never_sent_to_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, photos=4, hidden=frozenset({2, 3}))
    result = _run()
    assert [c.photo_key for c in world.stored] == [1, 4]
    assert world.labeler.asked == [b'img1', b'img4']
    assert result['skipped'] == 2


def test_a_photo_hidden_while_the_model_was_answering_is_not_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, photos=2)
    still: list[int] = []

    async def eligible(_project: uuid.UUID, keys: list[int]) -> list[int]:
        still.extend(keys)
        return [k for k in keys if k != 1]

    monkeypatch.setattr(captions, '_eligible', eligible)
    _run()
    assert [c.photo_key for c in world.stored] == [2]


def test_with_the_endpoint_off_this_host_the_job_asks_nothing_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, on_host=False)
    result = _run()
    assert world.stored == []
    assert world.labeler.asked == []
    assert result['stopped'] == 'endpoint_unavailable'


def test_the_switch_off_stops_the_job_before_any_photo(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(monkeypatch, on=False, indexed_on=False)
    result = _run()
    assert world.stored == []
    assert world.labeler.asked == []
    assert result['stopped'] == 'switch_off'


def test_a_run_ends_after_the_bound_of_photos(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(monkeypatch, photos=captions.RUN_MAX_PHOTOS + 40)
    result = _run()
    assert len(world.stored) == captions.RUN_MAX_PHOTOS
    assert result['stopped'] == 'run_bound'


def test_a_run_ends_after_the_bound_of_time(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(monkeypatch, photos=50)
    ticks = iter(range(0, 10_000, 200))
    monkeypatch.setattr(captions.time, 'monotonic', lambda: float(next(ticks)))
    result = _run()
    assert 0 < len(world.stored) < 50
    assert result['stopped'] == 'run_bound'


def test_a_cancelled_job_stops_between_photos(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(monkeypatch, photos=10)
    ctx = _Ctx()
    ctx.stop_after = 3
    result = _run(ctx)
    assert len(world.stored) < 10
    assert result['stopped'] == 'cancelled'


def test_a_model_that_answers_nothing_usable_writes_nothing_and_counts_each_photo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, photos=20, labeler=_Labeler(None))
    result = _run()
    assert world.stored == []
    assert len(world.labeler.asked) == 20
    assert result['failed'] == 20
    assert 'stopped' not in result


# --- a photo the model cannot describe, and an endpoint that fails ----------------------------


def _endpoint(monkeypatch: pytest.MonkeyPatch, answer: Any) -> tuple[VlmLabeler, list[str]]:
    """The real labeler over a mock transport: ``answer(image_id)`` is the endpoint's response to that photo."""
    monkeypatch.setattr(vlm_client, 'RETRY_WAIT_MIN_S', 0)
    monkeypatch.setattr(vlm_client, 'RETRY_WAIT_MAX_S', 0)
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = json.loads(request.content)['messages'][1]['content'][1]['image_url']['url']
        image_id = base64.b64decode(url.partition(',')[2]).decode()
        if image_id not in asked:
            asked.append(image_id)
        return answer(image_id)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    labeler = VlmLabeler(
        base_url='http://vlm.invalid/v1',
        model='m',
        client=client,
        requests_per_second=1000.0,
        usage_source=None,
    )
    return labeler, asked


def _says(content: str) -> httpx.Response:
    return httpx.Response(200, json={'choices': [{'message': {'content': content}}]})


_GOOD = _says('{"caption": "a dog on a beach"}')
_BAD = {f'img{k}' for k in range(1, 6)}


@pytest.mark.parametrize('how', ['no_usable_answer', 'picture_refused', 'cannot_be_rendered'])
def test_photos_that_always_fail_do_not_stop_the_others_from_being_captioned(
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    def answer(image_id: str) -> httpx.Response:
        if image_id not in _BAD:
            return _GOOD
        if how == 'picture_refused':
            return httpx.Response(400, json={'error': {'message': 'cannot read this image'}})
        return _says('I cannot tell')

    labeler, _asked = _endpoint(monkeypatch, answer)
    world = _World(monkeypatch, photos=15, labeler=labeler)

    if how == 'cannot_be_rendered':

        async def describe(_project: uuid.UUID, image_id: str) -> bytes:
            if image_id in _BAD:
                raise DerivedRenderError('the engine did not write the preview')
            return image_id.encode()

        monkeypatch.setattr(captions, '_describe', describe)

    first = _run()
    _run()

    assert [c.photo_key for c in world.stored] == list(range(6, 16))
    assert first['failed'] == 5
    assert 'stopped' not in first


def test_the_next_run_goes_on_where_this_one_stopped_and_starts_again_at_the_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labeler, asked = _endpoint(monkeypatch, lambda i: _says('no') if i in _BAD else _GOOD)
    world = _World(monkeypatch, photos=15, labeler=labeler)
    monkeypatch.setattr(captions, 'PAGE', 5)
    monkeypatch.setattr(captions, 'MAX_PAGES', 1)

    for _ in range(3):
        _run()
    assert [c.photo_key for c in world.stored] == list(range(6, 16))

    asked.clear()
    _run()  # finds the end of the list
    _run()  # and the failed photos are tried again, once per pass
    assert asked == [f'img{k}' for k in range(1, 6)]


@pytest.mark.parametrize(
    'answer',
    [
        lambda _i: httpx.Response(400, json={'error': {'message': 'this model takes no image'}}),
        lambda _i: _says('I cannot tell'),
    ],
    ids=['400_to_everything', 'never_json'],
)
def test_a_run_ends_after_25_photos_in_a_row_with_nothing_usable_and_keeps_its_place(
    monkeypatch: pytest.MonkeyPatch, answer: Any
) -> None:
    labeler, asked = _endpoint(monkeypatch, answer)
    world = _World(monkeypatch, photos=40, labeler=labeler)

    first = _run()

    assert (first['stopped'], first['failed'], len(asked)) == ('no_usable_answers', 25, 25)
    assert world.values.captions_after == 25
    second = _run()
    assert asked[25:] == [f'img{k}' for k in range(26, 41)]
    assert 'stopped' not in second


def test_one_usable_answer_starts_the_count_of_unusable_ones_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = {'img25', 'img50'}
    labeler, _asked = _endpoint(monkeypatch, lambda i: _GOOD if i in good else _says('no'))
    world = _World(monkeypatch, photos=60, labeler=labeler)

    result = _run()

    assert [c.photo_key for c in world.stored] == [25, 50]
    assert 'stopped' not in result


def _down(_image_id: str) -> httpx.Response:
    raise httpx.ConnectError('refused')


@pytest.mark.parametrize(
    'answer',
    [
        _down,
        lambda _i: httpx.Response(503, text='loading'),
        lambda _i: httpx.Response(401, json={'error': {'message': 'bad key'}}),
        lambda _i: httpx.Response(404, json={'error': {'message': 'no such model'}}),
    ],
    ids=['not_reached', 'http_503', 'refused_key', 'unknown_model'],
)
def test_a_model_that_keeps_failing_ends_the_run_with_nothing_written(
    monkeypatch: pytest.MonkeyPatch, answer: Any
) -> None:
    labeler, asked = _endpoint(monkeypatch, answer)
    world = _World(monkeypatch, photos=30, labeler=labeler)

    result = _run()

    assert world.stored == []
    assert len(asked) == captions.FAILURES_BEFORE_STOP
    assert result['stopped'] == 'endpoint_failing'


def test_the_documents_follow_the_switch_before_anything_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, on=False, indexed_on=True)
    world.stored.extend(
        [captions.MachineCaption(7, 'x', 'm'), captions.MachineCaption(9, 'y', 'm')]
    )
    result = _run()
    assert world.refreshed == [7, 9]
    assert world.marker == [False]
    assert result['indexed'] == 2


def test_the_caption_text_is_the_models_sentence_cleaned_and_bounded() -> None:
    assert captions.caption_text(None) is None
    assert captions.caption_text({}) is None
    assert captions.caption_text({'caption': 7}) is None
    assert captions.caption_text({'caption': '  \n '}) is None
    assert captions.caption_text({'caption': ' A dog\n on  a beach '}) == 'A dog on a beach'
    long = captions.caption_text({'caption': 'word ' * 400})
    assert long is not None
    assert len(long) <= captions.CAPTION_MAX
    assert long.endswith('…')


def test_the_job_kind_is_a_library_job_with_its_own_exclusive_group() -> None:
    kind = KINDS['library_captions']
    assert kind.queue == TaskQueues.LIBRARY
    assert kind.exclusive_group == 'library_captions'
    assert kind.task_name == 'op.library_captions.run'
    assert kind.soft_limit_s > captions.RUN_MAX_SECONDS


# --- the tick ---------------------------------------------------------------------------------


def _tick(
    monkeypatch: pytest.MonkeyPatch, *, wants: bool, kind: str = 'library'
) -> list[tuple[str, str]]:
    started: list[tuple[str, str]] = []

    async def for_each(lock: int, body: Any, *, task: str) -> TickReport:
        assert task == 'op.periodic.library_captions'
        project = TickProject(PROJECT, 'lib', 1, fake_project_record(SimpleNamespace(kind=kind)))
        await body(project)
        return TickReport()

    async def wants_run(_project: uuid.UUID) -> bool:
        return wants

    async def start(_project: Any, job_kind: str, key: str) -> bool:
        started.append((job_kind, key))
        return True

    monkeypatch.setattr(library_captions, 'for_each_project', for_each)
    monkeypatch.setattr(library_captions.captions, 'wants_run', wants_run)
    monkeypatch.setattr(library_captions, 'start_job_or_busy', start)
    asyncio.run(library_captions.tick(dt.datetime(2026, 12, 15, 10, 25, tzinfo=dt.UTC)))
    return started


def test_the_tick_queues_one_run_an_hour_for_a_library_with_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _tick(monkeypatch, wants=True) == [
        (
            'library_captions',
            f'library_captions:lib:{int(dt.datetime(2026, 12, 15, 10, tzinfo=dt.UTC).timestamp()) // 3600}',
        )
    ]


def test_the_tick_queues_nothing_when_there_is_no_work_or_the_project_is_a_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _tick(monkeypatch, wants=False) == []
    assert _tick(monkeypatch, wants=True, kind='workspace') == []


# --- the question of whether there is work ----------------------------------------------------


def _wants(
    monkeypatch: pytest.MonkeyPatch,
    *,
    on: bool = True,
    indexed_on: bool = True,
    on_host: bool = True,
    pending: list[tuple[int, str]] | None = None,
) -> bool:
    world = _World(monkeypatch, on=on, indexed_on=indexed_on, on_host=on_host)

    async def candidates(_project: uuid.UUID, after: int, limit: int) -> list[tuple[int, str]]:
        return [row for row in (pending or []) if row[0] > after][:limit]

    monkeypatch.setattr(captions, '_candidates', candidates)
    assert world is not None
    return asyncio.run(captions.wants_run(PROJECT))


def test_there_is_work_for_a_photo_the_model_may_caption(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _wants(monkeypatch, pending=[(1, 'a')]) is True


def test_there_is_no_work_with_the_endpoint_off_this_host_or_the_switch_off_or_no_photo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _wants(monkeypatch, on_host=False, pending=[(1, 'a')]) is False
    assert _wants(monkeypatch, on=False, indexed_on=False, pending=[(1, 'a')]) is False
    assert _wants(monkeypatch, pending=[]) is False


def test_documents_that_disagree_with_the_switch_are_work_even_with_no_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _wants(monkeypatch, on=False, indexed_on=True, on_host=False) is True
