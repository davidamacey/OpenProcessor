"""A memory made from a person's words, without a database and with a fake model: no endpoint means the
meaning of the words alone, an answer that fails the rule schema is dropped, a rule that keeps too few
photos is dropped, no request holds a picture, the small title model is never asked, and a job that runs
twice makes one memory."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.vector_search import Hit
from src.domain.memory_selection import Shot
from src.schemas.curation.library_create import MemoryFromPromptRequest
from src.services.labeling import vlm_endpoints, vlm_factory, vlm_prompt_resolution
from src.services.labeling.vlm_labeler import VlmLabeler
from src.services.library.memories import from_prompt as fp
from src.services.library.memories.eligibility import Eligibility
from src.services.library.memories.shots import Pool
from src.services.library.query import BuiltList
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.db.queries.keyset import SortSpec
    from src.services.library.memories.from_prompt import TextTower

PROJECT = uuid.UUID(int=7)
DAY = dt.date(2026, 6, 4)
ELIGIBLE = Eligibility(('s.taken_local IS NOT NULL', 'NOT s.hidden'), {'xe_1': 'v'})
RULE = {'match': 'all', 'rules': [{'field': 'year', 'op': 'in', 'value': ['2019']}]}
TAKEN = dt.datetime.combine(dt.date(2019, 6, 1), dt.time.min)
TOWER = SimpleNamespace(pe_encoder=None, executor=None)


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


class World:
    """What the statements answer, and what the job searched and wrote."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.hits: list[Hit] = [Hit(k, 0.5) for k in range(1, 41)]
        self.rule_hits: list[Hit] | None = None
        self.searches: list[dict[str, Any]] = []
        self.written: list[Any] = []
        self.stored: Any = None
        self.shot_keys: list[int] = []
        self.built_with: list[Any] = []
        patch = monkeypatch.setattr

        async def frame_space() -> Any:
            return SimpleNamespace(model_key='pe_core_l14_336', model_version=1)

        async def encode(*_a: Any) -> Any:
            return SimpleNamespace(literal='[0.1,0.2]')

        async def eligibility(*_a: Any) -> Eligibility:
            return ELIGIBLE

        @asynccontextmanager
        async def tx(session: Any, _project: Any) -> AsyncIterator[Any]:
            yield session

        async def profile(*_a: Any) -> Any:
            from src.schemas.curation.memories_profile import MemoriesProfileBody

            return MemoriesProfileBody()

        async def stored(*_a: Any) -> Any:
            return self.stored

        async def search_space(
            _s: Any, _p: Any, _space: Any, literal: str, where: Any, **kw: Any
        ) -> Any:
            self.searches.append(
                {'literal': literal, 'where': where.where, 'params': where.params, **kw}
            )
            ruled = 'RULE_TEST' in where.where  # the real library search cuts these at the floor
            return SimpleNamespace(
                hits=self.rule_hits if ruled and self.rule_hits is not None else self.hits
            )

        async def shots_of(_s: Any, _p: Any, keys: list[int], *_a: Any) -> Pool:
            self.shot_keys = list(keys)
            return Pool(
                tuple(Shot(k, TAKEN + dt.timedelta(days=k), 0.9 - k / 1000) for k in keys), {}
            )

        async def read_values(*_a: Any) -> Any:
            return SimpleNamespace(language='en')

        async def analyser(*_a: Any, **_k: Any) -> int:
            return 7

        async def library_scope(*_a: Any, **_k: Any) -> Any:
            return None

        def build(_scope: Any, spec: Any, **_k: Any) -> Any:
            self.built_with.append(spec.rule)
            if spec.rule is None:
                return BuiltList(('VIEW_TEST',), {}, cast('SortSpec', None), ())
            return BuiltList(('VIEW_TEST', 'RULE_TEST'), {'prm_1': 'x'}, cast('SortSpec', None), ())

        async def write(
            _project: Any, plan: Any, existing: Any, analyser_id: int, version: str
        ) -> int:
            self.written.append((plan, existing, analyser_id, version))
            self.stored = SimpleNamespace(entity_id=uuid.UUID(int=99), name=plan.title)
            return 5

        patch(fp.search, 'frame_space', frame_space)
        patch(fp.search, 'encode_query_text', encode)
        patch(fp, 'eligibility', eligibility)
        patch(fp, 'async_session_factory', lambda: _Session)
        patch(fp, 'project_tx', tx)
        patch(fp, 'load_profile', profile)
        patch(fp, '_stored', stored)
        patch(fp.search, 'search_space', search_space)
        patch(fp.shots, 'shots_of', shots_of)
        patch(fp.library_settings, 'read_values', read_values)
        patch(fp, 'memories_analyser', analyser)
        patch(fp.query, 'library_scope', library_scope)
        patch(fp.query, 'build', build)
        patch(fp, 'write_memory', write)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


def _make(
    *, ask: Any = None, length: str = 'standard', prompt: str = 'the beach in summer'
) -> dict[str, Any]:
    async def no_rule(_prompt: str, _day: dt.date) -> None:
        return None

    return asyncio.run(
        fp.make_memory(
            PROJECT,
            subject='prompt:job-1',
            prompt=prompt,
            length=length,
            tower=cast('TextTower', TOWER),
            ask=ask or no_rule,
            today=DAY,
        )
    )


class _Asker:
    """The model's answer ``rule`` to every prompt, remembering the prompts it was asked."""

    def __init__(self, rule: dict[str, Any] | None) -> None:
        self.rule = rule
        self.seen: list[str] = []

    async def __call__(self, prompt: str, _day: dt.date) -> dict[str, Any] | None:
        self.seen.append(prompt)
        return self.rule


def _asking(rule: dict[str, Any] | None) -> _Asker:
    return _Asker(rule)


# --- the meaning of the words alone ----------------------------------------------------------


def test_no_endpoint_means_the_meaning_of_the_words_alone(world: World) -> None:
    result = _make()
    assert result['created'] == 1
    assert result['rule'] is False
    assert result['memory_id'] == str(uuid.UUID(int=99))
    (search,) = world.searches
    assert search['literal'] == '[0.1,0.2]'
    # the library's views and the eligibility, no rule
    assert search['where'] == ' AND '.join(('VIEW_TEST', *ELIGIBLE.where))
    assert world.built_with == [None]
    ((plan, existing, analyser_id, _version),) = world.written
    assert existing is None
    assert analyser_id == 7
    assert plan.candidate.kind == 'prompt'
    assert plan.candidate.subject == 'prompt:job-1'
    assert plan.subtitle is None, 'the title already says the words'
    assert plan.title == 'The beach in summer'
    assert plan.title_source == 'template'


def test_the_photos_are_the_hits_above_the_floor_of_the_model(world: World) -> None:
    world.hits = [Hit(1, 0.1), Hit(2, 0.8), Hit(3, 0.9)] + [Hit(k, 0.2) for k in range(10, 20)]
    _make()
    assert 3 not in world.shot_keys  # cosine 0.1 is under the 0.121 floor of the model
    assert 2 in world.shot_keys  # 0.2 is above it
    assert set(world.shot_keys) == {1, 2, *range(10, 20)}


def test_every_photo_chosen_comes_from_the_hits_the_eligibility_kept(world: World) -> None:
    _make()
    ((plan, *_rest),) = world.written
    assert {p.shot.photo_key for p in plan.selection.picks} <= {h.item_key for h in world.hits}


def test_the_length_sets_how_many_photos(world: World) -> None:
    sizes = {}
    for length in ('short', 'standard', 'long'):
        world.written.clear()
        world.stored = None
        world.hits = [Hit(k, 0.5) for k in range(1, 151)]
        _make(length=length)
        sizes[length] = len(world.written[0][0].selection.picks)
    assert sizes['short'] < sizes['standard'] < sizes['long']
    assert sizes['standard'] <= 24 + 4  # the profile's 24, give or take the people it must cover


def test_too_few_photos_is_no_memory_and_says_why(world: World) -> None:
    world.hits = [Hit(k, 0.5) for k in range(1, 4)]
    assert _make() == {'created': 0, 'photos': 3, 'skipped': 'too_few_photos'}
    assert world.written == []


def test_one_scene_shot_many_times_is_no_memory_and_counts_the_distinct_photos(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Many photos match, but they are one burst: the thinning leaves one, which is not a memory."""

    async def burst(_s: Any, _p: Any, keys: list[int], *_a: Any) -> Pool:
        return Pool(tuple(Shot(k, TAKEN + dt.timedelta(seconds=k / 10), 0.9) for k in keys), {})

    monkeypatch.setattr(fp.shots, 'shots_of', burst)
    assert _make() == {'created': 0, 'photos': 1, 'skipped': 'too_few_photos'}
    assert world.written == []


def test_a_job_that_runs_again_finds_its_memory_and_makes_no_second_one(world: World) -> None:
    world.stored = SimpleNamespace(entity_id=uuid.UUID(int=5), name='Your memory')
    result = _make()
    assert result['memory_id'] == str(uuid.UUID(int=5))
    assert result['resumed'] is True
    assert world.written == []


# --- the rule ---------------------------------------------------------------------------------


def test_a_rule_narrows_the_search_inside_the_eligibility(world: World) -> None:
    world.rule_hits = [Hit(k, 0.5) for k in range(1, 21)]
    result = _make(ask=_asking(RULE))
    assert result['rule'] is True
    (search,) = world.searches
    assert search['where'] == ' AND '.join(('VIEW_TEST', 'RULE_TEST', *ELIGIBLE.where))
    assert search['params']['prm_1'] == 'x'
    assert search['params']['xe_1'] == 'v'  # the eligibility's own values ride along
    assert world.built_with == [RULE]
    assert len(world.shot_keys) == 20


def test_the_photos_of_a_rule_are_cut_at_the_same_floor(world: World) -> None:
    world.rule_hits = [Hit(k, 0.95) for k in range(1, 21)]  # cosine 0.05: under the floor
    result = _make(ask=_asking(RULE))
    assert (
        result['rule'] is False
    )  # nothing is left of the rule's photos, so the words alone are used
    assert len(world.shot_keys) == 40


def test_a_rule_that_keeps_too_few_photos_falls_back_to_the_words(world: World) -> None:
    world.rule_hits = [Hit(1, 0.5), Hit(2, 0.5)]
    result = _make(ask=_asking(RULE))
    assert result['rule'] is False
    assert len(world.searches) == 2
    assert 'RULE_TEST' not in world.searches[1]['where']
    assert world.built_with == [RULE, None]
    assert len(world.shot_keys) == 40


def test_the_model_is_asked_once_with_the_words(world: World) -> None:
    ask = _asking(None)
    _make(ask=ask)
    assert ask.seen == ['the beach in summer']


# --- the model --------------------------------------------------------------------------------


def _labeler(reply: str | None, seen: list[dict[str, Any]]) -> VlmLabeler:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        if reply is None:
            return httpx.Response(503, json={'error': 'down'})
        return httpx.Response(200, json={'choices': [{'message': {'content': reply}}]})

    return VlmLabeler(
        base_url='http://vlm.invalid/v1',
        model='m',
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        requests_per_second=1000.0,
        usage_source=None,
    )


def _rule_from(reply: str | None) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []
    got = asyncio.run(fp.rule_from(_labeler(reply, seen), 'summer 2019', DAY))
    return got, seen


def test_a_rule_that_follows_the_schema_is_used() -> None:
    got, _seen = _rule_from(json.dumps({'rule': RULE}))
    assert got == RULE


@pytest.mark.parametrize(
    'reply',
    [
        None,  # the call failed
        'not json',
        json.dumps({'rule': None}),
        json.dumps({'other': 1}),
        json.dumps({'rule': {'match': 'all', 'rules': []}}),
        json.dumps(
            {'rule': {'match': 'some', 'rules': [{'field': 'year', 'op': 'in', 'value': ['2019']}]}}
        ),
        json.dumps(
            {
                'rule': {
                    'match': 'all',
                    'rules': [{'field': 'year', 'op': 'like', 'value': ['2019']}],
                }
            }
        ),
        json.dumps(
            {'rule': {'match': 'all', 'rules': [{'field': 'year', 'op': 'in', 'value': 2019}]}}
        ),
        # a field the model was not told about: a person is an id of this library it cannot know
        json.dumps(
            {
                'rule': {
                    'match': 'all',
                    'rules': [{'field': 'person', 'op': 'contains_any', 'value': ['ana']}],
                }
            }
        ),
    ],
)
def test_an_answer_that_fails_the_schema_is_no_rule(reply: str | None) -> None:
    got, _seen = _rule_from(reply)
    assert got is None


def test_no_request_holds_a_picture_and_names_only_the_fields_it_may_use() -> None:
    _got, seen = _rule_from(json.dumps({'rule': None}))
    (request,) = seen
    assert [m['role'] for m in request['messages']] == ['system', 'user']
    assert all(isinstance(m['content'], str) for m in request['messages'])
    assert 'image' not in json.dumps(request)
    assert request['messages'][1]['content'] == 'summer 2019'
    system = request['messages'][0]['content']
    assert '2026-06-04' in system
    for field in fp.RULE_FIELDS:
        assert f'- {field} (' in system
    assert '- person (' not in system


def test_a_failed_schema_check_leaves_the_words_alone(world: World) -> None:
    async def ask(prompt: str, day: dt.date) -> dict[str, Any] | None:
        return fp._checked({'rule': {'field': 'person'}})

    result = _make(ask=ask)
    assert result['rule'] is False
    assert len(world.searches) == 1


def test_a_project_with_no_endpoint_asks_no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    async def refresh() -> None:
        return None

    monkeypatch.setattr(vlm_endpoints, 'refresh_vlm_state', refresh)
    monkeypatch.setattr(vlm_endpoints, 'active_vlm_endpoint', lambda: None)
    assert asyncio.run(fp.ask_rule('x', DAY)) is None


def test_an_endpoint_that_policy_refuses_leaves_the_words_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refresh() -> None:
        return None

    def refused() -> Any:
        raise vlm_endpoints.VlmEndpointUnavailableError('the active endpoint cannot be resolved')

    monkeypatch.setattr(vlm_endpoints, 'refresh_vlm_state', refresh)
    monkeypatch.setattr(vlm_endpoints, 'active_vlm_endpoint', refused)
    assert asyncio.run(fp.ask_rule('x', DAY)) is None


def test_an_active_endpoint_is_asked_through_the_projects_pack_and_records_no_usage_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refresh() -> None:
        return None

    endpoint, pack = object(), object()
    built: dict[str, Any] = {}

    def labeler_for(e: Any, p: Any, *, usage_source: str | None) -> Any:
        built.update(endpoint=e, pack=p, usage_source=usage_source)
        return _labeler(json.dumps({'rule': RULE}), [])

    monkeypatch.setattr(vlm_endpoints, 'refresh_vlm_state', refresh)
    monkeypatch.setattr(vlm_endpoints, 'active_vlm_endpoint', lambda: endpoint)
    monkeypatch.setattr(vlm_prompt_resolution, 'active_prompt_pack', lambda: pack)
    monkeypatch.setattr(vlm_factory, 'labeler_for', labeler_for)
    assert asyncio.run(fp.ask_rule('summer 2019', DAY)) == RULE
    assert built == {'endpoint': endpoint, 'pack': pack, 'usage_source': None}


def test_the_small_title_model_is_never_asked_for_a_rule() -> None:
    text = Path(fp.__file__).read_text(encoding='utf-8')
    assert 'memories.titles' not in text  # the title model's module (prompt and schema) is not used
    assert 'vlm_titles' not in text  # nor its setting


# --- the route's job --------------------------------------------------------------------------


def _start(monkeypatch: pytest.MonkeyPatch, *, on: bool) -> dict[str, Any]:
    asked: dict[str, Any] = {}

    async def enabled(*_a: Any) -> bool:
        return on

    async def start_job(_session: Any, kind: str, project: Any, **fields: Any) -> Any:
        asked.update(kind=kind, project=project, **fields)
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=9)))

    monkeypatch.setattr(fp, 'memories_enabled', enabled)
    monkeypatch.setattr(fp, 'start_job', start_job)
    return asked


def test_the_route_queues_the_job_with_the_words_and_the_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _start(monkeypatch, on=True)
    body = MemoryFromPromptRequest(prompt='  the   beach\nin summer ', length='long')
    got = asyncio.run(fp.start(fake_session(), PROJECT, body))
    assert got == str(uuid.UUID(int=9))
    assert asked['kind'] == 'library_memory_from_prompt'
    assert asked['params'] == {'prompt': 'the beach in summer', 'length': 'long'}


def test_the_route_refuses_while_memories_are_off_and_for_blank_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _start(monkeypatch, on=False)
    with pytest.raises(RequestRejectedError) as off:
        asyncio.run(
            fp.start(fake_session(), PROJECT, MemoryFromPromptRequest(prompt='x', length='short'))
        )
    assert off.value.status_code == 409
    _start(monkeypatch, on=True)
    with pytest.raises(RequestRejectedError) as blank:
        asyncio.run(
            fp.start(fake_session(), PROJECT, MemoryFromPromptRequest(prompt='   ', length='short'))
        )
    assert blank.value.status_code == 422
    assert asked == {}


def test_a_long_prompt_is_cut_at_a_word_for_the_title() -> None:
    words = fp.title_words(
        '  our  hikes in autumn, with the dog and the children, over many years '
    )
    assert words == 'Our hikes in autumn, with the dog and the…'
    assert fp.title_words('beach') == 'Beach'


def test_the_words_go_under_the_title_only_when_the_title_cut_them() -> None:
    long = 'our hikes in autumn, with the dog and the children, over many years'
    assert fp._subtitle('beach') is None
    assert fp._subtitle(long) == long
