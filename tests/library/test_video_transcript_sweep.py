"""The two-minute sweep of the OpenTranscribe connection (``services/library/video/transcript_link.py`` and
``services/periodic/video_transcript.py``): when the link row is written, no sign-in storm after a refusal, a
local address only, the bounded polls, the 48-hour rule, the per-library switch and the idempotency keys. The
database reads and the job start are replaced by fakes (the statements are in ``tests/db/test_video_plans.py``)."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from clients._fake_opentranscribe import PASSWORD, USER, FakeOpenTranscribe, use_password_file
from pydantic import SecretStr

from src.clients import opentranscribe as ot
from src.config.opentranscribe import TranscribeSettings
from src.db.repos import jobs as jobs_repo, video_transcripts as repo
from src.domain import video_transcript as rules
from src.domain.video_transcript import link_words
from src.services.erasure.transcripts import Removal
from src.services.library import settings as library_settings
from src.services.library.video import transcript_link as link
from src.services.periodic import video_transcript as sweep_module


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

NOW = dt.datetime(2026, 12, 3, 12, 0, tzinfo=dt.UTC)
PROJECT = uuid.UUID(int=7)
URL = 'http://192.168.1.20:5174'


def settings(**kw: Any) -> TranscribeSettings:
    base: dict[str, Any] = {'url': URL, 'username': USER, 'password': SecretStr(PASSWORD)}
    return TranscribeSettings(**{**base, **kw})


class MemoryCache:
    def __init__(self) -> None:
        self.token: str | None = None

    async def get(self) -> str | None:
        return self.token

    async def set(self, token: str, ttl_s: int) -> None:
        self.token = token

    async def delete(self) -> None:
        self.token = None


def opener_for(fake: FakeOpenTranscribe) -> Any:
    async def opener(found: TranscribeSettings) -> ot.OpenTranscribeClient:
        return await link.open_client(found, MemoryCache(), transport=fake.transport())

    return opener


def old_link(
    state: str,
    *,
    code: str | None = None,
    ago_s: int = 0,
    found: TranscribeSettings | None = None,
    left: int = 0,
) -> link.Link:
    return link.Link(
        state, code, NOW - dt.timedelta(seconds=ago_s), (found or settings()).config_id, left
    )


# --- the address ----------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'url', ['http://8.8.8.8:5174', 'https://1.1.1.1', 'http://no-such-host.invalid:5174']
)
async def test_an_address_off_this_network_is_refused_with_no_request_at_all(url: str) -> None:
    fake = FakeOpenTranscribe()
    with pytest.raises(ot.TranscribeRefusedError) as raised:
        await link.open_client(settings(url=url), MemoryCache(), transport=fake.transport())
    assert raised.value.code == 'transcribe_url_remote'
    assert fake.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'url', ['http://192.168.1.20:5174', 'http://127.0.0.1:5174', 'http://10.0.0.5']
)
async def test_a_private_or_loopback_address_is_accepted(url: str) -> None:
    client = await link.open_client(
        settings(url=url), MemoryCache(), transport=FakeOpenTranscribe().transport()
    )
    assert isinstance(client, ot.OpenTranscribeClient)
    await client.aclose()


@pytest.mark.asyncio
async def test_a_worker_with_no_password_opens_the_client_and_names_the_variable_only_when_it_must_sign_in() -> (
    None
):
    fake = FakeOpenTranscribe()
    client = await link.open_client(
        settings(password=SecretStr('')), MemoryCache(), transport=fake.transport()
    )
    with pytest.raises(ot.TranscribeNotConfiguredError) as raised:
        await client.info(str(uuid.uuid4()))
    assert raised.value.variable == 'OP_TRANSCRIBE_PASSWORD_FILE'
    assert fake.requests == []
    cache = MemoryCache()
    cache.token = 'token-kept-by-the-sweep'
    fake.tokens.add('token-kept-by-the-sweep')
    sending = await link.open_client(
        settings(password=SecretStr('')), cache, transport=fake.transport()
    )
    assert await sending.info(fake.add_file().uuid) is not None
    assert fake.calls('POST', '/api/auth/token') == []


@pytest.mark.asyncio
async def test_no_address_is_not_configured_and_opens_nothing() -> None:
    with pytest.raises(ot.TranscribeNotConfiguredError) as raised:
        await link.open_client(settings(url=''), MemoryCache())
    assert raised.value.variable == 'OP_TRANSCRIBE_URL'


# --- the probe and the link row -------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_ready_server_and_a_good_login_is_connected_and_hands_back_the_client() -> None:
    fake = FakeOpenTranscribe()
    new, client = await link.probe(settings(), None, NOW, opener=opener_for(fake))
    assert (new.state, new.code) == ('connected', None)
    assert client is not None
    assert len(fake.calls('POST', '/api/auth/token')) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_a_server_that_is_not_ready_or_down_is_unreachable_and_never_signs_in() -> None:
    not_ready = FakeOpenTranscribe(ready=False)
    new, client = await link.probe(settings(), None, NOW, opener=opener_for(not_ready))
    assert (new.state, client) == ('unreachable', None)
    assert not_ready.calls('POST', '/api/auth/token') == []
    down = FakeOpenTranscribe(down=True)
    new, client = await link.probe(settings(), None, NOW, opener=opener_for(down))
    assert (new.state, client) == ('unreachable', None)


@pytest.mark.asyncio
async def test_a_wrong_password_and_a_two_step_user_are_refused_with_their_codes() -> None:
    new, _ = await link.probe(
        settings(password=SecretStr('wrong')), None, NOW, opener=opener_for(FakeOpenTranscribe())
    )
    assert (new.state, new.code) == ('refused', 'transcribe_login')
    new, _ = await link.probe(
        settings(), None, NOW, opener=opener_for(FakeOpenTranscribe(mfa=True))
    )
    assert (new.state, new.code) == ('refused', 'transcribe_mfa')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('given', 'code'),
    [({'username': ''}, 'missing_user'), ({'password': SecretStr('')}, 'missing_login')],
)
async def test_a_missing_user_or_password_is_not_configured_with_a_code_that_names_it(
    given: dict[str, Any], code: str
) -> None:
    fake = FakeOpenTranscribe()
    new, client = await link.probe(settings(**given), None, NOW, opener=opener_for(fake))
    assert (new.state, new.code, client) == ('not_configured', code, None)
    assert fake.requests == []


@pytest.mark.asyncio
async def test_no_sign_in_is_tried_again_within_an_hour_of_a_refusal() -> None:
    fake = FakeOpenTranscribe()
    refused = old_link('refused', code='transcribe_login', ago_s=3_599)
    new, client = await link.probe(settings(), refused, NOW, opener=opener_for(fake))
    assert new is refused
    assert client is None
    assert fake.requests == []


@pytest.mark.asyncio
async def test_after_an_hour_or_a_changed_user_the_sign_in_is_tried_again() -> None:
    fake = FakeOpenTranscribe()
    new, client = await link.probe(
        settings(),
        old_link('refused', code='transcribe_login', ago_s=3_601),
        NOW,
        opener=opener_for(fake),
    )
    assert new.state == 'connected'
    assert client is not None
    await client.aclose()
    other = FakeOpenTranscribe()
    stale_config = old_link(
        'refused', code='transcribe_login', ago_s=10, found=settings(username='someone-else')
    )
    new, client = await link.probe(settings(), stale_config, NOW, opener=opener_for(other))
    assert new.state == 'connected'
    assert client is not None
    await client.aclose()


def test_the_link_row_is_written_on_a_change_and_after_ten_minutes_never_in_between() -> None:
    same = old_link('connected', ago_s=599)
    assert not link.should_write(same, dataclasses.replace(same, checked_at=NOW), NOW)
    assert link.should_write(old_link('connected', ago_s=601), old_link('connected'), NOW)
    assert link.should_write(same, old_link('unreachable'), NOW)
    assert link.should_write(same, old_link('connected', found=settings(username='x')), NOW)
    assert link.should_write(None, old_link('connected'), NOW)
    assert link.should_write(
        old_link('refused', code='transcribe_login'),
        old_link('refused', code='transcribe_mfa'),
        NOW,
    )


def test_the_link_row_round_trips_without_the_password() -> None:
    value = old_link('refused', code='transcribe_login', left=4).as_value()
    assert PASSWORD not in str(value)
    assert link.Link.from_value(value) == old_link('refused', code='transcribe_login', left=4)


# --- polling the files sent -----------------------------------------------------------------


@dataclass
class Jobs:
    started: list[tuple[str, dict[str, str]]] = field(default_factory=list)
    busy: set[str] = field(default_factory=set)
    failed: list[int] = field(default_factory=list)
    asked: list[int] = field(default_factory=list)


@pytest.fixture
def jobs(monkeypatch: pytest.MonkeyPatch) -> Jobs:
    record = Jobs()

    async def start(
        project: Any,
        kind: str,
        key: str,
        *,
        params: dict[str, str] | None = None,
        new_only: bool = False,
        **_k: Any,
    ) -> bool:
        if key in record.busy or (new_only and any(k == key for k, _ in record.started)):
            return False
        record.started.append((key, params or {}))
        return True

    async def run_sync(fn: Any) -> Any:
        return fn(None)

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield SimpleNamespace(run_sync=run_sync)

    @contextlib.asynccontextmanager
    async def tx(_s: Any, _p: Any) -> Any:
        yield

    async def analyser(_s: Any) -> int:
        return 1

    async def none_held(*_a: Any) -> list[tuple[int, uuid.UUID]]:
        return []

    monkeypatch.setattr(repo, 'held', none_held)
    monkeypatch.setattr(jobs_repo, 'active_param_values', lambda *_a: set())

    async def set_ledger(
        _s: Any, _p: Any, photo: int, _a: int, state: str, reason: str | None
    ) -> None:
        assert (state, reason) == ('failed', 'ot_stuck')
        record.failed.append(photo)

    monkeypatch.setattr(link, 'start_job_or_busy', start)
    monkeypatch.setattr(link, 'async_session_factory', lambda: session)
    monkeypatch.setattr(link, 'project_tx', tx)
    monkeypatch.setattr(link, '_analyser', analyser)
    monkeypatch.setattr(repo, 'set_ledger', set_ledger)
    return record


def client_for(fake: FakeOpenTranscribe) -> ot.OpenTranscribeClient:
    return ot.OpenTranscribeClient(settings(), MemoryCache(), transport=fake.transport())


SLOT = int(NOW.timestamp()) // rules.READ_AGAIN_AFTER_S


def polls(fake: FakeOpenTranscribe) -> int:
    return sum(r.method == 'GET' and r.path.startswith('/api/files/') for r in fake.requests)


def waiting_row(key: int, ref: str, *, ago_s: int = 60) -> repo.Waiting:
    return repo.Waiting(key, uuid.UUID(int=key), ref, NOW - dt.timedelta(seconds=ago_s))


@pytest.mark.asyncio
async def test_a_finished_file_starts_its_video_job_a_running_one_does_not(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenTranscribe()
    done, running, failed = (fake.add_file(s) for s in ('completed', 'processing', 'error'))
    rows = [waiting_row(1, done.uuid), waiting_row(2, running.uuid), waiting_row(3, failed.uuid)]

    async def waiting(_s: Any, _p: Any, n: int) -> list[repo.Waiting]:
        assert n == 200
        return rows

    monkeypatch.setattr(repo, 'waiting', waiting)
    started = await link.poll_waiting(
        PROJECT, client_for(fake), NOW, deadline=1e9, clock=lambda: 0.0
    )
    assert started == 2
    assert [k for k, _ in jobs.started] == [
        f'library_video_transcript:{uuid.UUID(int=1)}:{done.uuid}:completed:{SLOT}',
        f'library_video_transcript:{uuid.UUID(int=3)}:{failed.uuid}:error:{SLOT}',
    ]
    assert jobs.started[0][1] == {'image_id': str(uuid.UUID(int=1))}


def _first_file_fails(
    monkeypatch: pytest.MonkeyPatch, error: ot.TranscribeError
) -> tuple[ot.OpenTranscribeClient, str]:
    """Two waiting files; asking about the first raises ``error``. Returns the client and the second file's id."""
    fake = FakeOpenTranscribe()
    odd, fine = fake.add_file('completed'), fake.add_file('completed')

    async def waiting(_s: Any, _p: Any, _n: int) -> list[repo.Waiting]:
        return [waiting_row(1, odd.uuid), waiting_row(2, fine.uuid)]

    monkeypatch.setattr(repo, 'waiting', waiting)
    client = client_for(fake)
    ask = client.info

    async def info(file_id: str) -> Any:
        if file_id == odd.uuid:
            raise error
        return await ask(file_id)

    monkeypatch.setattr(client, 'info', info)
    return client, fine.uuid


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error',
    [
        ot.TranscribeAnswerError('a status OpenTranscribe does not define'),
        ot.TranscribeHeldError('the file is held'),
        ot.TranscribeUnreachableError('the server answered 500'),
        ot.TranscribeRefusedError('transcribe_not_allowed'),
    ],
    ids=['odd_answer', 'held', 'server_error', 'not_allowed'],
)
async def test_one_file_that_cannot_be_asked_about_does_not_hold_up_the_others(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch, error: ot.TranscribeError
) -> None:
    client, fine = _first_file_fails(monkeypatch, error)
    assert await link.poll_waiting(PROJECT, client, NOW, deadline=1e9, clock=lambda: 0.0) == 1
    assert [k for k, _ in jobs.started] == [
        f'library_video_transcript:{uuid.UUID(int=2)}:{fine}:completed:{SLOT}'
    ]


def _waiting_files(
    monkeypatch: pytest.MonkeyPatch, n: int, *, before: Callable[[FakeOpenTranscribe, int], None]
) -> tuple[ot.OpenTranscribeClient, list[str]]:
    """``n`` finished files that wait; ``before(fake, i)`` runs before the ``i``-th is asked about. Returns the
    client and the ids asked about."""
    fake = FakeOpenTranscribe()
    rows = [waiting_row(k + 1, fake.add_file('completed').uuid) for k in range(n)]

    async def waiting(_s: Any, _p: Any, _n: int) -> list[repo.Waiting]:
        return rows

    monkeypatch.setattr(repo, 'waiting', waiting)
    client = client_for(fake)
    ask = client.info
    asked: list[str] = []

    async def info(file_id: str) -> Any:
        asked.append(file_id)
        before(fake, len(asked))
        return await ask(file_id)

    monkeypatch.setattr(client, 'info', info)
    return client, asked


@pytest.mark.asyncio
async def test_a_server_that_dies_mid_sweep_ends_the_asking_after_three_files(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    def dies_at_the_third(fake: FakeOpenTranscribe, asked: int) -> None:
        fake.down = asked >= 3

    client, asked = _waiting_files(monkeypatch, 10, before=dies_at_the_third)
    with pytest.raises(ot.TranscribeUnreachableError):
        await link.poll_waiting(PROJECT, client, NOW, deadline=1e9, clock=lambda: 0.0)
    assert (len(asked), len(jobs.started)) == (5, 2)


@pytest.mark.asyncio
async def test_three_files_a_ready_server_cannot_answer_about_do_not_end_the_asking(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    def the_oldest_three_break_it(_fake: FakeOpenTranscribe, asked: int) -> None:
        if asked <= 3:
            raise ot.TranscribeUnreachableError('the server answered 500')

    client, _asked = _waiting_files(monkeypatch, 5, before=the_oldest_three_break_it)
    assert await link.poll_waiting(PROJECT, client, NOW, deadline=1e9, clock=lambda: 0.0) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error',
    [ot.TranscribeRefusedError('transcribe_login'), ot.TranscribeBusyError(30)],
    ids=['refused_sign_in', 'asked_too_often'],
)
async def test_a_refusal_of_this_server_ends_the_asking(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch, error: ot.TranscribeError
) -> None:
    client, _fine = _first_file_fails(monkeypatch, error)
    with pytest.raises(type(error)):
        await link.poll_waiting(PROJECT, client, NOW, deadline=1e9, clock=lambda: 0.0)
    assert jobs.started == []


@pytest.mark.asyncio
async def test_a_file_deleted_in_opentranscribe_starts_the_job_with_the_gone_key(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = str(uuid.uuid4())

    async def waiting(_s: Any, _p: Any, n: int) -> list[repo.Waiting]:
        return [waiting_row(1, ref)]

    monkeypatch.setattr(repo, 'waiting', waiting)
    await link.poll_waiting(
        PROJECT, client_for(FakeOpenTranscribe()), NOW, deadline=1e9, clock=lambda: 0.0
    )
    assert jobs.started[0][0] == f'library_video_transcript:{uuid.UUID(int=1)}:{ref}:gone:{SLOT}'


@pytest.mark.asyncio
async def test_a_transcript_that_was_not_ready_is_read_again_once_per_slot_and_never_after_two_days(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Captions answer 409 while the redaction scan runs: the job ends, and a key that never changed would hand
    back that finished job for ever. The sweep runs every two minutes through the two days and a bit."""
    fake = FakeOpenTranscribe()
    done = fake.add_file('completed')

    async def waiting(_s: Any, _p: Any, n: int) -> list[repo.Waiting]:
        return [] if jobs.failed else [waiting_row(1, done.uuid, ago_s=0)]

    monkeypatch.setattr(repo, 'waiting', waiting)
    client = client_for(fake)
    for minute in range(0, 49 * 60, 2):
        now = NOW + dt.timedelta(minutes=minute)
        await link.poll_waiting(PROJECT, client, now, deadline=1e9, clock=lambda: 0.0)
    keys = [k for k, _ in jobs.started]
    slots = rules.STUCK_AFTER_S // rules.READ_AGAIN_AFTER_S
    assert keys[0] == keys[1], 'two sweeps of one slot start one job'
    assert slots <= len(set(keys)) <= slots + 1
    assert jobs.failed == [1]


@pytest.mark.asyncio
async def test_a_file_waiting_more_than_48_hours_fails_without_asking_opentranscribe(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenTranscribe()

    async def waiting(_s: Any, _p: Any, n: int) -> list[repo.Waiting]:
        return [
            waiting_row(5, str(uuid.uuid4()), ago_s=rules.STUCK_AFTER_S + 1),
            waiting_row(6, str(uuid.uuid4()), ago_s=rules.STUCK_AFTER_S - 60),
        ]

    monkeypatch.setattr(repo, 'waiting', waiting)
    await link.poll_waiting(PROJECT, client_for(fake), NOW, deadline=1e9, clock=lambda: 0.0)
    assert jobs.failed == [5]
    assert polls(fake) == 1


@pytest.mark.asyncio
async def test_the_polls_stop_when_the_budget_is_spent(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenTranscribe()
    files = [fake.add_file('completed') for _ in range(5)]

    async def waiting(_s: Any, _p: Any, n: int) -> list[repo.Waiting]:
        return [waiting_row(i + 1, f.uuid) for i, f in enumerate(files)]

    monkeypatch.setattr(repo, 'waiting', waiting)
    ticks = iter([0.0, 10.0, 20.0, 91.0, 92.0, 93.0])
    await link.poll_waiting(
        PROJECT, client_for(fake), NOW, deadline=90.0, clock=lambda: next(ticks)
    )
    assert polls(fake) == 3


@pytest.mark.asyncio
async def test_a_job_already_live_for_the_same_file_is_not_counted_twice(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenTranscribe()
    done = fake.add_file('completed')
    jobs.busy.add(f'library_video_transcript:{uuid.UUID(int=1)}:{done.uuid}:completed:{SLOT}')

    async def waiting(_s: Any, _p: Any, n: int) -> list[repo.Waiting]:
        return [waiting_row(1, done.uuid)]

    monkeypatch.setattr(repo, 'waiting', waiting)
    assert (
        await link.poll_waiting(PROJECT, client_for(fake), NOW, deadline=1e9, clock=lambda: 0.0)
        == 0
    )


# --- the videos still to send, the refreshes ------------------------------------------------


@pytest.mark.asyncio
async def test_the_videos_to_send_are_started_with_the_hour_in_their_key(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def to_send(_s: Any, _p: Any, stale: dt.datetime, n: int) -> list[tuple[int, uuid.UUID]]:
        assert n == 200
        assert stale == NOW - dt.timedelta(minutes=5)
        return [(1, uuid.UUID(int=1)), (2, uuid.UUID(int=2))]

    async def unsent_below(
        _s: Any, _p: Any, before: int, n: int
    ) -> tuple[list[tuple[int, uuid.UUID]], int]:
        assert (before, n) == (0, 200)
        return [(2, uuid.UUID(int=2))], 0  # listed by both, started once

    async def read_values(_s: Any, _p: Any) -> Any:
        return SimpleNamespace(transcripts_before=0)

    monkeypatch.setattr(repo, 'to_send', to_send)
    monkeypatch.setattr(repo, 'unsent_below', unsent_below)
    monkeypatch.setattr(library_settings, 'read_values', read_values)
    assert await link.queue_unsent(PROJECT, NOW) == 2
    assert [k for k, _ in jobs.started] == [
        f'library_video_transcript:{uuid.UUID(int=1)}:retry:2026120312',
        f'library_video_transcript:{uuid.UUID(int=2)}:retry:2026120312',
    ]


class _Library:
    """A library of analysed videos with the sweep's reads and the job start over it, and one worker of the media
    queue in front of an OpenTranscribe that takes ``places`` files a sweep (``None``: every one)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, old: int, places: int | None) -> None:
        self.places = places
        self.ledger: dict[int, str] = {}
        """``video_key -> 'ot_busy' | 'done'``; a video with no entry was never sent."""
        self.videos = list(range(1, old + 1))
        self.queue: list[int] = []
        self.keys: set[str] = set()
        self.cursor = 0
        self.sweeps = 0
        self.sent_at: dict[int, int] = {}

        async def to_send(_s: Any, _p: Any, _stale: Any, n: int) -> list[tuple[int, uuid.UUID]]:
            window = sorted(self.videos, reverse=True)[: 2 * n]
            return [_ref(k) for k in window if k not in self.ledger][:n]

        async def unsent_below(
            _s: Any, _p: Any, before: int, n: int
        ) -> tuple[list[tuple[int, uuid.UUID]], int]:
            window = sorted((k for k in self.videos if not before or k < before), reverse=True)[:n]
            found = [_ref(k) for k in window if k not in self.ledger]
            return found, window[-1] if len(window) == n else 0

        async def held(_s: Any, _p: Any, n: int) -> list[tuple[int, uuid.UUID]]:
            waiting = sorted((k for k, v in self.ledger.items() if v == 'ot_busy'), reverse=True)
            return [_ref(k) for k in waiting[:n]]

        async def start(
            _p: Any, _kind: str, key: str, *, params: dict[str, str], new_only: bool = False
        ) -> bool:
            video = uuid.UUID(params['image_id']).int
            if video in self.queue:
                return False
            if key in self.keys:
                return not new_only
            self.keys.add(key)
            self.queue.append(video)
            return True

        async def read_values(_s: Any, _p: Any) -> Any:
            return SimpleNamespace(transcripts_before=self.cursor)

        async def merge(_s: Any, _p: Any, values: dict[str, int], **_k: Any) -> None:
            self.cursor = values['transcripts_before']

        def live(*_a: Any) -> set[str]:
            return {str(uuid.UUID(int=k)) for k in self.queue}

        monkeypatch.setattr(repo, 'to_send', to_send)
        monkeypatch.setattr(repo, 'unsent_below', unsent_below)
        monkeypatch.setattr(repo, 'held', held)
        monkeypatch.setattr(link, 'start_job_or_busy', start)
        monkeypatch.setattr(library_settings, 'read_values', read_values)
        monkeypatch.setattr(link.settings_repo, 'merge_library_keys', merge)
        monkeypatch.setattr(jobs_repo, 'active_param_values', live)

    def upload(self, *, follow_up: bool) -> int:
        """A new video; ``follow_up``: its analysis queued the transcript job itself."""
        video = max(self.videos) + 1
        self.videos.append(video)
        if follow_up:
            self.queue.append(video)
        return video

    async def sweep(self, *, worker_takes: int) -> None:
        now = NOW + dt.timedelta(seconds=120 * self.sweeps)
        self.sweeps += 1
        await link.queue_held(PROJECT, now)
        await link.queue_unsent(PROJECT, now)
        taken, self.queue = self.queue[:worker_takes], self.queue[worker_takes:]
        free = len(taken) if self.places is None else self.places
        for video in taken:
            if free:
                free -= 1
                self.ledger[video] = 'done'
                self.sent_at[video] = self.sweeps
            else:
                self.ledger[video] = 'ot_busy'

    @property
    def held(self) -> int:
        return sum(v == 'ot_busy' for v in self.ledger.values())


def _ref(video: int) -> tuple[int, uuid.UUID]:
    return video, uuid.UUID(int=video)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('places', 'worker_takes'), [(None, 10), (2, 100)], ids=['never_429', '429_beyond_two']
)
async def test_an_old_library_is_sent_a_few_at_a_time_and_new_videos_go_first(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch, places: int | None, worker_takes: int
) -> None:
    library = _Library(monkeypatch, old=1_000, places=places)
    new: dict[int, int] = {}
    lost: dict[int, int] = {}
    queued, held = [], []
    for sweep in range(800):
        if sweep in (10, 40, 70):
            new[library.upload(follow_up=True)] = sweep
        if sweep == 55:
            lost[library.upload(follow_up=False)] = sweep
        await library.sweep(worker_takes=worker_takes)
        queued.append(len(library.queue))
        held.append(library.held)
        if len(library.sent_at) == len(library.videos) and sweep > 70:
            break

    assert max(queued) <= 32, 'the media queue stays bounded'
    assert max(held) <= 32, 'the library does not become waiting rows'
    for video, at in new.items():
        assert library.sent_at[video] - at <= 3, 'a new video goes ahead of the backlog'
    for video, at in lost.items():
        assert library.sent_at[video] - at <= 20, 'one whose job was lost is found soon'
    assert len(library.sent_at) == 1_004, 'and every old one in the end'


@pytest.mark.asyncio
async def test_the_videos_that_met_a_full_server_are_tried_again_at_every_sweep_a_few_at_a_time(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def held(_s: Any, _p: Any, n: int) -> list[tuple[int, uuid.UUID]]:
        assert n == rules.SEND_PER_SWEEP
        return [(1, uuid.UUID(int=1))]

    monkeypatch.setattr(repo, 'held', held)
    assert await link.queue_held(PROJECT, NOW) == 1
    assert await link.queue_held(PROJECT, NOW + dt.timedelta(seconds=120)) == 1
    first, second = [k for k, _ in jobs.started]
    assert first != second


@pytest.mark.asyncio
async def test_a_refresh_is_asked_for_at_most_2000_transcripts_a_day_a_page_at_a_time(
    jobs: Jobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: list[int] = []

    async def to_refresh(
        _s: Any, _p: Any, after: int, before: dt.datetime, n: int
    ) -> list[tuple[int, uuid.UUID]]:
        assert before == NOW - dt.timedelta(days=7)
        served.append(n)
        return [(after + i + 1, uuid.UUID(int=after + i + 1)) for i in range(n)]

    monkeypatch.setattr(repo, 'to_refresh', to_refresh)
    assert await link.queue_refreshes(PROJECT, NOW) == 2_000
    assert sum(served) == 2_000
    assert max(served) <= 200
    key, params = jobs.started[0]
    assert key == f'library_video_transcript:{uuid.UUID(int=1)}:refresh:2026-12-03'
    assert params['refresh'] == 'true'


# --- the sweep ------------------------------------------------------------------------------


def tick_project(slug: str, switch: bool) -> Any:
    return SimpleNamespace(
        id=uuid.uuid5(uuid.NAMESPACE_DNS, slug),
        slug=slug,
        record=SimpleNamespace(kind='library'),
        switch=switch,
    )


@pytest.fixture
def sweep_world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    world = SimpleNamespace(
        calls=[], projects=[], writes=[], leftovers={}, old=None, refused=None, poll_fails=False
    )

    async def read_link() -> link.Link | None:
        return world.old

    async def write_link(new: link.Link) -> None:
        world.writes.append(new)

    async def poll(project: uuid.UUID, *_a: Any, **_k: Any) -> int:
        world.calls.append(('poll', project))
        if world.poll_fails:
            raise ot.TranscribeUnreachableError('down')
        return 0

    async def unsent(project: uuid.UUID, *_a: Any) -> int:
        world.calls.append(('unsent', project))
        return 0

    async def held(project: uuid.UUID, *_a: Any) -> int:
        world.calls.append(('held', project))
        return 0

    async def refreshes(project: uuid.UUID, *_a: Any) -> int:
        world.calls.append(('refresh', project))
        return 0

    async def leftovers(project: uuid.UUID) -> list[Any]:
        world.calls.append(('leftovers', project))
        return world.leftovers.get(project, [])

    async def remove(project: uuid.UUID, row: Any, _client: Any) -> Any:
        world.calls.append(('remove', project))
        return Removal(row, refused=world.refused)

    async def read_values(_s: Any, project: uuid.UUID) -> Any:
        return SimpleNamespace(
            video_transcript=next(p.switch for p in world.projects if p.id == project)
        )

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    @contextlib.asynccontextmanager
    async def tx(_s: Any, _p: Any) -> Any:
        yield

    @contextlib.contextmanager
    def bound(_record: Any) -> Any:
        yield

    @contextlib.contextmanager
    def actor(_why: str) -> Any:
        yield

    for name, fn in (
        ('read_link', read_link),
        ('write_link', write_link),
        ('poll_waiting', poll),
        ('queue_unsent', unsent),
        ('queue_held', held),
        ('queue_refreshes', refreshes),
        ('pending_transcript_rows', leftovers),
    ):
        monkeypatch.setattr(link, name, fn)
    monkeypatch.setattr(sweep_module.erasure_transcripts, 'remove_transcripts', remove)
    monkeypatch.setattr(sweep_module, 'read_values', read_values)
    monkeypatch.setattr(sweep_module, 'async_session_factory', lambda: session)
    monkeypatch.setattr(sweep_module, 'project_tx', tx)
    monkeypatch.setattr(sweep_module, 'bind_project', bound)
    monkeypatch.setattr(sweep_module, 'system_actor', actor)
    monkeypatch.setattr(sweep_module, 'read_tick_projects', lambda: world.projects)
    monkeypatch.setenv('OP_TRANSCRIBE_URL', URL)
    monkeypatch.setenv('OP_TRANSCRIBE_USERNAME', USER)
    use_password_file(monkeypatch, tmp_path)
    fake = FakeOpenTranscribe()
    world.fake = fake

    real_open = link.open_client

    async def opener(found: TranscribeSettings) -> ot.OpenTranscribeClient:
        return await real_open(found, MemoryCache(), transport=fake.transport())

    monkeypatch.setattr(link, 'probe', _probe_with(opener))
    return world


def _probe_with(opener: Any) -> Any:
    original = link.probe

    async def probe(
        found: TranscribeSettings, old: link.Link | None, now: dt.datetime, **_k: Any
    ) -> Any:
        return await original(found, old, now, opener=opener)

    return probe


class Ctx:
    def cancelled(self) -> bool:
        return False


@pytest.mark.asyncio
async def test_only_the_libraries_with_the_switch_on_are_polled_and_sent(
    sweep_world: SimpleNamespace,
) -> None:
    on, off = tick_project('on', True), tick_project('off', False)
    sweep_world.projects = [on, off]
    answer = await sweep_module.sweep(Ctx(), refresh=False)
    assert answer['link'] == 'connected'
    polled = {p for kind, p in sweep_world.calls if kind in ('poll', 'unsent')}
    assert polled == {on.id}
    assert [p for kind, p in sweep_world.calls if kind == 'held'] == [on.id]
    assert ('refresh', on.id) not in sweep_world.calls


@pytest.mark.asyncio
async def test_the_daily_sweep_also_asks_for_the_refreshes(sweep_world: SimpleNamespace) -> None:
    on = tick_project('on', True)
    sweep_world.projects = [on]
    await sweep_module.sweep(Ctx(), refresh=True)
    assert ('refresh', on.id) in sweep_world.calls


@pytest.mark.asyncio
async def test_the_files_an_erasure_left_are_retried_for_every_library_even_with_the_switch_off(
    sweep_world: SimpleNamespace,
) -> None:
    off = tick_project('off', False)
    sweep_world.projects = [off]
    row = SimpleNamespace(pending_files=(f'transcript:{uuid.UUID(int=4)}',))
    sweep_world.leftovers = {off.id: [row]}
    await sweep_module.sweep(Ctx(), refresh=False)
    assert ('leftovers', off.id) in sweep_world.calls
    assert ('poll', off.id) not in sweep_world.calls


def erased_video(n: int) -> Any:
    return SimpleNamespace(pending_files=(f'transcript:{uuid.UUID(int=n)}',))


@pytest.mark.asyncio
async def test_a_token_that_may_not_delete_is_written_where_the_operator_reads_the_connection(
    sweep_world: SimpleNamespace,
) -> None:
    first, second = tick_project('first', False), tick_project('second', True)
    sweep_world.projects = [first, second]
    sweep_world.leftovers = {
        first.id: [erased_video(4), erased_video(5)],
        second.id: [erased_video(6)],
    }
    sweep_world.refused = 'transcribe_delete_scope'
    answer = await sweep_module.sweep(Ctx(), refresh=False)
    assert answer['transcripts_left'] == 3
    written = sweep_world.writes[-1]
    assert (written.state, written.code) == ('connected', 'transcribe_delete_scope')
    assert written.transcripts_left == 3
    assert 'media:delete' in link_words(written.state, written.code)
    asked = [c for c in sweep_world.calls if c[0] == 'remove']
    assert len(asked) == 1, 'one refusal of the token answers for every file'
    assert ('poll', second.id) in sweep_world.calls, 'transcripts still come'

    sweep_world.old = written
    sweep_world.writes.clear()
    await sweep_module.sweep(Ctx(), refresh=False)
    assert sweep_world.writes == [], 'the note stands, and is not written every two minutes'

    sweep_world.refused, sweep_world.leftovers = None, {}
    await sweep_module.sweep(Ctx(), refresh=False)
    assert (sweep_world.writes[-1].code, sweep_world.writes[-1].transcripts_left) == (None, 0)


@pytest.mark.asyncio
async def test_a_library_whose_sweep_failed_does_not_lower_the_count_of_files_left(
    sweep_world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    on = tick_project('on', True)
    sweep_world.projects = [on]
    sweep_world.leftovers = {on.id: [erased_video(4)]}
    sweep_world.poll_fails = True
    answer = await sweep_module.sweep(Ctx(), refresh=False)
    assert (answer['failed_projects'], answer['transcripts_left']) == (['on'], 1)

    async def unreadable(_project: uuid.UUID) -> list[Any]:
        raise OSError('no database')

    monkeypatch.setattr(link, 'pending_transcript_rows', unreadable)
    sweep_world.old = old_link('connected', found=TranscribeSettings.from_env(), left=7)
    assert (await sweep_module.sweep(Ctx(), refresh=False))['transcripts_left'] == 7


@pytest.mark.asyncio
async def test_the_note_that_the_token_may_not_delete_goes_with_that_token() -> None:
    fake = FakeOpenTranscribe()
    noted = old_link('connected', code='transcribe_delete_scope', left=2)
    same, client = await link.probe(settings(), noted, NOW, opener=opener_for(fake))
    assert (same.code, same.transcripts_left) == ('transcribe_delete_scope', 2)
    assert client is not None
    await client.aclose()
    other, client = await link.probe(
        settings(url='http://192.168.1.21:5174'), noted, NOW, opener=opener_for(fake)
    )
    assert other.code is None
    assert client is not None
    await client.aclose()


@pytest.mark.asyncio
async def test_nothing_is_done_for_a_library_while_the_connection_is_down(
    sweep_world: SimpleNamespace,
) -> None:
    sweep_world.fake.down = True
    sweep_world.projects = [tick_project('on', True)]
    answer = await sweep_module.sweep(Ctx(), refresh=False)
    assert answer['link'] == 'unreachable'
    assert sweep_world.calls == []
    assert [w.state for w in sweep_world.writes] == ['unreachable']


@pytest.mark.asyncio
async def test_a_server_lost_in_one_library_gets_no_uploads_from_any_in_that_sweep(
    sweep_world: SimpleNamespace,
) -> None:
    first, second = tick_project('first', True), tick_project('second', True)
    sweep_world.projects = [first, second]
    sweep_world.poll_fails = True
    answer = await sweep_module.sweep(Ctx(), refresh=False)
    assert sweep_world.calls == [('leftovers', first.id), ('poll', first.id)]
    assert answer['failed_projects'] == ['first']


@pytest.mark.asyncio
async def test_a_second_sweep_a_minute_later_writes_no_link_row(
    sweep_world: SimpleNamespace,
) -> None:
    sweep_world.projects = []
    await sweep_module.sweep(Ctx(), refresh=False)
    sweep_world.old = sweep_world.writes[-1]
    sweep_world.writes.clear()
    await sweep_module.sweep(Ctx(), refresh=False)
    assert sweep_world.writes == []


# --- the tick -------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_tick_starts_the_sweep_once_per_slot_and_nothing_when_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[tuple[str, dict[str, str]]] = []

    @contextlib.asynccontextmanager
    async def lock(_c: int, _o: int = 0) -> Any:
        yield True

    async def start(
        _p: Any, kind: str, key: str, *, params: dict[str, str] | None = None, **_k: Any
    ) -> bool:
        started.append((key, params or {}))
        return True

    monkeypatch.setattr(sweep_module, 'tick_lock', lock)
    monkeypatch.setattr(sweep_module, 'start_job_or_busy', start)
    monkeypatch.delenv('OP_TRANSCRIBE_URL', raising=False)
    assert await sweep_module.tick() is False
    monkeypatch.setenv('OP_TRANSCRIBE_URL', URL)
    assert await sweep_module.tick() is True
    assert await sweep_module.daily_tick() is True
    assert started[0][0].startswith('library_video_transcript_sweep:poll:')
    assert started[0][1] == {'refresh': 'false'}
    assert started[1][0].startswith('library_video_transcript_sweep:refresh:')
    assert started[1][1] == {'refresh': 'true'}


# --- the health entry and the refresh route -------------------------------------------------


@pytest.mark.asyncio
async def test_the_health_entry_says_not_configured_without_an_address_and_reads_no_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def boom() -> Any:
        raise AssertionError('the link is not read for an unset address')

    monkeypatch.delenv('OP_TRANSCRIBE_URL', raising=False)
    monkeypatch.setattr(link, 'read_link', boom)
    entry = await link.health_entry()
    assert entry['configured'] is False
    assert entry['state'] == 'not_configured'


@pytest.mark.asyncio
async def test_the_health_entry_reports_the_stored_link_and_never_calls_opentranscribe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_TRANSCRIBE_URL', URL)
    monkeypatch.setenv('OP_TRANSCRIBE_USERNAME', USER)
    use_password_file(monkeypatch, tmp_path)
    found = TranscribeSettings.from_env()

    async def stored() -> link.Link:
        return link.Link('refused', 'transcribe_login', NOW, found.config_id, 3)

    monkeypatch.setattr(link, 'read_link', stored)
    entry = await link.health_entry()
    assert entry == {
        'configured': True,
        'state': 'refused',
        'detail': link_words('refused', 'transcribe_login'),
        'checked_at': NOW.isoformat(),
        'transcripts_left': 3,
    }


@pytest.mark.asyncio
async def test_the_health_entry_says_unknown_when_the_link_cannot_be_read_or_is_for_another_user(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from sqlalchemy.exc import OperationalError

    monkeypatch.setenv('OP_TRANSCRIBE_URL', URL)
    monkeypatch.setenv('OP_TRANSCRIBE_USERNAME', USER)
    use_password_file(monkeypatch, tmp_path)

    async def down() -> Any:
        raise OperationalError('select', {}, Exception('db down'))

    monkeypatch.setattr(link, 'read_link', down)
    assert (await link.health_entry())['state'] == 'unknown'

    async def other() -> link.Link:
        return old_link('connected', found=settings(username='someone-else'))

    monkeypatch.setattr(link, 'read_link', other)
    assert (await link.health_entry())['state'] == 'unknown'


def test_the_refresh_route_is_a_202_job_ref_on_the_one_video_resolver() -> None:
    from _route_helpers import api_routes

    from src.db.repos import library_video_reads
    from src.main import app
    from src.schemas.curation.config_common import JobRefWire

    routes = [
        r
        for r in api_routes(app)
        if r.path.endswith('/library/videos/{image_id}/transcript/refresh')
    ]
    assert len(routes) == 1
    assert routes[0].response_model is JobRefWire
    assert routes[0].status_code == 202
    assert 'NOT s.locked' in library_video_reads._LIVE


@pytest.fixture
def refresh_world(monkeypatch: pytest.MonkeyPatch) -> Any:

    world = SimpleNamespace(
        video={'photo_key': 41},
        state='done',
        reason=None,
        ledger='pending',
        analysed=True,
        started=[],
    )

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    @contextlib.asynccontextmanager
    async def tx(_s: Any, _p: Any) -> Any:
        yield

    async def by_image(_s: Any, _p: Any, _i: Any) -> Any:
        return world.video

    async def shown(_s: Any, _p: Any, _k: int) -> Any:
        from src.domain.video_words import TRANSCRIPT_STATE_WORDS
        from src.schemas.curation.library_video_analysis import VideoTranscript

        return VideoTranscript(state=world.state, words=TRANSCRIPT_STATE_WORDS[world.state])

    async def detail_row(_s: Any, photo_key: int) -> repo.DetailRow:
        assert photo_key == 41
        return repo.DetailRow(world.ledger, world.reason, False, world.analysed)

    async def start(_s: Any, kind: str, project: Any, **kw: Any) -> Any:
        world.started.append((kind, kw['params'], kw['idempotency_key']))
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=77)))

    monkeypatch.setattr(link, 'async_session_factory', lambda: session)
    monkeypatch.setattr(link, 'project_tx', tx)
    monkeypatch.setattr(link.library_reads, 'video_by_image_id', by_image)
    monkeypatch.setattr(link, 'read_transcript', shown)
    monkeypatch.setattr(repo, 'detail_row', detail_row)
    monkeypatch.setattr(link, 'start_job', start)
    return world


@pytest.mark.asyncio
async def test_a_refresh_of_a_video_the_library_does_not_serve_is_a_404_and_starts_nothing(
    refresh_world: Any,
) -> None:
    from src.core.exceptions import RequestRejectedError

    refresh_world.video = None
    with pytest.raises(RequestRejectedError) as raised:
        await link.refresh(PROJECT, uuid.UUID(int=9))
    assert raised.value.status_code == 404
    assert refresh_world.started == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('state', 'reason', 'error'),
    [
        ('waiting', None, 'transcript_busy'),
        ('transcribing', 'uploading', 'transcript_busy'),
        ('off', None, 'transcript_off'),
        ('not_connected', 'submitted', 'transcript_not_connected'),
        ('no_audio', 'no_audio', 'transcript_no_audio'),
    ],
)
async def test_a_refresh_with_nothing_to_read_or_send_is_a_409_with_the_served_words(
    refresh_world: Any, state: str, reason: str | None, error: str
) -> None:
    from src.core.exceptions import RequestRejectedError

    refresh_world.state, refresh_world.reason = state, reason
    with pytest.raises(RequestRejectedError) as raised:
        await link.refresh(PROJECT, uuid.UUID(int=9))
    assert raised.value.status_code == 409
    assert raised.value.detail['error'] == error
    assert raised.value.detail['message']
    assert refresh_world.started == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('state', 'reason'), [('done', None), ('failed', 'ot_failed'), ('transcribing', 'submitted')]
)
async def test_a_refresh_of_a_finished_failed_or_sent_transcript_starts_its_job_with_the_refresh_flag(
    refresh_world: Any, state: str, reason: str | None
) -> None:
    """``submitted``: the sound is there, and only its captions may be missing, so asking now is a read."""
    refresh_world.state, refresh_world.reason = state, reason
    answer = await link.refresh(PROJECT, uuid.UUID(int=9))
    assert answer.id == str(uuid.UUID(int=77))
    ((kind, params, key),) = refresh_world.started
    assert kind == 'library_video_transcript'
    assert params == {'image_id': str(uuid.UUID(int=9)), 'refresh': 'true'}
    assert key.startswith(f'library_video_transcript:{uuid.UUID(int=9)}:refresh:')


@pytest.mark.asyncio
async def test_a_refresh_of_an_analysed_video_that_was_never_sent_sends_it(
    refresh_world: Any,
) -> None:
    refresh_world.state, refresh_world.ledger = 'waiting', None
    await link.refresh(PROJECT, uuid.UUID(int=9))
    ((_kind, params, _key),) = refresh_world.started
    assert params['image_id'] == str(uuid.UUID(int=9))


@pytest.mark.asyncio
async def test_a_refresh_of_a_video_that_still_waits_for_its_analysis_stays_a_409(
    refresh_world: Any,
) -> None:
    from src.core.exceptions import RequestRejectedError

    refresh_world.state, refresh_world.ledger, refresh_world.analysed = 'waiting', None, False
    with pytest.raises(RequestRejectedError) as raised:
        await link.refresh(PROJECT, uuid.UUID(int=9))
    assert raised.value.detail['error'] == 'transcript_busy'
    assert refresh_world.started == []
