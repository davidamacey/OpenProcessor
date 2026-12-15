"""The erasure of a video's transcript in OpenTranscribe (``services/erasure/files.py``): the ``transcript:`` entry a
chunk adds, how the file step deletes it there, and what is left when OpenTranscribe cannot answer. Offline: a fake
OpenTranscribe and an in-memory pending list (the chunk's own statement is in ``tests/db/test_video_plans.py``)."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any

import pytest
from clients._fake_opentranscribe import PASSWORD, USER, FakeOpenTranscribe, File
from pydantic import SecretStr

from src.clients import opentranscribe as ot
from src.config.opentranscribe import TranscribeSettings
from src.db.repos.erasure import JobRow
from src.domain import video_words
from src.schemas.curation.library_organise import sample
from src.schemas.curation.library_trash import KeptForModels
from src.services.erasure import files, pending as pending_module, runner, transcripts
from src.services.library.video import transcript_link
from src.tasks.runtime.context import JobResult
from tests._fake_args import fake_job_context


PROJECT = uuid.UUID(int=3)
FILE_A = str(uuid.UUID(int=11))
FILE_B = str(uuid.UUID(int=12))


class MemoryCache:
    def __init__(self) -> None:
        self.token: str | None = None

    async def get(self) -> str | None:
        return self.token

    async def set(self, token: str, ttl_s: int) -> None:
        self.token = token

    async def delete(self) -> None:
        self.token = None


@pytest.fixture
def pending(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The row's pending list; ``clear_pending`` removes from it, as the statement does."""
    entries: list[str] = []

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    @contextlib.asynccontextmanager
    async def tx(_s: Any, _p: Any) -> Any:
        yield

    async def clear(_s: Any, _p: Any, _row: Any, done: list[str], _removed: int) -> Any:
        entries[:] = [e for e in entries if e not in done]
        return tuple(entries), {}

    monkeypatch.setattr(pending_module, 'async_session_factory', lambda: session)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: object())
    monkeypatch.setattr(pending_module, 'project_tx', tx)
    monkeypatch.setattr(pending_module.repo, 'clear_pending', clear)
    return entries


def client_of(fake: FakeOpenTranscribe) -> ot.OpenTranscribeClient:
    settings = TranscribeSettings(
        url='http://t.home.test:5174', username=USER, password=SecretStr(PASSWORD)
    )
    return ot.OpenTranscribeClient(settings, MemoryCache(), transport=fake.transport())


def row_of(entries: list[str]) -> JobRow:
    return JobRow(uuid.uuid4(), PROJECT, 'running', {}, tuple(entries))


def remove(entries: list[str], fake: FakeOpenTranscribe) -> JobRow:
    entries_before = list(entries)
    return asyncio.run(
        transcripts.remove_transcripts(PROJECT, row_of(entries_before), client_of(fake))
    )


def entry(file_id: str) -> str:
    return f'transcript:{file_id}'


def served(fake: FakeOpenTranscribe, *ids: str) -> None:
    for file_id in ids:
        fake.files[file_id] = File(file_id, uuid.uuid4().hex, 'completed')


# --- the entry -----------------------------------------------------------------------------


def test_a_chunk_with_a_speech_video_adds_a_transcript_entry_after_every_local_one() -> None:
    image = uuid.UUID(int=5)
    entries = files.chunk_entries(
        [image], [], [], project_key=7, project_slug='cars', transcripts=[FILE_A, FILE_B, FILE_A]
    )
    assert entries == [
        f'derived:{image.hex}',
        f'outbound:{image.hex}',
        entry(FILE_A),
        entry(FILE_B),
    ]


def test_a_chunk_with_no_speech_video_adds_none() -> None:
    assert files.chunk_entries([], [], [], project_key=7, project_slug='cars') == []


def test_split_entries_takes_a_transcript_entry_and_still_refuses_an_unknown_kind() -> None:
    split = files.split_entries([entry(FILE_A), f'derived:{uuid.UUID(int=1).hex}'], 7)
    assert split.transcripts == {entry(FILE_A): FILE_A}
    with pytest.raises(ValueError, match='not a pending file entry'):
        files.split_entries(['subtitle:x'], 7)
    with pytest.raises(ValueError, match='not a pending file entry'):
        files.split_entries(['transcript:../../etc/passwd'], 7)


# --- the file step -------------------------------------------------------------------------


def test_with_opentranscribe_up_each_file_is_deleted_then_purged_and_its_entry_cleared(
    pending: list[str],
) -> None:
    fake = FakeOpenTranscribe()
    served(fake, FILE_A, FILE_B)
    pending[:] = [entry(FILE_A), entry(FILE_B)]
    after = remove(pending, fake)
    assert pending == []
    assert after.pending_files == ()
    order = [(r.method, r.path.rsplit('/', 1)[-1]) for r in fake.requests if r.method == 'DELETE']
    assert order == [
        ('DELETE', FILE_A),
        ('DELETE', 'purge'),
        ('DELETE', FILE_B),
        ('DELETE', 'purge'),
    ]
    assert fake.files == {}


def test_a_404_at_either_step_counts_as_gone(pending: list[str]) -> None:
    fake = FakeOpenTranscribe()
    pending[:] = [entry(FILE_A)]
    remove(pending, fake)
    assert pending == []
    trashed = FakeOpenTranscribe()
    served(trashed, FILE_B)
    trashed.files[FILE_B].trashed = True
    pending[:] = [entry(FILE_B)]
    remove(pending, trashed)
    assert pending == []


def test_with_opentranscribe_down_every_entry_stays_and_nothing_is_raised(
    pending: list[str],
) -> None:
    fake = FakeOpenTranscribe(down=True)
    pending[:] = [entry(FILE_A), entry(FILE_B)]
    after = remove(pending, fake)
    assert pending == [entry(FILE_A), entry(FILE_B)]
    assert after.pending_files == (entry(FILE_A), entry(FILE_B))


def test_a_held_file_stays_pending_and_the_next_one_is_still_deleted(pending: list[str]) -> None:
    fake = FakeOpenTranscribe()
    served(fake, FILE_A, FILE_B)
    fake.files[FILE_A].held = True
    pending[:] = [entry(FILE_A), entry(FILE_B)]
    remove(pending, fake)
    assert pending == [entry(FILE_A)]


def test_a_refused_sign_in_leaves_every_entry_pending(pending: list[str]) -> None:
    fake = FakeOpenTranscribe(mfa=True)
    pending[:] = [entry(FILE_A)]
    remove(pending, fake)
    assert pending == [entry(FILE_A)]
    assert fake.calls('DELETE', FILE_A) == []


def test_the_job_step_leaves_the_entries_when_the_connection_is_not_usable(
    pending: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unusable() -> bool:
        return False

    async def must_not_open(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('no client is opened for a connection that is not usable')

    monkeypatch.setattr(transcript_link, 'link_usable', unusable)
    monkeypatch.setattr(transcript_link, 'open_client', must_not_open)
    pending[:] = [entry(FILE_A)]
    project = type('P', (), {'id': PROJECT, 'lock_key': 7, 'slug': 'cars'})()
    after = asyncio.run(files.remove_pending(project, row_of(pending), with_transcripts=True))
    assert after.pending_files == (entry(FILE_A),)


def test_a_chunk_loop_does_not_touch_opentranscribe_only_the_end_of_the_job_does(
    pending: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom() -> bool:
        raise AssertionError('a chunk must not ask about the connection')

    monkeypatch.setattr(transcript_link, 'link_usable', boom)
    pending[:] = [entry(FILE_A)]
    project = type('P', (), {'id': PROJECT, 'lock_key': 7, 'slug': 'cars'})()
    after = asyncio.run(files.remove_pending(project, row_of(pending)))
    assert after.pending_files == (entry(FILE_A),)


# --- the job's answer ----------------------------------------------------------------------


def result_with(left: int) -> runner.ErasureResult:
    return runner.ErasureResult(
        n_photos=2,
        n_items=2,
        n_faces=0,
        n_files=2,
        kept_for_models=KeptForModels.model_validate(sample(KeptForModels)),
        n_videos=1,
        transcripts_left=left,
    )


def test_a_job_with_files_left_in_opentranscribe_says_how_many_and_why() -> None:
    body = runner.photo_answer(result_with(3))
    assert body['transcripts_left'] == 3
    assert body['words'] == video_words.transcripts_left_words(3)
    assert body['n_videos'] == 1


@pytest.mark.asyncio
async def test_the_erasure_task_ends_with_errors_only_while_files_are_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run(_ctx: Any, *, left: int) -> dict[str, Any]:
        return runner.photo_answer(result_with(left))

    for left, errors in ((2, True), (0, False)):

        async def fake(ctx: Any, left: int = left) -> dict[str, Any]:
            return await run(ctx, left=left)

        monkeypatch.setattr(runner, 'run', fake)
        answer = await runner.run_job(fake_job_context(object()))
        if errors:
            assert isinstance(answer, JobResult)
            assert answer.with_errors is True
        else:
            assert isinstance(answer, dict)


def test_a_job_with_no_files_left_answers_as_before() -> None:
    assert 'transcripts_left' not in runner.photo_answer(result_with(0))


def test_the_sentence_counts_one_file_and_many() -> None:
    assert video_words.transcripts_left_words(1).startswith('1 transcript is still')
    assert video_words.transcripts_left_words(1200).startswith('1,200 transcripts are still')
