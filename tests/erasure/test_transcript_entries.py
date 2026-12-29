"""The erasure of a video's transcript in OpenTranscribe (``services/erasure/files.py``): the ``transcript:`` entry a
chunk adds, how the file step deletes it there, and what is left when OpenTranscribe cannot answer. Offline: a fake
OpenTranscribe and an in-memory pending list (the chunk's own statement is in ``tests/db/test_video_plans.py``)."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import uuid
from typing import Any

import pytest
from clients._fake_opentranscribe import PASSWORD, USER, FakeOpenTranscribe, File
from pydantic import SecretStr

from src.clients import opentranscribe as ot
from src.config.opentranscribe import TranscribeSettings
from src.db.repos.erasure import JobRow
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


def remove(entries: list[str], fake: FakeOpenTranscribe) -> transcripts.Removal:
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


def test_an_accepted_erasure_stays_pending_until_opentranscribe_says_the_file_is_gone(
    pending: list[str],
) -> None:
    """202 means queued there: nothing may call the file erased before it answers 404."""
    fake = FakeOpenTranscribe()
    served(fake, FILE_A, FILE_B)
    pending[:] = [entry(FILE_A), entry(FILE_B)]
    asked = remove(pending, fake)
    assert pending == [entry(FILE_A), entry(FILE_B)]
    assert (asked.accepted, asked.refused) == (2, None)
    order = [(r.method, r.path.rsplit('/', 1)[-1]) for r in fake.requests if r.method == 'DELETE']
    assert order == [
        ('DELETE', FILE_A),
        ('DELETE', 'purge'),
        ('DELETE', FILE_B),
        ('DELETE', 'purge'),
    ]
    assert remove(pending, fake).accepted == 2, 'still there: asked again, still pending'
    fake.finish_purges()
    done = remove(pending, fake)
    assert pending == []
    assert (done.row.pending_files, done.accepted) == ((), 0)


def test_a_file_opentranscribe_does_not_hold_and_an_empty_one_are_gone_at_once(
    pending: list[str],
) -> None:
    fake = FakeOpenTranscribe()
    fake.files[FILE_B] = File(FILE_B, 'h')  # prepared, and its bytes never came
    pending[:] = [entry(FILE_A), entry(FILE_B)]
    remove(pending, fake)
    assert pending == []
    assert fake.files == {}


def test_a_file_someone_put_in_the_trash_there_is_erased_from_it_too(pending: list[str]) -> None:
    fake = FakeOpenTranscribe()
    served(fake, FILE_B)
    fake.files[FILE_B].trashed = True
    pending[:] = [entry(FILE_B)]
    assert remove(pending, fake).accepted == 1
    assert fake.files[FILE_B].purge_queued
    assert pending == [entry(FILE_B)]


def test_a_token_that_may_not_delete_erases_nothing_says_so_and_is_not_asked_per_file(
    pending: list[str],
) -> None:
    fake = FakeOpenTranscribe(may_delete=False)
    served(fake, FILE_A, FILE_B)
    pending[:] = [entry(FILE_A), entry(FILE_B)]
    refused = remove(pending, fake)
    assert pending == [entry(FILE_A), entry(FILE_B)]
    assert (refused.accepted, refused.refused) == (0, 'transcribe_delete_scope')
    assert len([r for r in fake.requests if r.method == 'DELETE']) == 1


def test_one_file_that_may_not_be_deleted_does_not_keep_the_next_one_there(
    pending: list[str],
) -> None:
    fake = FakeOpenTranscribe()
    served(fake, FILE_A, FILE_B)
    fake.files[FILE_A].foreign = True
    pending[:] = [entry(FILE_A), entry(FILE_B)]
    refused = remove(pending, fake)
    assert (refused.accepted, refused.refused) == (1, 'transcribe_delete_file')
    fake.finish_purges()
    remove(pending, fake)
    assert pending == [entry(FILE_A)]


def test_with_opentranscribe_down_every_entry_stays_and_nothing_is_raised(
    pending: list[str],
) -> None:
    fake = FakeOpenTranscribe(down=True)
    pending[:] = [entry(FILE_A), entry(FILE_B)]
    after = remove(pending, fake)
    assert pending == [entry(FILE_A), entry(FILE_B)]
    assert after.row.pending_files == (entry(FILE_A), entry(FILE_B))
    assert (after.accepted, after.refused) == (0, None)


def test_a_held_file_stays_pending_and_the_next_one_is_still_deleted(pending: list[str]) -> None:
    fake = FakeOpenTranscribe()
    served(fake, FILE_A, FILE_B)
    fake.files[FILE_A].held = True
    pending[:] = [entry(FILE_A), entry(FILE_B)]
    assert remove(pending, fake).accepted == 1
    fake.finish_purges()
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
    after = asyncio.run(files.remove_transcript_files(project, row_of(pending)))
    assert after == transcripts.Removal(after.row)
    assert after.row.pending_files == (entry(FILE_A),)


def test_the_job_step_with_no_transcript_entry_does_not_ask_about_the_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def boom() -> bool:
        raise AssertionError('there is nothing to ask for')

    monkeypatch.setattr(transcript_link, 'link_usable', boom)
    project = type('P', (), {'id': PROJECT, 'lock_key': 7, 'slug': 'cars'})()
    after = asyncio.run(files.remove_transcript_files(project, row_of([])))
    assert after.row.pending_files == ()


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


def result_with(
    left: int, *, accepted: int = 0, refused: str | None = None
) -> runner.ErasureResult:
    return runner.ErasureResult(
        n_photos=2,
        n_items=2,
        n_faces=0,
        n_files=2,
        kept_for_models=KeptForModels.model_validate(sample(KeptForModels)),
        n_videos=1,
        transcripts_left=left,
        transcripts_accepted=accepted,
        transcripts_refused=refused,
    )


def test_a_job_with_files_left_in_opentranscribe_says_how_many_and_why() -> None:
    body = runner.photo_answer(result_with(3))
    assert body['transcripts_left'] == 3
    assert body['words'].startswith('3 transcripts are still in OpenTranscribe.')
    assert body['n_videos'] == 1
    refused = runner.photo_answer(result_with(3, refused='transcribe_delete_scope'))
    assert refused['words'].startswith('3 transcripts are still in OpenTranscribe.')
    assert 'media:delete' in refused['words']


def test_a_job_whose_files_opentranscribe_is_erasing_says_that_and_not_that_they_are_gone() -> None:
    body = runner.photo_answer(result_with(1, accepted=1))
    assert body['transcripts_left'] == 1
    assert body['words'].startswith('OpenTranscribe is deleting 1 transcript.')
    one = runner.photo_answer(result_with(1))
    assert one['words'].startswith('1 transcript is still in OpenTranscribe.')
    mixed = runner.photo_answer(result_with(1200, accepted=1))
    assert mixed['words'].startswith('1,200 transcripts are still')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('result', 'errors'),
    [
        (result_with(2), True),
        (result_with(2, accepted=1), True),
        (result_with(2, refused='transcribe_delete_scope'), True),
        (result_with(2, accepted=2), False),
        (result_with(0), False),
    ],
)
async def test_the_erasure_task_ends_with_errors_while_a_deletion_was_not_accepted(
    monkeypatch: pytest.MonkeyPatch, result: runner.ErasureResult, errors: bool
) -> None:
    async def fake(_ctx: Any) -> dict[str, Any]:
        return runner.photo_answer(result)

    monkeypatch.setattr(runner, 'run', fake)
    answer = await runner.run_job(fake_job_context(object()))
    assert isinstance(answer, JobResult) is errors


def test_a_job_with_no_files_left_answers_as_before() -> None:
    assert not {'transcripts_left', 'transcripts_accepted', 'words'} & set(
        runner.photo_answer(result_with(0))
    )


@pytest.mark.asyncio
async def test_the_end_of_an_erasure_carries_what_opentranscribe_answered_into_its_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = type('P', (), {'id': PROJECT, 'lock_key': 7, 'slug': 'cars', 'kind': 'project'})()
    row = row_of([entry(FILE_A)])

    async def project_of(_id: Any) -> Any:
        return project

    async def open_row(*_a: Any, **_k: Any) -> JobRow:
        return row

    async def same_row(*_a: Any, **_k: Any) -> JobRow:
        return row

    async def chunk(*_a: Any, **_k: Any) -> tuple[JobRow, bool]:
        return row, False

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def asked(*_a: Any) -> transcripts.Removal:
        return transcripts.Removal(row, 0, 'transcribe_delete_scope')

    async def result_of(_job: Any) -> runner.ErasureResult:
        return dataclasses.replace(result_with(1), n_videos=0)

    monkeypatch.setattr(runner, 'project_of', project_of)
    monkeypatch.setattr(runner, 'open_row', open_row)
    monkeypatch.setattr(runner, '_settle', same_row)
    monkeypatch.setattr(runner, '_photo_chunk', chunk)
    monkeypatch.setattr(runner, 'finish', nothing)
    monkeypatch.setattr(runner, 'sweep_renders', nothing)
    monkeypatch.setattr(runner, 'result_of', result_of)
    monkeypatch.setattr(runner.files, 'drop_held_again', same_row)
    monkeypatch.setattr(runner.files, 'remove_pending', same_row)
    monkeypatch.setattr(runner.files, 'remove_transcript_files', asked)
    monkeypatch.setattr(runner.share_zip, 'delete_files', nothing)
    result = await runner.erase_photos(
        uuid.uuid4(), PROJECT, runner.PhotoKeys((1,)), reach_copies=False
    )
    assert (result.transcripts_left, result.transcripts_refused) == (1, 'transcribe_delete_scope')
