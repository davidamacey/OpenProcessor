"""The readable tree of uploaded originals: the build job and the screen's read.

The offline tests run the job against an in-memory library and a stand-in for the front that keeps the
rules the front keeps (a path with another file at it is refused, a link that is there is a no-op, a
removal deletes only a link), so they prove what the job decides: which photos it links, that a second
build writes nothing, that a layout change moves every link and leaves none behind, that a refusal of the
whole call names its sentence. That a link is the original's inode, equal in bytes, read-only, and never
overwritten, is the front's own test (``engine/crates/op_api/src/photo_path/link_originals.rs``).
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from src.clients.photo_path_errors import PhotoPathError, PhotoPathRefusedError
from src.db.repos import storage_tree_links as repo
from src.services.library import storage_tree as service
from src.tasks.runtime.context import JobResult
from tests._fake_args import fake_job_context, fake_session


KEY = 7
PROJECT = uuid.uuid4()
DEFAULT = '{yyyy}/{yyyy}-{MM}-{dd}/{filename}'


def _sha(n: int) -> str:
    return f'{n:064x}'


def _naive(day: int) -> dt.datetime:
    return dt.datetime(2024, 3, day, 12, tzinfo=dt.UTC).replace(tzinfo=None)


@dataclass
class World:
    """Uploaded photos by key, the links table, and the files the front holds."""

    template: str = DEFAULT
    enabled: bool = True
    photos: dict[int, dict[str, Any]] = field(default_factory=dict)
    links: dict[int, tuple[str, int]] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    calls: list[tuple[str, list[Any]]] = field(default_factory=list)
    refuse: str | None = None
    erase_after_link: set[int] = field(default_factory=set)

    def add(self, key: int, name: str, day: int | None) -> None:
        self.photos[key] = {
            'storage_key': f'store/projects/{KEY}/originals/{_sha(key)[:2]}/{_sha(key)}',
            'name': name,
            'taken': None if day is None else _naive(day),
        }


class FakeFront:
    def __init__(self, world: World) -> None:
        self.w = world

    async def link_originals(self, _project: int, _slug: str, links: Any) -> list[Any]:
        self.w.calls.append(('link', list(links)))
        if self.w.refuse:
            raise PhotoPathRefusedError('link_originals', self.w.refuse, 'refused')
        out: list[Any] = []
        for key, path in links:
            held = self.w.files.get(path)
            if held is not None and held != key:
                out.append(PhotoPathError(key=key, kind='conflict', detail='another file'))
            else:
                out.append(held is None)
                self.w.files[path] = key
        for key, _path in links:
            for photo_key in list(self.w.erase_after_link):
                if self.w.photos[photo_key]['storage_key'] == key:
                    del self.w.photos[photo_key]
                    self.w.erase_after_link.discard(photo_key)
        return out

    async def remove_links(self, _project: int, _slug: str, paths: Any) -> list[Any]:
        self.w.calls.append(('remove', list(paths)))
        return [self.w.files.pop(p, None) is not None for p in paths]


class Ctx:
    def __init__(self, resume: dict[str, Any] | None = None) -> None:
        self.resume_from = resume
        self.checkpoints: list[dict[str, Any]] = []

    @asynccontextmanager
    async def session(self) -> Any:
        yield object()

    async def checkpoint(self, cursor: dict[str, Any]) -> None:
        self.checkpoints.append(cursor)

    async def progress(self, *_args: Any) -> None:
        return None

    def cancelled(self) -> bool:
        return False

    def paused(self) -> bool:
        return False


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()

    @asynccontextmanager
    async def bound(_ctx: Any) -> Any:
        yield PROJECT

    async def get_by_id(_s: Any, _p: Any) -> Any:
        return SimpleNamespace(lock_key=KEY, slug='lib')

    async def read_values(_s: Any, _p: Any) -> Any:
        return SimpleNamespace(storage_tree=w.enabled, storage_tree_template=w.template)

    async def facts_page(_s: Any, _p: Any, after: int, limit: int, *, album: bool) -> list[Any]:
        keys = [k for k in sorted(w.photos) if k > after][:limit]
        return [
            repo.FactsRow(
                photo_key=k,
                storage_key=w.photos[k]['storage_key'],
                source_identifier=w.photos[k]['name'],
                image_id=uuid.UUID(int=k),
                taken_local=w.photos[k]['taken'],
                camera=None,
                album=None,
                link_path=w.links[k][0] if k in w.links else None,
                template_rev=w.links[k][1] if k in w.links else None,
            )
            for k in keys
        ]

    async def holders(_s: Any, _p: Any, paths: list[str]) -> dict[str, int]:
        return {path: k for k, (path, _rev) in w.links.items() if path in paths}

    async def stale_paths(_s: Any, _p: Any, rev: int, after: str, limit: int) -> list[str]:
        found = sorted(p for p, r in w.links.values() if r != rev and p > after)
        return found[:limit]

    async def upsert(_s: Any, _p: Any, rev: int, links: list[tuple[int, str]]) -> list[int]:
        # the real statement joins the photos FOR KEY SHARE: an erased photo gets no row
        written = [(key, path) for key, path in links if key in w.photos]
        for key, path in written:
            w.links[key] = (path, rev)
        return [key for key, _ in written]

    async def forget(_s: Any, _p: Any, paths: list[str]) -> None:
        w.links = {k: v for k, v in w.links.items() if v[0] not in paths}

    monkeypatch.setattr(service, 'bound_job_project', bound)
    monkeypatch.setattr(service, 'get_by_id', get_by_id)
    monkeypatch.setattr(service.settings, 'read_values', read_values)
    monkeypatch.setattr(service, 'get_photo_path_client', lambda: FakeFront(w))
    monkeypatch.setattr(service, 'store_is_bucket', lambda: False)
    for name, fn in {
        'facts_page': facts_page,
        'holders': holders,
        'stale_paths': stale_paths,
        'upsert': upsert,
        'forget': forget,
    }.items():
        monkeypatch.setattr(service.repo, name, fn)
    return w


async def _build(ctx: Ctx | None = None) -> JobResult:
    done = await service.run_build_job(fake_job_context(ctx or Ctx()))
    assert isinstance(done, JobResult)
    return done


@pytest.mark.asyncio
async def test_every_uploaded_photo_is_linked_by_the_layout_and_a_second_build_writes_nothing(
    world: World,
) -> None:
    world.add(1, 'IMG_1.jpg', 9)
    world.add(2, 'IMG_2.jpg', 10)
    world.add(3, 'scan.png', None)

    first = await _build()
    calls_after_first = len(world.calls)
    second = await _build()

    assert first.result == {'linked': 3, 'unchanged': 0, 'removed': 0, 'failed': 0}
    assert sorted(world.files) == [
        '2024/2024-03-09/IMG_1.jpg',
        '2024/2024-03-10/IMG_2.jpg',
        'undated/scan.png',
    ]
    assert second.result == {'linked': 0, 'unchanged': 3, 'removed': 0, 'failed': 0}
    assert len(world.calls) == calls_after_first, 'the second build sent nothing to the front'


@pytest.mark.asyncio
async def test_photos_that_share_a_path_get_suffixes_by_key_and_keep_them(world: World) -> None:
    for key in (4, 9, 12):
        world.add(key, 'IMG.jpg', 9)
    await _build()
    assert {k: v[0] for k, v in world.links.items()} == {
        4: '2024/2024-03-09/IMG.jpg',
        9: '2024/2024-03-09/IMG (2).jpg',
        12: '2024/2024-03-09/IMG (3).jpg',
    }
    world.add(13, 'IMG.jpg', 9)
    await _build()
    assert world.links[13][0] == '2024/2024-03-09/IMG (4).jpg'
    assert world.links[9][0] == '2024/2024-03-09/IMG (2).jpg', 'an earlier photo never moves'


@pytest.mark.asyncio
async def test_a_layout_change_moves_every_link_and_leaves_no_stale_one(world: World) -> None:
    world.add(1, 'a.jpg', 9)
    world.add(2, 'b.jpg', 10)
    await _build()
    old = set(world.files)

    world.template = '{yyyy}/{filename}'
    done = await _build()

    assert done.result is not None
    assert done.result['removed'] == 2
    assert sorted(world.files) == ['2024/a.jpg', '2024/b.jpg']
    assert not old & set(world.files)
    assert {v[0] for v in world.links.values()} == set(world.files), 'every row has its file'


@pytest.mark.asyncio
async def test_a_photo_whose_date_changed_moves_and_its_earlier_link_goes(world: World) -> None:
    world.add(1, 'a.jpg', 9)
    await _build()
    world.photos[1]['taken'] = _naive(20)
    await _build()
    assert list(world.files) == ['2024/2024-03-20/a.jpg']


@pytest.mark.asyncio
async def test_a_path_the_front_refuses_is_counted_and_the_job_ends_with_errors(
    world: World,
) -> None:
    world.add(1, 'a.jpg', 9)
    world.files['2024/2024-03-09/a.jpg'] = 'someone else'
    done = await _build()
    assert done.result == {'linked': 0, 'unchanged': 0, 'removed': 0, 'failed': 1}
    assert done.with_errors
    assert world.links == {}, 'no row for a link that was not made'


@pytest.mark.asyncio
async def test_a_tree_on_another_file_system_fails_the_job_with_its_sentence(
    world: World,
) -> None:
    world.add(1, 'a.jpg', 9)
    world.refuse = 'store_not_one_mount'
    with pytest.raises(RuntimeError, match='another disk than the originals'):
        await _build()


@pytest.mark.asyncio
async def test_a_bucket_store_refuses_the_build_with_its_sentence(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, 'store_is_bucket', lambda: True)
    assert service.refusal(DEFAULT) == service.BUCKET_REFUSAL
    with pytest.raises(RuntimeError, match='bucket'):
        await _build()


@pytest.mark.asyncio
async def test_a_layout_the_tree_refuses_is_a_served_refusal_not_a_link(world: World) -> None:
    world.template = '../{filename}'
    assert 'not usable' in (service.refusal(world.template) or '')
    with pytest.raises(RuntimeError, match='not usable'):
        await _build()
    assert world.files == {}


@pytest.mark.asyncio
async def test_a_resumed_job_starts_after_its_checkpoint(world: World) -> None:
    for key in (1, 2, 3):
        world.add(key, f'{key}.jpg', 9)
    ctx = Ctx({'phase': 'link', 'after_key': 2})
    done = await _build(ctx)
    assert done.result is not None
    assert done.result is not None
    assert done.result['linked'] == 1
    assert list(world.links) == [3]


@pytest.mark.asyncio
async def test_a_photo_erased_while_its_link_is_made_leaves_no_link_behind(world: World) -> None:
    """The erasure commits between the facts read and the row write (audit F8): it found no row to
    remove the link by, so the build must take back the link it just made."""
    world.add(1, 'a.jpg', 1)
    world.add(2, 'b.jpg', 2)
    world.erase_after_link = {2}
    done = await _build()
    assert sorted(world.links) == [1]
    assert len(world.files) == 1, world.files
    assert done.result is not None
    assert done.result['linked'] == 1


@pytest.mark.asyncio
async def test_the_links_of_erased_photos_are_read_for_the_project_only() -> None:
    """Audit F11: ``PATHS_OF_SQL`` carries the project predicate and its bound value."""
    sent: list[tuple[str, dict[str, Any]]] = []

    class Session:
        async def execute(self, statement: Any, params: dict[str, Any]) -> Any:
            sent.append((str(statement), params))
            return []

    assert await repo.paths_of(fake_session(Session()), PROJECT, [3, 1]) == []
    ((statement, params),) = sent
    assert 'project_id' in statement
    assert params['p'] == PROJECT


def test_the_served_sentences_name_no_setting_variable() -> None:
    for sentence in (service.SENTENCE, service.OFF, service.ONE_MOUNT_REFUSAL):
        assert 'OP_' not in sentence
    assert 'in the settings' not in service.OFF
