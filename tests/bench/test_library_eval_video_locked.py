"""library_eval_video: the locked-video leak bar of the exclusion row (owner session, key views)."""

from __future__ import annotations

import json as json_text
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _accounts_wire as wire,
    _video_eval_bars as ve_bars,
    _video_eval_locked as locked,
    _video_eval_rows_search as ve_rows_search,
)
from scripts.bench._accounts_ctx import Person
from scripts.bench._accounts_http import Client, Reply
from tests._fake_args import fake_as
from tests.bench import _video_eval_fakes as fx
from tests.bench.test_library_eval_video import _exclusion_ctx


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

LIB = wire.LIBRARY.format(project='p')
SECRET = 'owner-secret-password'


class FakeOwner:
    """The owner's cookie session: records every call, answers the locked-folder routes."""

    def __init__(self, locked_flag: bool = True) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.locked_flag = locked_flag
        self.before_send: Callable[[str], None] | None = None

    def send(self, method: str, path: str, *, json: Any = None, **kw: Any) -> Reply:
        if self.before_send is not None:
            self.before_send(path)
        self.calls.append((method, path, json))
        body = {'annotations': {'locked': self.locked_flag}} if path == f'{LIB}/photos/i1' else {}
        return Reply(200, httpx.Headers(), json_text.dumps(body))

    def paths(self) -> list[str]:
        return [f'{m} {p}' for m, p, _ in self.calls]


def _ctx(tmp_path: Path, owner: FakeOwner | None, *, timeline_has_i1: bool = False) -> Any:
    tiles = [fx.tile('i2'), fx.tile('ph1', media_kind='photo')]
    ctx = _exclusion_ctx(tmp_path, [fx.tile('i1'), *tiles], [{'image_id': 'i2'}])
    ctx.project = 'p'
    api = ctx.api
    state = {'locked': False}
    detail = api.gets['/library/videos/i1']

    def i1_detail(params: dict[str, Any]) -> Any:
        if state['locked']:
            req = httpx.Request('GET', 'http://x/library/videos/i1')
            raise httpx.HTTPStatusError(
                '404', request=req, response=httpx.Response(404, request=req)
            )
        return detail

    api.gets['/library/videos/i1'] = i1_detail
    shown = {'photos': [fx.tile('i1'), *tiles] if timeline_has_i1 else tiles, 'next_cursor': None}
    everything = {'photos': [fx.tile('i1'), *tiles], 'next_cursor': None}

    def timeline(params: dict[str, Any]) -> Any:
        return shown if state['locked'] else everything

    api.gets['/library/timeline/photos'] = timeline
    if owner is not None:

        def flip(path: str) -> None:
            if path.endswith('/locked/move_in'):
                state['locked'] = True
            if path.endswith('/locked/move_out'):
                state['locked'] = False

        owner.before_send = flip
        ctx.owner_session = lambda: locked.OwnerSession(
            fake_as(Client, owner), Person('owner', 'o@x.test', SECRET)
        )
    return ctx


def _locked_row(ctx: Any) -> dict[str, Any]:
    return {r['bar']: r for r in ve_rows_search.row_exclusion(ctx)}[
        ve_bars.EXCLUSION_LOCKED_LEAKS.name
    ]


def test_without_an_owner_session_the_bar_is_not_measured_and_names_the_args(
    tmp_path: Path,
) -> None:
    row = _locked_row(_ctx(tmp_path, None))
    assert row['verdict'] == 'not_measured'
    assert '--owner-email' in row['note']
    assert '--owner-password-file' in row['note']


def test_a_video_the_key_no_longer_sees_passes_and_is_taken_out_again(tmp_path: Path) -> None:
    owner = FakeOwner()
    row = _locked_row(_ctx(tmp_path, owner))
    assert (row['verdict'], row['value'], row['file']) == ('pass', 0, 'a.mp4')
    paths = owner.paths()
    assert paths[0] == f'POST {wire.REAUTH}'
    assert paths[1:4] == [
        f'PUT {wire.ACCOUNT_PIN}',
        f'POST {wire.ACCOUNT_UNLOCK}',
        f'POST {LIB}/locked/move_in',
    ]
    assert f'GET {LIB}/photos/i1' in paths  # locked==true is read through the owner's session
    assert paths[-2:] == [f'POST {LIB}/locked/move_out', f'POST {wire.ACCOUNT_LOCK}']
    assert paths.index(f'POST {wire.ACCOUNT_UNLOCK}') < paths.index(f'POST {LIB}/locked/move_in')
    assert SECRET not in json_text.dumps(row)


def test_a_locked_video_the_key_still_lists_fails_and_names_the_surface(tmp_path: Path) -> None:
    owner = FakeOwner()
    row = _locked_row(_ctx(tmp_path, owner, timeline_has_i1=True))
    assert (row['verdict'], row['value'], row['leaked_on']) == ('fail', 1, ['timeline'])
    assert owner.paths()[-2] == f'POST {LIB}/locked/move_out'


def test_a_move_that_the_owner_session_does_not_read_as_locked_is_not_measured(
    tmp_path: Path,
) -> None:
    owner = FakeOwner(locked_flag=False)
    row = _locked_row(_ctx(tmp_path, owner))
    assert row['verdict'] == 'not_measured'
    assert owner.paths()[-2] == f'POST {LIB}/locked/move_out'


def test_the_video_goes_back_out_when_a_key_view_raises(tmp_path: Path) -> None:
    owner = FakeOwner()
    ctx = _ctx(tmp_path, owner)

    def boom(params: dict[str, Any]) -> Any:
        if not any(path.endswith('/locked/move_in') for _, path, _ in owner.calls):
            return {'memories': [], 'next_cursor': None}  # the reads before the video is locked
        raise RuntimeError('timeline down')

    ctx.api.gets['/library/memories'] = boom
    with pytest.raises(RuntimeError, match='timeline down'):
        ve_rows_search.row_exclusion(ctx)
    assert f'POST {LIB}/locked/move_out' in owner.paths()
