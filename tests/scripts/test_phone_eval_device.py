"""Rows ``compare``, ``restore`` and ``connect`` of the chapter 16 kit (lane EK16).

The server is a recorded stand-in answering over ``httpx.MockTransport``; the browser flow is played against a
stand-in of the accounts routes (chapter 13's names), each bug the rows must catch a switch on it.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _eval_sets_ch9 as sets,
    _phone_api as api,
    _phone_kit as kit_mod,
    _phone_rows_device as rows,
    phone_eval,
)
from scripts.bench._eval_api import EXIT_PRECONDITION
from tests.scripts._phone_fakes_library import FakeLibrary
from tests.scripts._phone_fakes_upload import FakeBackup


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.bench._eval_api import Bar


def relaxed(row: str) -> dict[str, Bar]:
    return {b.name: replace(b, min_photos=1) for b in phone_eval.ROW_BARS[row]}


def by_bar(verdicts: list[dict[str, Any]]) -> dict[str, str]:
    return {v['bar']: v['verdict'] for v in verdicts}


def kit_over(handler: Any, tmp_path: Path, **options: Any) -> kit_mod.Kit:
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(handler))
    return kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, options, timeout=5)


# ------------------------------------------------------------------ compare


class FakeCompare(FakeBackup):
    def __init__(self) -> None:
        super().__init__(n_photos=3)
        self.members_bytes: dict[tuple[str, str], bytes] = {}

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix('/curation/projects/p/library')
        if path == '/timeline/buckets':
            return httpx.Response(
                200,
                json={
                    'buckets': [{'key': '2020-01'}],
                    'undated_count': 0,
                    'total': len(self.visible()),
                },
            )
        if path.startswith('/photos/') and '/files/' in path:
            _, _, image_id, _, role = path.split('/')
            found = self.members_bytes.get((image_id, role))
            return httpx.Response(200, content=found) if found is not None else httpx.Response(404)
        return super().handler(request)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compare_world(tmp_path: Path) -> tuple[kit_mod.Kit, FakeCompare, dict[str, Any]]:
    server = FakeCompare()
    server.add_album('Holiday', ['img000', 'img001'])
    server.favourite('img001')
    server.members_bytes[('img000', 'motion')] = b'movie'
    server.members_bytes[('img001', 'edited')] = b'edit'
    server.members_bytes[('img001', 'recipe')] = b'plist'
    assets = {
        'assets': [
            {'ref': 'r0', 'role': 'original', 'image_id': 'img000', 'sha256': sha(b'0'), 'favourite': False, 'albums': ['Holiday']},
            {'ref': 'r1', 'role': 'original', 'image_id': 'img001', 'sha256': sha(b'1'), 'favourite': True, 'albums': ['Holiday']},
            {'ref': 'r2', 'role': 'original', 'image_id': 'img002', 'sha256': sha(b'2'), 'favourite': False, 'albums': []},
            {'ref': 'm0', 'role': 'motion', 'of': 'r0', 'sha256': sha(b'movie')},
            {'ref': 'm1', 'role': 'edited', 'of': 'r1', 'sha256': sha(b'edit')},
            {'ref': 'm2', 'role': 'recipe', 'of': 'r1', 'sha256': sha(b'plist')},
        ]
    }  # fmt: skip
    server.stored = {'img000': sha(b'0'), 'img001': sha(b'1'), 'img002': sha(b'2')}
    path = tmp_path / 'assets.json'
    path.write_text(json.dumps(assets))
    kit = kit_over(server.handler, tmp_path, assets=path, device='dev')
    return kit, server, assets


def test_the_compare_row_passes_when_the_server_holds_what_the_simulator_exported(
    tmp_path: Path,
) -> None:
    kit, _, _ = compare_world(tmp_path)
    out = rows.row_compare(kit, relaxed('compare'))
    assert set(by_bar(out).values()) == {'pass'}, by_bar(out)
    assert next(v for v in out if v['bar'] == 'compare_members_wrong')['n'] == 3


def test_each_kind_of_difference_fails_its_own_bar(tmp_path: Path) -> None:
    kit, server, _ = compare_world(tmp_path)
    server.stored.pop('img002')
    server.members_bytes[('img001', 'edited')] = b'other'
    server.photos['img000'] = {**server.photos['img000'], 'favourite': True}
    server.members['Holiday'] = ['img000']
    server.add_photo('img003')  # a photo the phone never exported
    got = by_bar(rows.row_compare(kit, relaxed('compare')))
    assert got['compare_originals_not_kept'] == 'fail'
    assert got['compare_members_wrong'] == 'fail'
    assert got['compare_favourites_differ'] == 'fail'
    assert got['compare_album_memberships_differ'] == 'fail'
    assert got['compare_extra_photos_held'] == 'fail'


def test_the_compare_row_waits_for_the_asset_list_and_the_device(tmp_path: Path) -> None:
    kit = kit_over(FakeCompare().handler, tmp_path)
    assert rows.row_compare(kit, relaxed('compare'))[0]['verdict'] == 'not_measured'


# ------------------------------------------------------------------ restore


class FakeDriver:
    """A restore point and the two restores, played on the stand-in server; ``settle`` is what the product's
    restore must do to the phone's marks and floor, and ``False`` is the defect the row exists to catch."""

    def __init__(self, server: FakeLibrary, settle: bool) -> None:
        self.server, self.settle = server, settle
        self.point: dict[str, Any] = {}

    def back_up(self) -> dict[str, Any]:
        self.point = copy.deepcopy({k: v for k, v in self.server.__dict__.items() if k != 'xid'})
        return self.point

    def restore(self, point: dict[str, Any], counter: int) -> None:
        self.server.__dict__.update(copy.deepcopy(point))
        self.server.xid = counter
        if self.settle:
            self.server.floor = self.server.xid + 1

    def restore_same_cluster(self, point: dict[str, Any]) -> None:
        self.restore(point, self.server.xid)

    def restore_fresh_cluster(self) -> None:
        low = 50  # the new cluster's counter is below the ids the restored marks carry
        self.restore(self.point, low)
        if self.settle:
            top = max(m[0] for m in self.server.marks.values())
            shift = top - low + 5
            self.server.marks = {k: (m[0] - shift, *m[1:]) for k, m in self.server.marks.items()}
            self.server.floor = low
            for held in self.server.checkpoints.values():
                held.update(dict.fromkeys(held, (low - 1, 0, 0)))


def restore_world(tmp_path: Path, settle: bool) -> tuple[kit_mod.Kit, FakeDriver]:
    server = FakeLibrary(n_photos=30)
    kit = kit_over(server.handler, tmp_path)
    return kit, FakeDriver(server, settle)


def test_a_restore_that_settles_the_marks_resets_the_phone_once_in_both_clusters(
    tmp_path: Path,
) -> None:
    kit, driver = restore_world(tmp_path, settle=True)
    out = rows.row_restore(kit, relaxed('restore'), driver)
    assert len(out) == 6
    assert set(by_bar(out).values()) == {'pass'}, out
    assert {v['mode'] for v in out} == set(rows.MODES)


def test_a_restore_that_leaves_the_floor_alone_leaves_the_phone_with_deleted_photos(
    tmp_path: Path,
) -> None:
    kit, driver = restore_world(tmp_path, settle=False)
    out = rows.row_restore(kit, relaxed('restore'), driver)
    same = {v['bar']: v['verdict'] for v in out if v['mode'] == 'same_cluster'}
    assert (
        same['restore_reset_once'] == 'fail'
    )  # the ack is below the running counter: "ahead" never fires
    assert (
        same['restore_resync_differences'] == 'fail'
    )  # and the phone still lacks the photos the restore brought back


def test_the_restore_row_builds_chapter_11s_kit_and_its_stack_guard_refuses_a_bad_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Chapter 11's kit is in the tree, so the row no longer says it is missing: it builds the kit's own
    stack, whose guard refuses a compose project that is not a plain name (precondition exit 8)."""
    kit = kit_over(
        FakeLibrary().handler,
        tmp_path,
        compose_project='p',
        restore_targets=['local'],
        api='http://t',
    )
    with pytest.raises(SystemExit) as stop:
        rows.row_restore(kit, relaxed('restore'))
    assert stop.value.code == EXIT_PRECONDITION
    assert 'is not a plain project name' in capsys.readouterr().err


# ------------------------------------------------------------------ connect


class FakeAccounts:
    """Chapter 13's sign-in and key routes plus the device connect, and the phone routes behind the key."""

    def __init__(self) -> None:
        self.backup = FakeBackup()
        self.codes: dict[str, dict[str, Any]] = {}
        self.keys: dict[str, dict[str, Any]] = {}
        self.single_use = True
        self.session_token = 'tok'
        self.stepped_token = 'tok-stepped'
        self.expire = False
        self.media_ignores_revocation = False
        self.differing_refusal_bodies = False
        self.seen_origins: list[str] = []

    def refused(self, why: str) -> httpx.Response:
        message = why if self.differing_refusal_bodies else 'The code is not valid.'
        return httpx.Response(
            401, json={'detail': {'error': 'device_code_invalid', 'message': message}}
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        self.seen_origins.append(request.headers.get('origin', ''))
        if path == '/curation/auth/login':
            return httpx.Response(
                200,
                json={'ok': True},
                headers={'set-cookie': '__Host-op_session=tok; Secure; HttpOnly'},
            )
        if path.startswith(('/curation/auth/reauth', '/curation/account/')):
            expected = self.session_token if path.endswith('/reauth') else self.stepped_token
            if request.headers.get('cookie', '') != f'__Host-op_session={expected}':
                return httpx.Response(401)
            return self.account(request, path, body)
        if path == '/curation/auth/device/token':
            return self.token(body)
        if path.startswith('/phone/v1/uploads'):
            return self.hook(request)
        return self.library(request)

    def account(self, request: httpx.Request, path: str, body: dict[str, Any]) -> httpx.Response:
        if path.endswith('/reauth'):  # the product issues a new session token at step-up
            return httpx.Response(
                204,
                headers={'set-cookie': f'__Host-op_session={self.stepped_token}; Secure; HttpOnly'},
            )
        if path.endswith('/devices/connect'):
            code = f'code-{len(self.codes)}'
            self.codes[code] = {'challenge': body['challenge'], 'used': False}
            redirect = (
                f'io.github.davidamacey.cropwright://connect?code={code}&state={body["state"]}'
            )
            return httpx.Response(200, json={'redirect': redirect})
        if request.method == 'GET':
            rows_ = [{'key_id': v['id'], 'name': v['name']} for v in self.keys.values()]
            return httpx.Response(200, json={'keys': rows_})
        key_id = path.rsplit('/', 1)[1]
        for v in self.keys.values():
            if v['id'] == key_id:
                v['revoked'] = True
        return httpx.Response(204)

    def token(self, body: dict[str, Any]) -> httpx.Response:
        row = self.codes.get(body['code'])
        if row is None or (row['used'] and self.single_use):
            return self.refused('used')
        digest = hashlib.sha256(body['code_verifier'].encode()).digest()
        if base64.urlsafe_b64encode(digest).rstrip(b'=').decode() != row['challenge']:
            return self.refused('wrong')
        if self.expire:
            return self.refused('expired')
        row['used'] = True
        secret = f'op_abc_{len(self.keys)}secret'
        self.keys[secret] = {
            'id': f'key-{len(self.keys)}',
            'name': 'Cropwright on EK16 scripted phone',
            'revoked': False,
        }
        return httpx.Response(
            201, json={'secret': secret, 'key': {'key_id': self.keys[secret]['id']}}
        )

    def valid(self, request: httpx.Request) -> bool:
        secret = request.headers.get('authorization', '').removeprefix('Bearer ')
        return secret in self.keys and not self.keys[secret]['revoked']

    def hook(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(201) if self.valid(request) else httpx.Response(401)

    def library(self, request: httpx.Request) -> httpx.Response:
        if not self.valid(request) and not (
            self.media_ignores_revocation and '/thumbnail' in request.url.path
        ):
            return httpx.Response(401, json={'detail': {'error': 'credential_refused'}})
        if request.url.path.endswith('/phone/config'):
            return httpx.Response(200, json={})
        if '/thumbnail' in request.url.path:
            return httpx.Response(200, content=b'x')
        if request.url.path.endswith('/timeline/buckets'):
            return httpx.Response(
                200, json={'buckets': [{'key': '2020-01'}], 'undated_count': 0, 'total': 1}
            )
        if request.url.path.endswith('/timeline/photos'):
            return httpx.Response(
                200, json={'photos': [{'image_id': 'img000'}], 'next_cursor': None}
            )
        return self.backup.handler(request)


def connect_kit(
    server: FakeAccounts, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options: Any
) -> kit_mod.Kit:
    monkeypatch.setenv('OP_EK16_PASSWORD', 'correct horse')
    opts = {
        'email': 'a@example.test', 'origin': 'https://photos.example.test', 'api': 'http://t', 'skip_expiry': True,
        'upload_url': 'http://t/phone/v1/uploads/', **options,
    }  # fmt: skip
    return kit_over(server.handler, tmp_path, **opts)


def run_connect(server: FakeAccounts, kit: kit_mod.Kit) -> list[dict[str, Any]]:
    transport = httpx.MockTransport(server.handler)
    return rows.row_connect(kit, relaxed('connect'), transport=transport)


def test_pkce_pairs_follow_rfc_7636_s256() -> None:
    verifier, challenge = rows.pkce_pair()
    assert 43 <= len(verifier) <= 128
    assert (
        challenge
        == base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .rstrip(b'=')
        .decode()
    )
    assert '=' not in challenge
    assert rows.pkce_pair()[0] != verifier


def test_the_redirect_gives_its_code_only_for_the_state_asked() -> None:
    redirect = 'io.github.davidamacey.cropwright://connect?code=abc&state=s1'
    assert rows.code_from_redirect(redirect, 's1') == 'abc'
    with pytest.raises(kit_mod.SetupError, match='state'):
        rows.code_from_redirect(redirect, 's2')


def test_the_connect_row_passes_on_a_server_that_keeps_every_refusal_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeAccounts()
    out = run_connect(server, connect_kit(server, tmp_path, monkeypatch))
    assert set(by_bar(out).values()) == {'pass'}, out
    assert (
        next(v for v in out if v['bar'] == 'connect_refusals_not_one_401')['n'] == 2
    )  # wrong verifier and used code
    assert next(v for v in out if v['bar'] == 'connect_refusals_not_one_401')['skipped'] == 1
    assert len(server.keys) == 1
    assert next(iter(server.keys.values()))['revoked']
    assert all(
        o == 'https://photos.example.test' for o in server.seen_origins[:3]
    )  # chapter 13's CSRF rule
    assert next(iter(server.keys)) not in json.dumps(out)  # the key secret is never in a result


def test_a_code_that_works_twice_fails_the_one_401_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeAccounts()
    server.single_use = False
    out = by_bar(run_connect(server, connect_kit(server, tmp_path, monkeypatch)))
    assert out['connect_refusals_not_one_401'] == 'fail'


def test_refusals_that_differ_by_cause_fail_the_one_401_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeAccounts()
    server.differing_refusal_bodies = True
    out = by_bar(run_connect(server, connect_kit(server, tmp_path, monkeypatch)))
    assert out['connect_refusals_not_one_401'] == 'fail'


def test_a_media_route_that_ignores_revocation_fails_the_revoked_key_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeAccounts()
    server.media_ignores_revocation = True
    out = run_connect(server, connect_kit(server, tmp_path, monkeypatch))
    revoked = next(v for v in out if v['bar'] == 'connect_revoked_key_accepted')
    assert revoked['verdict'] == 'fail'
    assert (revoked['k'], revoked['n']) == (1, 3)


def test_an_expired_code_waits_its_lifetime_once_and_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeAccounts()
    server.expire = True
    waited: list[float] = []
    monkeypatch.setattr(rows.time, 'sleep', waited.append)
    kit = connect_kit(server, tmp_path, monkeypatch, skip_expiry=False)
    with httpx.Client(transport=httpx.MockTransport(server.handler), base_url='http://t') as plain:
        browser = rows.Browser(
            'http://t', 'https://x', 'a@example.test', 'pw', httpx.MockTransport(server.handler)
        )
        answer = rows.expired_code(kit, plain, browser)
    assert waited == [rows.CODE_LIFETIME_SECONDS + rows.EXPIRY_MARGIN_SECONDS]
    assert answer is not None
    assert answer.status_code == httpx.codes.UNAUTHORIZED


def test_the_connect_row_waits_for_an_account_and_never_takes_the_password_as_a_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_EK16_PASSWORD', raising=False)
    server = FakeAccounts()
    out = rows.row_connect(
        kit_over(
            server.handler, tmp_path, email='a@example.test', origin='https://x', api='http://t'
        ),
        relaxed('connect'),
    )
    assert out[0]['verdict'] == 'not_measured'
    flags = {a.option_strings[0] for a in phone_eval.build_parser()._actions if a.option_strings}
    assert not {f for f in flags if 'password' in f} - {'--password-env'}
