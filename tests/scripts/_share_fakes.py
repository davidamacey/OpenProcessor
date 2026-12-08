"""A fake front for the sharing evaluation kit: just enough of the routes of chapters 13 and 15 to run ``--prepare`` and
the rows without a stack (lane EK15). Routes are a table of ``(method, path regex, handler)``; an unknown route answers
501 so the kit never silently calls a route the fake does not model."""

from __future__ import annotations

import html
import io
import json
import re
import uuid
import zipfile
from typing import Any

import httpx


FILE_NAME = re.compile(rb'filename="([^"]+)"')
ID = r'[^/]+'


def new(prefix: str) -> str:
    return f'{prefix}-{uuid.uuid4().hex[:6]}'


class FakeFront:
    def __init__(self) -> None:
        self.projects: dict[str, dict[str, Any]] = {}
        self.images: dict[str, str] = {}  # image_id -> file name
        self.calls: list[tuple[str, str]] = []
        self.links: dict[str, dict[str, Any]] = {}
        self.confirmed: dict[str, list[str]] = {}  # person_id -> face ids confirmed to it
        self.table: list[tuple[str, str, Any]] = [
            ('POST', r'/auth/login$', self.login),
            ('POST', r'/auth/reauth$', lambda *_: httpx.Response(204)),
            ('GET', r'/auth/session$', lambda *_: self.json({'user': {'user_id': new('u')}})),
            ('POST', r'/auth/setup/', self.setup),
            ('POST', r'/admin/users$', self.create_user),
            ('PATCH', r'/admin/users/', lambda *_: self.json({})),
            ('DELETE', r'/admin/users/', lambda *_: self.json({})),
            (
                'GET',
                r'^/curation/projects$',
                lambda *_: self.json({'projects': list(self.projects.values())}),
            ),
            ('POST', r'^/curation/projects$', self.create_project),
            ('POST', r'/ingest/upload$', self.upload),
            (
                'GET',
                r'/library$',
                lambda *_: self.json(self.summary()),
            ),
            ('GET', rf'/library/photos/{ID}$', self.photo),
            ('POST', rf'/people/{ID}/faces/confirm$', self.confirm_faces),
            (
                'POST',
                r'/trash/empty$',
                self.empty_trash,
            ),
            ('POST', r'/people/grouping/runs$', lambda *_: self.json({'id': 'job-1'})),
            (
                'POST',
                r'/exclusions$',
                lambda *_: self.json({'rule_id': 'r', 'sweep_job_id': 'job-1'}, 201),
            ),
            (
                'GET',
                r'^/curation/projects/[^/]+/jobs/',
                lambda *_: self.json({'status': 'completed'}),
            ),
            ('POST', r'/library/albums$', lambda *_: self.json({'album_id': new('album')}, 201)),
            (
                'POST',
                r'/library/(photos/(annotations|trash|restore)|albums/[^/]+/photos)$',
                lambda *_: self.json({'job_id': None}),
            ),
            ('PUT', r'/share$', lambda *_: self.json({'share_id': new('share')})),
            ('POST', r'/share/grants$', lambda *_: self.json({'grant_id': new('grant')}, 201)),
            ('POST', r'/shares/links$', self.create_link),
            (
                'POST',
                r'/partners$',
                lambda *_: self.json({'partners': [{'partner_id': 'partner-1'}]}, 201),
            ),
            (
                'GET',
                r'/partners$',
                lambda *_: self.json({'partners': [{'partner_id': 'partner-1'}]}),
            ),
            ('POST', r'/account/groups$', lambda *_: self.json({'group_id': 'group-1'}, 201)),
            ('PUT', r'/members$', lambda *_: self.json({})),
            ('DELETE', r'/library/albums/[^/]+$', lambda *_: self.json({})),
            ('GET', r'/api_keys$', self.key_page),
            ('POST', r'/api_keys$', self.make_key),
        ]

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    @staticmethod
    def json(body: Any, status: int = 200, headers: dict[str, str] | None = None) -> httpx.Response:
        return httpx.Response(status, json=body, headers=headers)

    def handle(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        self.calls.append((method, path))
        is_json = request.headers.get('content-type', '').startswith('application/json')
        body = json.loads(request.content) if request.content and is_json else {}
        for m, pattern, handler in self.table:
            if m == method and re.search(pattern, path):
                return handler(path, body, request)
        return httpx.Response(501, json={'detail': f'fake front has no {method} {path}'})

    def login(self, *_: Any) -> httpx.Response:
        return self.json(
            {'user': {'user_id': 'u-owner'}},
            headers={'set-cookie': '__Host-op_session=tok-owner; Path=/; Secure; HttpOnly'},
        )

    def setup(self, *_: Any) -> httpx.Response:
        return self.json(
            {'user': {}}, headers={'set-cookie': f'__Host-op_session={new("tok")}; Path=/; Secure'}
        )

    def create_user(self, *_: Any) -> httpx.Response:
        return self.json(
            {'user': {'user_id': 'x'}, 'setup_link': 'https://x/setup/' + uuid.uuid4().hex[:8]}, 201
        )

    def create_project(
        self, path: str, body: dict[str, Any], request: httpx.Request
    ) -> httpx.Response:
        row = {'slug': body['slug'], 'status': 'active', 'project_id': 'pid-' + body['slug']}
        self.projects[body['slug']] = row
        return self.json({'project': row}, 201)

    def upload(self, path: str, body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        results = []
        for n in (m.decode() for m in FILE_NAME.findall(request.content)):
            iid = str(uuid.uuid5(uuid.NAMESPACE_URL, path + n))
            self.images[iid] = n
            results.append({'source_identifier': n, 'image_id': iid, 'status': 'success'})
        return self.json({'summary': {}, 'results': results})

    def empty_trash(
        self, path: str, body: dict[str, Any], request: httpx.Request
    ) -> httpx.Response:
        """The product's shape: the dry run counts ``n_photos`` and ``n_videos``; the real call must confirm their sum."""
        counts = {'n_photos': 1, 'n_videos': 0}
        if body['dry_run']:
            return self.json({**counts, 'job_id': None})
        if body.get('confirm_count') != 1:
            return self.json({'detail': {'error': 'confirm_mismatch'}}, 409)
        return self.json({**counts, 'job_id': 'job-1'}, 202)

    def key_page(self, path: str, body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        return self.json(
            {'library_options': [{'label': s, 'value': 'wire-' + s} for s in self.projects]}
        )

    def make_key(self, path: str, body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        project = body.get('project_id')
        if project is not None and project.removeprefix('wire-') not in self.projects:
            return self.json({'detail': {'error': 'project_not_found'}}, 404)
        return self.json({'secret': 'opk_' + uuid.uuid4().hex}, 201)

    def photo(self, path: str, body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        image = path.rsplit('/', 1)[-1]
        name = self.images.get(image, '')
        face = {'face_id': 'f-' + image, 'box': [0.1, 0.1, 0.3, 0.3], 'name': None}
        return self.json({'faces': [{**face, 'person_id': 'p-' + name.split('-')[0]}]})

    def confirm_faces(
        self, path: str, body: dict[str, Any], request: httpx.Request
    ) -> httpx.Response:
        """``POST {L}/people/{person_id}/faces/confirm`` (``FaceActRequest``): ``face_ids`` are needed."""
        faces = body.get('face_ids')
        if not faces:
            return self.json({'detail': 'face_ids or select'}, 422)
        person = path.split('/people/')[1].split('/', maxsplit=1)[0]
        self.confirmed.setdefault(person, []).extend(faces)
        return self.json({'n_faces': len(faces), 'n_photos': len(faces), 'n_skipped': 0, 'dry_run': False, 'person_id': person, 'op_id': 'op-1'})  # fmt: skip

    def summary(self) -> dict[str, Any]:
        """Every image done, and one video the library still counts as pending (the product's old count)."""
        photos = len(self.images)
        return {'coverage': {'faces': {'done': photos, 'pending': 1, 'failed': 0}}}

    def create_link(
        self, path: str, body: dict[str, Any], request: httpx.Request
    ) -> httpx.Response:
        lid = new('link')
        url = (
            f'https://x/s/{body["slug"]}'
            if body.get('slug')
            else 'https://x/s/#' + uuid.uuid4().hex
        )
        self.links[lid] = body
        return self.json({'link': {'link_id': lid}, 'url': url}, 201)


# ------------------------------------------------------------------ a front that models the sharing guard


ACCOUNT_KIND = {
    'owner': 'owner', 'viewer': 'viewer', 'contributor': 'contributor', 'editor': 'editor', 'member': 'group_member',
    'partner': 'partner', 'stranger': 'no_share', 'admin2': 'admin_not_owner', 'other': 'other_library',
    'disabled': 'disabled_with_grant', 'doomed': 'owner_deleting', 'family': 'viewer',
}  # fmt: skip
OPEN_LIMIT = 30
COMMENT_LIMIT = 2000
BIDI_CONTROLS = frozenset(chr(c) for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A)))
CREATED: dict[str, dict[str, Any]] = {  # what a creating route answers (the fields the kit reads back)
    '/share/grants': {'grant_id': 'grant-new'}, '/shares/links': {'link': {'link_id': 'link-new'}, 'url': 'https://x/s/#newkey'},
    '/partners': {'partner_id': 'partner-new'}, '/account/groups': {'group_id': 'group-new'}, '/share': {'share_id': 'share-new'},
}  # fmt: skip


class FakeShareFront(FakeFront):
    """Answers every route of ``_share_wire.ROUTES`` as the tables say, for the kind of caller the cookie names.

    ``defects`` plants a fault: ``403_for_outsider`` (a 403 where a 404 is due), ``viewer_writes`` (a viewer's write
    is let through), ``open_differs`` (a revoked key answers another body), ``no_referrer`` (the header is missing),
    ``leak_hidden`` (a hidden photo is served), ``open_never_limited`` (no 429)."""

    def __init__(self, link_sets: dict[str, str], hidden: set[str], shared: set[str]) -> None:
        super().__init__()
        self.defects: set[str] = set()
        self.link_sets = link_sets  # link_id -> option set
        self.hidden, self.shared = hidden, shared
        self.revoked: set[str] = set()
        self.window_opens = 0
        self.elapsed = 0.0
        self.serves: dict[
            str, set[str]
        ] = {}  # a path part -> the photos served under it (default: all shared)
        self.groups: set[str] = {
            'group-1'
        }  # the groups the owner holds (the product refuses a hundred and first)
        self.group_cap = 100
        self.zip_entries: dict[str, bytes] = {'photo-1.jpg': b'jpeg'}  # what every share zip holds
        self.peak_groups = len(self.groups)
        self.stranger_partner: str | None = (
            None  # the product holds one partner share per person (409 partner_exists)
        )

    def handle(self, request: httpx.Request) -> httpx.Response:
        from scripts.bench import _share_judge as judge

        path, method = request.url.path, request.method
        self.calls.append((method, path))
        if path.endswith('/auth/login'):
            email = json.loads(request.content)['email']
            name = email.split('-')[0] if '-' in email else email.split('@')[0]
            return self.json(
                {'user': {'user_id': 'u-' + name}},
                headers={'set-cookie': f'__Host-op_session=tok-{name}; Path=/; Secure'},
            )
        if path == '/s/' or path.startswith('/s/l/') or path == '/robots.txt':
            return self.page(path)
        route = self.match(method, path)
        if route is None:
            return (
                super().handle(request)
                if not self.is_share_path(path)
                else httpx.Response(404, json={'detail': {'error': 'share_not_found'}})
            )
        kind, link_set = self.who(request, path)
        if path.endswith('/s/open'):
            return self.open_link(request)
        opts = {'allow_download': link_set != 'no_download', 'allow_upload': link_set == 'upload'}
        expect = judge.expectation(route, kind, opts)
        return self.answer(route, kind, expect, path, request)

    def advance(self, seconds: float) -> None:
        """Time passes (the kit's waits are replaced by this): the limiter's minute window ends."""
        self.elapsed += seconds
        if self.elapsed >= 60:
            self.elapsed, self.window_opens = 0.0, 0

    @staticmethod
    def is_share_path(path: str) -> bool:
        return path.startswith(('/curation/s/', '/curation/shared'))

    def match(self, method: str, path: str) -> Any:
        from scripts.bench import _share_wire as w

        for r in (*w.ROUTES, *w.FRONT_ROUTES):
            pattern = '^' + re.sub(r'\\\{[^}]*\\\}', '[^/]+', re.escape(r.path)) + '$'
            if r.method == method and re.match(pattern, path):
                return r
        return None

    def who(self, request: httpx.Request, path: str) -> tuple[str, str | None]:
        auth = request.headers.get('authorization', '')
        if auth.startswith('Bearer opk_'):
            return ('key_read' if 'read' in auth else 'key_limited'), None
        cookies = dict(
            c.split('=', 1) for c in request.headers.get('cookie', '').split('; ') if '=' in c
        )
        for name, value in cookies.items():
            if name == '__Host-op_session':
                return ACCOUNT_KIND[value.removeprefix('tok-')], None
            if name.startswith('__Host-op_link_'):
                lid = name.removeprefix('__Host-op_link_')
                here = f'/s/{lid}' in path
                if value.startswith('dead-'):
                    return 'expired_session', None
                if value.startswith('gate-'):
                    return 'gate_session', None
                if lid in self.revoked:
                    return 'expired_session', None
                return ('link', self.link_sets.get(lid)) if here else ('other_link_cookie', None)
        return 'anonymous', None

    def open_link(self, request: httpx.Request) -> httpx.Response:
        self.window_opens += 1
        key = json.loads(request.content).get('key', '')
        known = {f'key-{lid}': lid for lid in self.link_sets} | {'newkey': 'link-new'}
        if self.window_opens > OPEN_LIMIT and 'open_never_limited' not in self.defects:
            return httpx.Response(
                429, json={'detail': {'error': 'too_many_attempts'}}, headers={'retry-after': '30'}
            )
        if key in known and known[key] not in self.revoked:
            lid = known[key]
            return self.json(
                {'link_id': lid, 'needs_password': self.link_sets.get(lid, 'keep') == 'password'},
                headers={
                    'set-cookie': f'__Host-op_link_{lid}={"gate-" if self.link_sets.get(lid, "keep") == "password" else "ls-"}{lid}; Path=/; Secure'
                },
            )
        body = {'detail': {'error': 'share_not_found'}}
        if 'open_differs' in self.defects and key.startswith(('key-', 'newkey')):
            body = {'detail': {'error': 'share_revoked'}}
        return httpx.Response(404, json=body, headers=self.share_headers())

    def special_groups(self, route: Any, path: str) -> httpx.Response | None:
        if not route.path.endswith('/groups') and not route.path.endswith('/groups/{group_id}'):
            return None
        if route.method == 'GET':
            return self.json({'groups': [{'group_id': g} for g in sorted(self.groups)]})
        if route.method == 'POST':
            if len(self.groups) >= self.group_cap:
                return self.json(
                    {'detail': {'error': 'validation_failed', 'reason': 'too_many_groups'}}, 409
                )
            made = new('group')
            self.groups.add(made)
            self.peak_groups = max(self.peak_groups, len(self.groups))
            return self.json({'group_id': made}, 201)
        if route.method == 'DELETE':
            if 'group_delete_fails' in self.defects:
                return self.json({'detail': {'error': 'internal'}}, 500)
            gone = path.rsplit('/', 1)[-1] in self.groups
            self.groups.discard(path.rsplit('/', 1)[-1])
            return (
                httpx.Response(204)
                if gone
                else self.json({'detail': {'error': 'group_not_found'}}, 404)
            )
        return None

    def special_partners(self, route: Any, path: str) -> httpx.Response | None:
        if not route.path.endswith('/partners') and not route.path.endswith(
            '/partners/{partner_id}'
        ):
            return None
        if '/shared/' in route.path:
            return None
        if route.method == 'GET' and route.path.endswith('/partners'):
            held = ['partner-1'] + ([self.stranger_partner] if self.stranger_partner else [])
            return self.json({'partners': [{'partner_id': p} for p in held]})
        if route.method == 'POST':
            if self.stranger_partner:
                return self.json(
                    {'detail': {'error': 'name_conflict', 'reason': 'partner_exists'}}, 409
                )
            self.stranger_partner = new('partner')
            return self.json({'partner_id': self.stranger_partner}, 201)
        if route.method == 'DELETE':
            gone = path.rsplit('/', 1)[-1]
            if gone == self.stranger_partner:
                self.stranger_partner = None
            return httpx.Response(204)
        return None

    def special(self, route: Any, path: str, request: httpx.Request) -> httpx.Response | None:
        partnered = self.special_partners(route, path)
        if partnered is not None:
            return partnered
        grouped = self.special_groups(route, path)
        if grouped is not None:
            return grouped
        ids = next((v for k, v in self.serves.items() if k in path), self.shared)
        if route.method == 'GET' and path.endswith('/photos'):
            rows = sorted(
                ids
                | (
                    {next(iter(self.hidden))}
                    if 'leak_hidden' in self.defects and self.hidden
                    else set()
                )
            )
            return self.json(
                {
                    'photos': [{'image_id': i, 'thumbnail_url': f'/t/{i}'} for i in rows],
                    'next_cursor': None,
                },
                headers=self.share_headers(),
            )
        if route.method == 'GET' and re.search(
            r'/photos/[^/]+/(thumbnail|preview|full|download)$', path
        ):
            return httpx.Response(
                200,
                content=b'jpeg',
                headers={**self.share_headers(), 'cache-control': 'private, max-age=600'},
            )
        if route.method == 'POST' and path.endswith('/activity'):
            text = json.loads(request.content)['body']
            if len(text) > COMMENT_LIMIT:
                return self.json({'detail': {'error': 'comment_too_long'}}, 422)
            if any(char in BIDI_CONTROLS for char in text):
                return self.json({'detail': {'error': 'share_comment_refused'}}, 422)
            return self.json(
                {'body': html.escape(text) if 'escape_comments' in self.defects else text}, 201
            )
        return self.special_zip(route, path) or self.special_password(route, path, request)

    def special_zip(self, route: Any, path: str) -> httpx.Response | None:
        if route.method == 'POST' and path.endswith('/zip'):
            return self.json({'export_id': 'exp-1'}, headers=self.share_headers())
        if route.method == 'GET' and path.endswith('/zip/exp-1'):
            return self.json({'state': 'completed'}, headers=self.share_headers())
        if route.method == 'GET' and path.endswith('/zip/exp-1/file'):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w') as z:
                for name, blob in self.zip_entries.items():
                    z.writestr(name, blob)
                z.writestr('manifest.json', '{"photos": 1}')
            return httpx.Response(200, content=buf.getvalue(), headers=self.share_headers())
        return None

    def special_password(
        self, route: Any, path: str, request: httpx.Request
    ) -> httpx.Response | None:
        if route.method == 'POST' and path.endswith('/password'):
            lid = path.split('/')[-2]
            if json.loads(request.content or b'{}').get('password') != 'pw':
                return self.json(
                    {'detail': {'error': 'password_wrong'}}, 401, headers=self.share_headers()
                )
            return self.json(
                {'link_id': lid},
                headers={'set-cookie': f'__Host-op_link_{lid}=ls-{lid}; Path=/; Secure'},
            )
        return None

    def share_headers(self) -> dict[str, str]:
        h = {
            'referrer-policy': 'no-referrer',
            'x-robots-tag': 'noindex, nofollow, noarchive',
            'cache-control': 'no-store',
        }
        if 'no_referrer' in self.defects:
            del h['referrer-policy']
        return h

    def page(self, path: str) -> httpx.Response:
        if path == '/robots.txt':
            return httpx.Response(200, text='User-agent: *\nDisallow: /s/\n')
        return httpx.Response(
            200,
            text='<html></html>',
            headers={
                **self.share_headers(),
                'content-security-policy': "default-src 'self'; img-src 'self' data:",
            },
        )

    def refusal(self, route: Any, kind: str, expect: Any) -> httpx.Response | None:
        statuses = sorted(expect.statuses)
        if (
            'viewer_writes' in self.defects
            and kind == 'viewer'
            and route.method != 'GET'
            and route.cls == 'shared'
        ):
            return self.json({}, 200)
        if not statuses:
            return self.json({'detail': {'error': sorted(expect.codes_403)[0]}}, 403)
        if (
            statuses[0] == 404
            and '403_for_outsider' in self.defects
            and route.cls == 'member'
            and kind == 'no_share'
        ):
            return self.json({'detail': {'error': 'forbidden'}}, 403)
        if statuses[0] == 404:
            return httpx.Response(
                404, json={'detail': {'error': 'share_not_found'}}, headers=self.share_headers()
            )
        if statuses[0] == 401:
            return self.json({'detail': {'error': 'not_signed_in'}}, 401)
        return None

    def answer(
        self, route: Any, kind: str, expect: Any, path: str, request: httpx.Request
    ) -> httpx.Response:
        refused = self.refusal(route, kind, expect)
        if refused is not None:
            return refused
        photo = re.search(r'/photos/([^/]+)', path)
        if photo and photo.group(1) in self.hidden and 'leak_hidden' not in self.defects:
            return httpx.Response(404, json={'detail': {'error': 'share_not_found'}})
        served = next((v for k, v in self.serves.items() if k in path), None)
        if photo and served is not None and photo.group(1) not in served:
            return httpx.Response(
                404, json={'detail': {'error': 'share_not_found'}}, headers=self.share_headers()
            )
        if route.method == 'DELETE' and path.endswith((*self.link_sets, 'link-new')):
            self.revoked.add(path.rsplit('/', 1)[-1])
        special = self.special(route, path, request)
        if special is not None:
            return special
        tail = next((v for k, v in CREATED.items() if path.endswith(k)), {})
        return self.json(
            {**tail}, 201 if route.method == 'POST' and tail else 200, headers=self.share_headers()
        )
