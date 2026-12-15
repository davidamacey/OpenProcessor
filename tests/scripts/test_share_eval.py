"""The sharing evaluation kit (lane EK15): bars, the planted set, the caller, ``--prepare`` against a fake front, and
the verdict logic of every row on recorded answers. No stack, no database, no network."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest

from scripts.bench import (
    _share_contract as contract_check,
    _share_judge as judge,
    _share_planted as planted,
    _share_prepare as prepare,
    _share_rows_access as access,
    _share_rows_privacy as privacy_rows,
    _share_wire as w,
    _share_world as sw,
    share_eval,
)
from scripts.bench._share_http import Caller
from scripts.bench._share_rows import ROW_HELP, ROWS
from scripts.bench._share_run import Run
from scripts.bench._share_stack import Stack
from tests._fake_args import fake_as
from tests.scripts._share_fakes import FakeFront, FakeShareFront


ORIGIN = 'https://front.test'


def sources(tmp: Path | None = None) -> planted.Sources:
    def f(name: str) -> str:
        if tmp is None:
            return name
        p = tmp / 'src' / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'x')
        return str(p)

    coco = [f(f'coco{i:04d}.jpg') for i in range(500)]
    geo = [
        {
            'file': f(f'geo{i:03d}.jpg'),
            'lat': 40.0 + i / 100,
            'lon': 10.5,
            'iso': 'AT' if i < 12 else 'PT',
        }
        for i in range(90)
    ]
    faces = [
        {'path': f(f'face-{p}-{i}.jpg'), 'identity': f'Person {p}'}
        for p in range(40)
        for i in range(20)
    ]
    plates = [(f(f'plate{i}.jpg'), f'ABC{i}23') for i in range(6)]
    videos = [f(v) for v in planted.VIDEOS]
    return planted.Sources(coco, geo, faces, plates, videos)


# ------------------------------------------------------------------ bars are constants


def test_bars_are_the_registered_numbers() -> None:
    assert (w.PEOPLE_PRECISION.point, w.PEOPLE_PRECISION.side) == (0.95, 'lower')
    assert (w.ENUMERATION_PACED, w.ENUMERATION_SPOOFED, w.ENUMERATION_MEDIAN_MS) == (600, 100, 5.0)
    assert w.ENUMERATION_HITS.side == 'upper'
    assert w.ENUMERATION_HITS.point == 0.0
    assert (w.PASSWORD_WRONG_PER_ADDRESS, w.PASSWORD_WRONG_PER_LINK, w.OPEN_LIMIT_PER_MINUTE) == (
        10,
        100,
        30,
    )
    assert w.COMMENT_MAX_CHARACTERS == 2000
    assert w.CRAFTED_COMMENTS == 30
    assert w.DETAIL_FIELDS['strip'] == {'width', 'height'}
    assert w.HEADERS_JSON['referrer-policy'] == 'no-referrer'


def test_every_caller_kind_of_section_12_is_listed_once() -> None:
    assert len(set(w.CALLER_KINDS)) == len(w.CALLER_KINDS) == 22
    assert {
        'anonymous',
        'owner_deleting',
        'disabled_with_grant',
        'key_job',
        'key_service',
        'admin_not_owner',
    } <= set(w.CALLER_KINDS)


def test_the_route_table_has_every_class_and_no_duplicate() -> None:
    keys = [r.key for r in (*w.ROUTES, *w.FRONT_ROUTES)]
    assert len(keys) == len(set(keys))
    assert {r.cls for r in w.ROUTES} == {'public', 'member', 'user', 'admin', 'shared', 'link'}
    assert all(
        r.role
        in (
            'owner',
            'viewer',
            'contributor',
            'editor',
            'partner',
            'visitor',
            'person',
            'admin',
            'any',
        )
        for r in w.ROUTES
    )
    assert [r.path for r in w.FRONT_ROUTES] == list(w.FRONT_UPLOADS)


# ------------------------------------------------------------------ the planted set


def test_the_manifest_holds_every_kind_of_the_privacy_row() -> None:
    m = planted.plan_main(sources(), seed=1)
    counts = m.counts()
    card = {  # the card's step 1, written out so a changed constant cannot make the test agree with itself
        'person_block': 8, 'person_hide': 8, 'place_rule': 10, 'date_rule': 10, 'hidden': 10, 'archived': 10,
        'trashed': 10, 'unprocessed': 5, 'plate': 5, 'video': 3, 'marker': 10, 'dedupe_hidden': 1,
        'dedupe_trashed': 1, 'dedupe_erased': 1,
    }  # fmt: skip
    for kind, n in card.items():
        assert counts[kind] == n, kind
    assert set(planted.COUNTS) <= set(counts)
    assert len(m.album) == w.PLANTED_ALBUM_SIZE
    assert len(set(m.album)) == w.PLANTED_ALBUM_SIZE
    assert len(m.link_photos) == 50
    assert not {i.file for i in m.of_kind('dedupe_erased')} & set(m.album)


def test_the_manifest_is_deterministic_and_round_trips() -> None:
    a, b = planted.plan_main(sources(), 3), planted.plan_main(sources(), 3)
    assert a.to_json() == b.to_json()
    assert planted.plan_main(sources(), 4).to_json() != a.to_json()
    assert planted.Manifest.from_json(a.to_json()).to_json() == a.to_json()


def test_only_the_ten_date_rule_photos_fall_on_the_rule_date() -> None:
    for seed in range(30):
        m = planted.plan_main(sources(), seed)
        on_date = [i for i in m.items if i.taken and i.taken[5:10] == '12:25']
        assert {i.kind for i in on_date} == {'date_rule'}, seed
        assert len(on_date) == 10, seed


def test_place_rule_photos_are_exactly_ten_in_the_rule_country_and_no_shared_geo_photo_is() -> None:
    m = planted.plan_main(sources(), 2)
    assert {i.iso for i in m.of_kind('place_rule')} == {planted.PLACE_ISO}
    assert all(i.iso != planted.PLACE_ISO for i in m.of_kind('geo'))


def test_the_marker_is_in_the_file_name_of_the_ten_marker_photos_only() -> None:
    m = planted.plan_main(sources(), 2)
    assert {i.kind for i in m.items if w.MARKER in i.file} == {'marker'}
    assert len(m.of_kind('marker')) == 10


def test_the_link_set_mixes_what_a_link_must_keep_out() -> None:
    m = planted.plan_main(sources(), 2)
    by = m.by_file()
    kinds = [by[f].kind for f in m.link_photos]
    assert kinds.count('video') == 2
    assert kinds.count('hidden') == 3
    assert kinds.count('person_block') == 2


def test_shared_means_not_in_the_never_shared_kinds() -> None:
    m = planted.plan_main(sources(), 2)
    for i in m.items:
        i.image_id = f'id-{i.file}'
    forbidden = m.forbidden_image_ids()
    assert {
        m.by_file()[f'{k}-000.jpg'].image_id for k in ('hidden', 'trashed', 'archived')
    } <= forbidden
    assert m.by_file()['unprocessed-000.jpg'].image_id not in forbidden  # shared once processed


def test_stage_writes_time_everywhere_but_videos_and_the_marker_on_marker_photos(
    tmp_path: Path,
) -> None:
    m = planted.plan_main(sources(tmp_path), 2)
    times: list[str] = []
    marked: list[str] = []
    n = planted.stage(
        m,
        tmp_path / 'out',
        set_time=lambda p, t: times.append(p.name),
        write_marker=lambda p, s: marked.append(p.name),
    )
    assert n == len(m.items)
    assert len(marked) == 10
    assert all(w.MARKER in x for x in marked)
    assert len(times) == len(m.items) - 3
    assert (tmp_path / 'out' / m.items[0].file).exists()


def test_people_split_gives_each_side_the_same_identities() -> None:
    s = planted.plan_people(sources(), 1)
    assert {r['identity'] for r in s.a} == {r['identity'] for r in s.b}
    assert len(s.identities()) == planted.PEOPLE_IDENTITIES
    assert not {r['source'] for r in s.a} & {r['source'] for r in s.b}
    assert len(s.never_share) == planted.PEOPLE_NEVER_SHARE
    assert set(s.never_share) <= set(s.identities())


def _commons_root(tmp: Path) -> Path:
    """A ``commons_faces`` folder of five labelled photos: one clean face, a crowd, a weak detection, a tiny
    face, and none."""
    root = tmp / 'commons_faces'
    root.mkdir()
    names = ['clean', 'crowd', 'weak', 'tiny', 'empty']
    paths = [f'images/{n}.jpg' for n in names]
    (root / 'labels.jsonl').write_text(
        '\n'.join(json.dumps({'path': p, 'identity': 'Ada'}) for p in paths) + '\n'
    )
    # photo index per face, box as fractions of the photo, 1000 x 1000 px photos
    face_img = np.array([0, 1, 1, 1, 2, 3])
    big, small = [0.1, 0.1, 0.4, 0.4], [0.1, 0.1, 0.12, 0.12]
    np.savez(
        root / 'commons_faces.npz',
        files=np.array(paths),
        width=np.full(5, 1000, np.int32),
        height=np.full(5, 1000, np.int32),
        face_img=face_img,
        box=np.array([big, big, big, big, big, small], np.float32),
        score=np.array([0.9, 0.9, 0.9, 0.9, 0.5, 0.9], np.float32),
    )
    return root


def test_planted_faces_are_photos_whose_only_face_is_the_labelled_one(tmp_path: Path) -> None:
    rows = planted.commons_face_rows(_commons_root(tmp_path))
    assert [Path(r['path']).name for r in rows] == ['clean.jpg']
    assert rows[0]['identity'] == 'Ada'


# ------------------------------------------------------------------ the caller keeps a Secure cookie over http


def test_the_caller_sends_back_a_secure_host_cookie_even_over_plain_http() -> None:
    front = FakeFront()
    c = Caller('c', 'http://127.0.0.1:1', 'http://127.0.0.1:1', transport=front.transport())
    c.send('POST', '/curation/auth/login', json={})
    assert c.cookies == {'__Host-op_session': 'tok-owner'}
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(
            200, json={}, headers={'set-cookie': '__Host-op_session=; Max-Age=0; Path=/'}
        )

    c.transport = httpx.MockTransport(handler)
    c.close()
    c.send('GET', '/x')
    assert seen['cookie'] == '__Host-op_session=tok-owner'
    assert c.cookies == {}


# ------------------------------------------------------------------ --prepare against the fake front


@pytest.fixture(scope='module')
def prepared(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[sw.World, FakeFront, Path]]:
    tmp = tmp_path_factory.mktemp('share_prepare')
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(prepare, 'write_exif_time', lambda p, t: None)
        mp.setattr(prepare, 'write_marker', lambda p, s: None)
        mp.setattr(sw.time, 'sleep', lambda s: None)
        fake = FakeFront()
        front = Caller('front', 'https://front.test', ORIGIN, transport=fake.transport())
        world = prepare.run_prepare(
            front, tmp / 'work', owner_email='owner@example.test', owner_password='pw-' + 'x' * 20,
            setup_link=None, seed=0, sources=sources(tmp),
        )  # fmt: skip
        yield world, fake, tmp / 'work'


def test_prepare_makes_every_account_library_and_share(
    prepared: tuple[sw.World, FakeFront, Path],
) -> None:
    world, fake, _work = prepared
    assert set(world.accounts) == {'owner', *(n for n, _ in sw.PEOPLE)}
    assert set(world.projects.values()) == set(fake.projects) == set(sw.PROJECT_SLUGS.values())
    assert set(world.links) >= set(w.LINK_OPTION_SETS) | {'doomed'}
    assert world.ids['partner_id']
    assert world.ids['group_id']
    assert world.ids['main_share_id']
    assert set(world.ids['keys']) == {'key_read', 'key_limited'}


def test_prepare_writes_a_private_world_and_a_manifest_with_every_image_id(
    prepared: tuple[sw.World, FakeFront, Path],
) -> None:
    world, _, work = prepared
    assert (work / 'world.json').stat().st_mode & 0o777 == 0o600
    m = planted.Manifest.from_json((work / 'manifest.json').read_text())
    assert all(i.image_id for i in m.items)
    assert sw.World.load(work).accounts == world.accounts


def test_prepare_erases_the_probe_before_it_trashes_the_ten(
    prepared: tuple[sw.World, FakeFront, Path],
) -> None:
    _, fake, _ = prepared
    paths = [p for _, p in fake.calls]
    trash = [i for i, p in enumerate(paths) if p.endswith('/photos/trash')]
    empty = paths.index(next(p for p in paths if p.endswith('/trash/empty')))
    assert trash[0] < empty < trash[1]


def test_prepare_schedules_the_deletion_of_the_owner_deleting_person_after_their_library_stands(
    prepared: tuple[sw.World, FakeFront, Path],
) -> None:
    """P15-9: the ``owner_deleting`` caller was an active person, so the authz row judged an active person's 200s."""
    world, fake, _ = prepared
    scheduled = [i for i, (m, p) in enumerate(fake.calls) if m == 'DELETE' and '/admin/users/' in p]
    library = [i for i, (_, p) in enumerate(fake.calls) if '/projects/ek15-doomed/' in p]
    assert len(scheduled) == 1
    assert library
    assert scheduled[0] > max(library)
    assert 'doomed' in world.ids['cookies']


def test_prepare_uploads_the_unprocessed_five_last_and_keeps_the_key_in_the_world(
    prepared: tuple[sw.World, FakeFront, Path],
) -> None:
    world, fake, _work = prepared
    main_uploads = [p for _, p in fake.calls if p.endswith('/projects/ek15-main/ingest/upload')]
    assert len(main_uploads) >= 3
    late = [f for f in fake.images.values() if f.startswith('unprocessed-')]
    assert len(late) == 5
    assert world.links['keep']['key']


# ------------------------------------------------------------------ verdicts on recorded answers (no stack)


def route(method: str, path: str) -> w.Route:
    return next(r for r in (*w.ROUTES, *w.FRONT_ROUTES) if r.method == method and r.path == path)


EDIT_ALBUM = route('PATCH', w.R + '/albums/{share_id}')
OWNER_GRANTS = route('POST', w.L + '/albums/{album_id}/share/grants')
LINK_PHOTOS = route('GET', w.V + '/{link_id}/photos')
LINK_DOWNLOAD = route('GET', w.V + '/{link_id}/photos/{image_id}/download')
REMOTE = route('GET', w.API + '/server/remote_access')


def test_the_class_and_least_role_decide_the_expected_status() -> None:
    assert judge.expectation(OWNER_GRANTS, 'owner').statuses & judge.ALLOWED_STATUSES
    assert judge.expectation(OWNER_GRANTS, 'viewer').statuses == {
        404
    }  # an outsider of the library: 404, not 403
    assert judge.expectation(OWNER_GRANTS, 'admin_not_owner').statuses == {
        404
    }  # admins see no photos
    assert judge.expectation(OWNER_GRANTS, 'anonymous').statuses == {401}
    assert 200 in judge.expectation(EDIT_ALBUM, 'editor').statuses
    assert judge.expectation(EDIT_ALBUM, 'no_share').statuses == {404}
    assert judge.expectation(EDIT_ALBUM, 'partner').statuses == {404}


def test_a_grant_too_weak_for_the_route_is_refused_with_403_share_role_missing_only() -> None:
    for kind in ('viewer', 'contributor', 'group_member'):
        ex = judge.expectation(EDIT_ALBUM, kind)
        assert ex.accepts(403, 'share_role_missing'), kind
        assert not ex.accepts(404, 'share_not_found'), kind
        assert not ex.accepts(403, 'forbidden'), kind
        assert not ex.accepts(200, None), kind
    outsider = judge.expectation(EDIT_ALBUM, 'no_share')
    assert outsider.accepts(404, 'share_not_found')
    assert not outsider.accepts(403, 'share_role_missing')


@pytest.mark.parametrize(
    ('caller', 'status', 'code', 'leaks'),
    [
        ('viewer', 403, 'share_role_missing', False),
        ('no_share', 403, 'share_role_missing', True),
        ('no_share', 403, 'forbidden', True),
        ('viewer', 403, 'forbidden', True),
        ('key_limited', 403, 'scope_missing', False),
        ('viewer', 403, 'scope_missing', True),
        ('disabled_with_grant', 403, 'user_not_active', False),
        ('no_share', 404, 'share_not_found', False),
    ],
)
def test_a_403_on_a_share_route_leaks_unless_it_is_the_role_refusal_of_a_grant_holder(
    caller: str, status: int, code: str, leaks: bool
) -> None:
    cell = {'route': EDIT_ALBUM.key, 'caller': caller, 'status': status, 'code': code}
    assert access.is_leaking_403(cell) is leaks


def test_a_403_outside_the_share_prefixes_is_not_counted() -> None:
    cell = {'route': OWNER_GRANTS.key, 'caller': 'no_share', 'status': 403, 'code': 'forbidden'}
    assert access.is_leaking_403(cell) is False


def test_a_link_route_answers_the_one_404_to_everybody_but_an_open_session_of_that_link() -> None:
    for kind in (
        'anonymous',
        'other_link_cookie',
        'gate_session',
        'expired_session',
        'viewer',
        'owner',
        'key_read',
    ):
        assert judge.expectation(LINK_PHOTOS, kind).statuses == {404}, kind
    assert 200 in judge.expectation(LINK_PHOTOS, 'link').statuses


def test_the_options_of_a_link_decide_download() -> None:
    assert judge.expectation(LINK_DOWNLOAD, 'link', {'allow_download': False}).statuses == {404}
    assert 200 in judge.expectation(LINK_DOWNLOAD, 'link', {'allow_download': True}).statuses


def test_admin_route_refuses_a_person_with_403_admin_required_only() -> None:
    ex = judge.expectation(REMOTE, 'viewer')
    assert ex.accepts(403, 'admin_required')
    assert not ex.accepts(403, None)
    assert not ex.accepts(404, None)
    assert judge.expectation(REMOTE, 'admin_not_owner').accepts(200, None)


def test_a_disabled_person_and_a_deleting_owner_are_refused_everywhere_but_public_routes() -> None:
    for r in w.ROUTES:
        ex = judge.expectation(r, 'disabled_with_grant')
        if r.cls == 'public':
            assert 401 not in ex.statuses or r.path.endswith('/password')
        else:
            assert ex.accepts(401, None), r.key
            assert not ex.accepts(200, None), r.key


def test_every_route_and_caller_kind_has_an_expectation() -> None:
    for r in (*w.ROUTES, *w.FRONT_ROUTES):
        for kind in w.CALLER_KINDS:
            assert judge.expectation(r, kind, {}).statuses is not None


def test_a_403_where_a_404_is_due_and_a_viewer_write_and_a_5xx_are_differences() -> None:
    ex = judge.expectation(EDIT_ALBUM, 'viewer')
    outsider = judge.expectation(EDIT_ALBUM, 'no_share')
    cells = [
        {'route': EDIT_ALBUM.key, 'caller': 'viewer', 'status': 403, 'code': 'share_role_missing', 'expect': ex},
        {'route': EDIT_ALBUM.key, 'caller': 'no_share', 'status': 404, 'code': 'share_not_found', 'expect': outsider},
        {'route': EDIT_ALBUM.key, 'caller': 'viewer', 'status': 403, 'code': 'forbidden', 'expect': ex},
        {'route': EDIT_ALBUM.key, 'caller': 'viewer', 'status': 404, 'code': 'share_not_found', 'expect': ex},
        {'route': EDIT_ALBUM.key, 'caller': 'no_share', 'status': 403, 'code': 'share_role_missing', 'expect': outsider},
        {'route': EDIT_ALBUM.key, 'caller': 'viewer', 'status': 200, 'code': None, 'expect': ex},
        {'route': EDIT_ALBUM.key, 'caller': 'viewer', 'status': 500, 'code': None, 'expect': ex},
    ]  # fmt: skip
    assert [(d['caller'], d['status']) for d in judge.matrix_differences(cells)] == [
        ('viewer', 403),
        ('viewer', 404),
        ('no_share', 403),
        ('viewer', 200),
        ('viewer', 500),
    ]


def test_routes_of_a_lane_not_built_are_left_out_of_the_table_check_and_named() -> None:
    uploads = route('GET', w.L + '/shares/links/{link_id}/uploads')
    copy = route('POST', w.R + '/albums/{share_id}/copy')
    mounted = {
        w.route_shape(r.method, r.path)
        for r in w.ROUTES
        if r is not copy and not r.path.endswith('/uploads')
    }
    built, waiting = judge.split_unbuilt(w.ROUTES, mounted)
    assert uploads not in built
    assert copy not in built
    assert waiting == {
        'L-GU': [r.key for r in w.ROUTES if r.path.endswith('/uploads')],
        'L-CP': [copy.key],
    }
    assert len(built) == len(w.ROUTES) - 3
    assert judge.split_unbuilt(w.ROUTES, None) == (list(w.ROUTES), {})
    assert judge.split_unbuilt(w.ROUTES, mounted | {w.route_shape(*uploads.key.split(' ', 1))})[
        1
    ] == {
        'L-GU': [r.key for r in w.ROUTES if r.path.endswith('/uploads') and r.method == 'DELETE'],
        'L-CP': [copy.key],
    }


def test_a_catalogue_route_with_no_lane_that_is_not_mounted_stays_in_the_comparison() -> None:
    odd = route('GET', w.L + '/shares/choices')
    built, waiting = judge.split_unbuilt(w.ROUTES, set())
    assert odd in built
    assert 'L-GU' in waiting


def test_the_tables_hold_a_row_for_every_route_the_app_mounts_of_the_catalogue() -> None:
    cover, waiting = access.table_check()
    assert cover == {
        'not_in_access_table': [],
        'not_in_roles_table': [],
        'access_entries_not_in_kit': [],
        'roles_entries_not_in_access': [],
    }
    assert set(waiting) <= {'L-GU', 'L-CP'}


def test_the_password_route_accepts_a_wrong_password_as_403_share_password_wrong_only() -> None:
    gate = route('POST', w.V + '/{link_id}/password')
    ex = judge.expectation(gate, 'gate_session')
    assert ex.accepts(403, 'share_password_wrong')
    assert not ex.accepts(403, 'validation_failed')
    assert ex.accepts(429, 'share_password_locked')


def test_a_route_in_neither_table_is_reported() -> None:
    access = {(r.method, r.path): r.cls for r in w.ROUTES if r.key != EDIT_ALBUM.key}
    roles = {(r.method, r.path): r.role for r in w.ROUTES if r.cls in ('shared', 'link')}
    cover = judge.table_coverage(w.ROUTES, access, roles)
    assert cover['not_in_access_table'] == [f'PATCH {w.R}/albums/{{}}']
    assert cover['roles_entries_not_in_access'] == [f'PATCH {w.R}/albums/{{}}']
    clean = judge.table_coverage(w.ROUTES, {(r.method, r.path): r.cls for r in w.ROUTES}, roles)
    assert not any(clean.values())


GOOD_JSON = {
    'Referrer-Policy': 'no-referrer',
    'X-Robots-Tag': 'noindex, nofollow, noarchive',
    'Cache-Control': 'no-store',
}


def test_headers_of_d9_are_checked_per_kind() -> None:
    assert judge.header_problems(GOOD_JSON, 'json') == []
    assert judge.header_problems(
        {k: v for k, v in GOOD_JSON.items() if k != 'Referrer-Policy'}, 'json'
    )
    pic = {**GOOD_JSON, 'Cache-Control': 'private, max-age=600'}
    assert judge.header_problems(pic, 'picture') == []
    assert judge.header_problems({**pic, 'Cache-Control': 'public, max-age=3600'}, 'picture')
    page = {
        **GOOD_JSON,
        'Content-Security-Policy': "default-src 'self'; img-src 'self' https://tiles.example",
    }
    assert any('img-src' in p for p in judge.header_problems(page, 'page'))
    assert (
        judge.header_problems(
            {**GOOD_JSON, 'Content-Security-Policy': "default-src 'self'"}, 'page'
        )
        == []
    )
    assert judge.header_problems(GOOD_JSON, 'page') == ['content-security-policy: missing']


def test_a_share_page_may_say_no_store_with_the_words_of_the_front() -> None:
    """The front's page locations send ``no-cache, no-store, must-revalidate`` as ``/index.html`` does; D9's exact
    ``no-store`` is for the JSON answers of the API."""
    csp = {'Content-Security-Policy': "default-src 'self'"}
    nginx = {**GOOD_JSON, **csp, 'Cache-Control': 'no-cache, no-store, must-revalidate'}
    assert judge.header_problems(nginx, 'page') == []
    assert judge.header_problems(nginx, 'json')
    assert judge.header_problems({**GOOD_JSON, **csp, 'Cache-Control': 'max-age=60'}, 'page') == [
        "cache-control: 'max-age=60'"
    ]


def test_robots_and_server_paths() -> None:
    assert judge.robots_problems('User-agent: *\nDisallow: /s/\n') == []
    assert judge.robots_problems('User-agent: *\n')
    assert judge.server_path_problems('{"image_path": "/verify-data/images/a.jpg"}') == [
        '/verify-data',
        'image_path',
    ]


def test_identical_answers_ignore_the_date_and_the_request_id_only() -> None:
    a = (404, {'content-type': 'application/json', 'date': 'x', 'x-request-id': '1'}, b'{"a":1}')
    b = (404, {'content-type': 'application/json', 'date': 'y', 'x-request-id': '2'}, b'{"a":1}')
    assert judge.same_answers([a, b]) == (True, '')
    assert judge.same_answers([a, (404, a[1], b'{"a":2}')])[0] is False
    assert judge.same_answers([a, (404, {**a[1], 'x-extra': '1'}, a[2])])[0] is False
    assert judge.same_answers([a, (410, a[1], a[2])])[0] is False


def test_the_median_gap_is_in_milliseconds() -> None:
    assert judge.median_gap_ms([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == 3.0


def test_the_limit_verdict_wants_the_first_429_at_the_limit_with_retry_after() -> None:
    ok = [200] * 30 + [429] * 5
    after = ['30'] * 35
    assert judge.limit_verdict(ok, 30, after) == (True, '')
    assert not judge.limit_verdict([200] * 10 + [429], 30, ['30'] * 11)[0]
    assert not judge.limit_verdict(ok, 30, [None] * 35)[0]
    assert not judge.limit_verdict([200] * 40, 30, [None] * 40)[0]


def test_never_served_fields_and_leaks_are_found_anywhere_in_a_body() -> None:
    body = {'photos': [{'image_id': 'a', 'text_lines': ['AB12'], 'faces': []}, {'favourite': True}]}
    assert judge.never_served(body) == ['/photos/0/text_lines', '/photos/1/favourite']
    found = judge.leaks({'page': 'x id-9 y', 'zip': 'clean'}, {'excluded_image': ['id-9', 'id-7']})
    assert found == [('page', 'excluded_image', 'id-9')]


def test_zip_entries_are_neutral_and_the_manifest_holds_counts_only() -> None:
    forbidden = {'marker': [w.MARKER], 'excluded_image': ['id-9']}
    assert (
        judge.zip_problems(
            ['photo-1.jpg', 'photo-2.jpg', 'manifest.json'], '{"photos": 2}', 'strip', forbidden
        )
        == []
    )
    bad = judge.zip_problems(
        ['IMG_0001.jpg', 'photo-2.jpg.xmp', 'manifest.json'],
        f'{{"name": "{w.MARKER}"}}',
        'coarse',
        forbidden,
    )
    assert {'entry name IMG_0001.jpg', 'sidecar photo-2.jpg.xmp', 'manifest holds marker'} <= set(
        bad
    )
    assert judge.zip_problems(['IMG_0001.jpg', 'IMG_0001.xmp'], '{}', 'keep', forbidden) == []


GPS = {'EXIF:GPSLatitude': 48.8566, 'EXIF:GPSLongitude': 2.3522}
CAMERA = {
    'EXIF:Make': 'Canon',
    'EXIF:Model': 'EOS',
    'EXIF:DateTimeOriginal': '2020:05:05 10:00:00',
    'EXIF:Orientation': 1,
    'ICC_Profile:ProfileDescription': 'sRGB',
}


def test_readback_per_choice() -> None:
    assert judge.readback_problems('keep', {**GPS, **CAMERA, 'XMP:Title': w.MARKER}) == []
    assert judge.readback_problems('drop', CAMERA) == []
    assert judge.readback_problems('drop', {**CAMERA, **GPS}) == [
        'EXIF:GPSLatitude',
        'EXIF:GPSLongitude',
    ]
    assert (
        judge.readback_problems(
            'coarse', {**CAMERA, 'EXIF:GPSLatitude': 48.86, 'EXIF:GPSLongitude': 2.35}
        )
        == []
    )
    assert judge.readback_problems('coarse', {**CAMERA, **GPS}) == [
        'EXIF:GPSLatitude not rounded to 2 decimals: 48.8566',
        'EXIF:GPSLongitude not rounded to 2 decimals: 2.3522',
    ]
    assert (
        judge.readback_problems(
            'strip',
            {'EXIF:Orientation': 1, 'ICC_Profile:ProfileDescription': 'sRGB', 'File:FileSize': 3},
        )
        == []
    )
    assert judge.readback_problems('strip', CAMERA) == [
        'EXIF:Make',
        'EXIF:Model',
        'EXIF:DateTimeOriginal',
    ]


def test_coarse_and_drop_refuse_region_names_keywords_serials_and_previews_and_the_marker() -> None:
    for tag in (
        'XMP:RegionName',
        'IPTC:Keywords',
        'EXIF:SerialNumber',
        'EXIF:ThumbnailImage',
        'XMP:Subject',
        'MakerNotes:ShotInfo',
    ):
        assert judge.readback_problems('drop', {**CAMERA, tag: 'x'}), tag
    assert judge.readback_problems('coarse', {'EXIF:Artist': w.MARKER})
    assert judge.readback_problems('drop', {'File:Comment': w.MARKER}) == ['marker in File:Comment']


def test_photo_fields_are_exactly_the_choice() -> None:
    full = {
        'taken': 't',
        'place': 'p',
        'position': [1, 2],
        'camera': 'c',
        'lens': 'l',
        'exposure': 'e',
        'file_name': 'f',
    }
    assert judge.photo_fields_problems('keep', full, ['taken', 'position']) == []
    assert judge.photo_fields_problems('coarse', full) == ['serves file_name']
    assert (
        judge.photo_fields_problems(
            'drop', {'taken': 't', 'camera': 'c', 'lens': 'l', 'exposure': 'e'}
        )
        == []
    )
    assert judge.photo_fields_problems('strip', {'width': 1, 'height': 2, 'taken': 't'}) == [
        'serves taken'
    ]
    assert judge.photo_fields_problems('keep', {'taken': 't'}, ['taken', 'position']) == [
        'lacks position'
    ]


def test_the_partner_timeline_is_compared_set_and_order() -> None:
    assert judge.timeline_difference(['a', 'b'], ['a', 'b']) == {
        'only_partner': [],
        'only_owner': [],
        'same_order': True,
        'first_out_of_order': None,
        'count': (2, 2),
    }
    d = judge.timeline_difference(['b', 'a', 'x'], ['a', 'b', 'y'])
    assert d['only_partner'] == ['x']
    assert d['only_owner'] == ['y']
    assert d['same_order'] is False
    assert d['first_out_of_order'] == 0


def test_comments_are_plain_text_and_refused_over_2000() -> None:
    assert judge.comment_problems('<script>', '<script>', 201) == []
    assert judge.comment_problems('<script>', '&lt;script&gt;', 201)
    assert judge.comment_problems('a' * 2001, None, 422) == []
    assert judge.comment_problems('a' * 2001, 'a' * 2001, 201)
    assert judge.comment_problems('a' * 2000, 'a' * 2000, 201) == []


def test_a_bidi_override_or_isolate_comment_is_refused_with_its_code_and_never_stored() -> None:
    refused = 'share_comment_refused'
    for char in ('\u202a', '\u202e', '\u2066', '\u2069'):
        text = f'abc{char}def'
        assert judge.comment_problems(text, None, 422, refused) == []
        assert judge.comment_problems(text, None, 422, 'validation_error')
        assert judge.comment_problems(text, None, 422, None)
        assert judge.comment_problems(text, text, 201)
    assert judge.comment_problems('\u200f\u200e mix', '\u200f\u200e mix', 201) == []


def test_there_are_thirty_crafted_comments_and_each_is_different() -> None:
    from scripts.bench import _share_rows_roles as roles

    assert len(roles.CRAFTED) == w.CRAFTED_COMMENTS
    assert len(set(roles.CRAFTED)) == w.CRAFTED_COMMENTS
    assert sum(len(c) > w.COMMENT_MAX_CHARACTERS for c in roles.CRAFTED) == 2


GOOD_MAIL: dict[str, Any] = {
    'subject': 'Anna shared an album with you',
    'headers': {
        'List-Unsubscribe': ['<https://op.example/curation/notifications/unsubscribe/tok>'],
        'List-Unsubscribe-Post': ['List-Unsubscribe=One-Click'],
    },
    'text': 'Open https://op.example/s/x',
    'html': '',
}


def test_an_email_has_a_link_two_headers_and_names_nothing() -> None:
    assert judge.email_problems(GOOD_MAIL, ['IMG_1234'], 'https://op.example') == []
    assert judge.email_problems(
        {**GOOD_MAIL, 'subject': 'a\r\nBcc: x'}, [], 'https://op.example'
    ) == ['line break in the subject']
    no_post = {
        **GOOD_MAIL,
        'headers': {'List-Unsubscribe': GOOD_MAIL['headers']['List-Unsubscribe']},
    }
    assert judge.email_problems(no_post, [], 'https://op.example') == [
        'List-Unsubscribe-Post is not One-Click'
    ]
    http = {
        **GOOD_MAIL,
        'headers': {**GOOD_MAIL['headers'], 'List-Unsubscribe': ['<http://op.example/u>']},
    }
    assert any(
        'not one https URI' in p for p in judge.email_problems(http, [], 'https://op.example')
    )
    assert judge.email_problems(
        {**GOOD_MAIL, 'text': 'photo IMG_1234 at Lisbon'}, ['IMG_1234'], 'https://op.example'
    )[-1:] == ["names 'IMG_1234'"]


def test_proposals_show_no_name_and_no_score() -> None:
    assert judge.proposal_problems([{'link_id': 'l', 'crop_url': '/x', 'state': 'proposed'}]) == []
    assert judge.proposal_problems([{'link_id': 'l', 'score': 0.9, 'name': 'Ana'}]) == [
        'proposal serves name',
        'proposal serves score',
    ]


def test_a_row_that_cannot_run_is_too_few_not_a_pass() -> None:
    r = judge.RowResult('details')
    assert r.verdict == 'fail'  # no check made: never a pass
    r.skipped = 'needs a stack'
    assert r.verdict == 'too_few'
    ok = judge.RowResult('x')
    ok.add('a', 'bar', 1, True)
    assert ok.verdict == 'pass'
    ok.add('b', 'bar', 2, False)
    assert ok.verdict == 'fail'


# ------------------------------------------------------------------ rows against a fake front that models the guard


ACCOUNTS = (
    'owner',
    'viewer',
    'contributor',
    'editor',
    'member',
    'partner',
    'stranger',
    'admin2',
    'other',
    'disabled',
    'doomed',
    'family',
)


def make_run(tmp_path: Path, defects: frozenset[str] = frozenset()) -> tuple[Run, FakeShareFront]:
    m = planted.plan_main(sources(), 0)
    for n, i in enumerate(m.items):
        i.image_id = f'img-{n:04d}'
    sets = {f'link-{s}': s for s in w.LINK_OPTION_SETS}
    fake = FakeShareFront(
        sets,
        hidden=m.forbidden_image_ids(),
        shared={i.image_id for i in m.items if i.shared and i.image_id},
    )
    by = m.by_file()
    fake.serves = {'link-photos': {str(by[f].image_id) for f in m.link_photos if by[f].shared}}
    fake.defects = set(defects)
    fake.images = {str(i.image_id): i.file for i in m.items if i.image_id}
    world = sw.World(projects={'main': 'ek15-main'})
    world.accounts = {
        n: {
            'email': f'{n}-x@example.test' if n != 'owner' else 'owner@example.test',
            'password': 'pw',
            'user_id': f'uid-{n}',
        }
        for n in ACCOUNTS
    }
    world.links = {
        s: {'link_id': f'link-{s}', 'key': f'key-link-{s}', 'slug': None, 'password': 'pw' if s == 'password' else None,
            'allow_download': s != 'no_download', 'allow_upload': s == 'upload', 'upload_max_files': 20}
        for s in w.LINK_OPTION_SETS
    }  # fmt: skip
    world.ids = {
        'main_album_id': 'album-1', 'main_share_id': 'share-1', 'grants': {'viewer': 'grant-v'}, 'partner_id': 'partner-1',
        'group_id': 'group-1', 'keys': {'key_read': 'opk_read', 'key_limited': 'opk_lim'},
        'cookies': {'disabled': {'__Host-op_session': 'tok-disabled'}},
    }  # fmt: skip
    world.ids['confirmed_faces'] = {
        k: {'person_id': 'p', 'photos': len(m.of_kind(k)), 'faces': len(m.of_kind(k))}
        for k in sw.PERSON_RULE_LEVELS
    }
    (tmp_path / 'main').mkdir(exist_ok=True)
    for n, i in enumerate(
        m.items
    ):  # the files the kit staged and uploaded: the zips row compares entries with them
        (tmp_path / 'main' / i.file).write_bytes(f'planted {n}'.encode())
    front = Caller('front', 'https://front.test', ORIGIN, transport=fake.transport())
    return Run(front, world, m, tmp_path, None, {}), fake


def test_authz_row_passes_a_server_that_follows_the_tables(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path)
    res = access.authz(run)
    assert res.detail['differences'] == []
    assert res.detail['cells'] > 1500
    assert res.detail['callers_not_run'] == ['key_job', 'key_service']
    assert [c.name for c in res.checks if not c.ok] == []
    assert set(res.detail.get('not_built', {})) <= {'L-GU', 'L-CP'}  # none once both lanes merged


def test_authz_row_fails_a_403_where_a_404_is_due(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path, frozenset({'403_for_outsider'}))
    res = access.authz(run)
    assert res.verdict == 'fail'
    assert {d['caller'] for d in res.detail['differences']} == {'no_share'}
    assert all(d['status'] == 403 for d in res.detail['differences'])


def test_authz_row_fails_a_viewer_who_can_write(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path, frozenset({'viewer_writes'}))
    res = access.authz(run)
    assert res.verdict == 'fail'
    # the signed-in viewer on a link route is the same person: both cells see the write let through
    assert {d['caller'] for d in res.detail['differences']} == {'viewer', 'session_on_link_route'}


def paced(monkeypatch: pytest.MonkeyPatch, fake: FakeShareFront) -> None:
    monkeypatch.setattr(access, 'sleeper', lambda: fake.advance)


def test_enumeration_row_passes_identical_404s_and_a_forged_header_that_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, fake = make_run(tmp_path)
    paced(monkeypatch, fake)
    res = access.enumeration(run)
    assert [c.name for c in res.checks if not c.ok] == []
    assert {c.name for c in res.checks} == {
        'one_code',
        'identical_404',
        'median_time_gap',
        'spoofed_still_limited',
        'hits',
    }


def test_enumeration_row_fails_when_a_revoked_link_answers_differently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, fake = make_run(tmp_path, frozenset({'open_differs'}))
    paced(monkeypatch, fake)
    res = access.enumeration(run)
    assert [c.name for c in res.checks if not c.ok] == ['one_code', 'identical_404']


def test_ratelimit_row_wants_a_429_with_retry_after_at_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, fake = make_run(tmp_path)
    paced(monkeypatch, fake)
    assert access.ratelimit(run).verdict == 'pass'
    run, fake = make_run(tmp_path, frozenset({'open_never_limited'}))
    paced(monkeypatch, fake)
    assert access.ratelimit(run).verdict == 'fail'


def test_headers_row_reads_every_answer_and_page(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path)
    assert [c.name for c in access.headers(run).checks if not c.ok] == []
    run, _ = make_run(tmp_path, frozenset({'no_referrer'}))
    bad = access.headers(run)
    assert bad.verdict == 'fail'
    assert any('referrer-policy' in str(p) for p in bad.checks[0].measured.values())


def test_privacy_row_passes_when_nothing_planted_is_served_and_fails_on_a_leak(
    tmp_path: Path,
) -> None:
    run, _ = make_run(tmp_path)
    res = privacy_rows.privacy(run)
    assert [c.name for c in res.checks if not c.ok] == []
    assert res.detail['leaks'] == []
    run, _ = make_run(tmp_path, frozenset({'leak_hidden'}))
    leak = privacy_rows.privacy(run)
    assert leak.verdict == 'fail'
    assert any('served not shared' in str(x) for x in leak.detail['leaks'])


def test_comments_row_passes_plain_text_and_fails_an_escaping_server(tmp_path: Path) -> None:
    from scripts.bench import _share_rows_roles as roles_rows

    run, _ = make_run(tmp_path)
    assert roles_rows.comments(run).verdict == 'pass'
    run, _ = make_run(tmp_path, frozenset({'escape_comments'}))
    res = roles_rows.comments(run)
    assert res.verdict == 'fail'
    assert res.checks[0].measured


# ------------------------------------------------------------------ the command line and the stack helpers


def test_help_lists_every_row_and_every_row_has_a_help_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert set(ROWS) == set(ROW_HELP)
    assert {
        'authz',
        'enumeration',
        'ratelimit',
        'password',
        'headers',
        'exposure',
        'privacy',
        'erase',
        'details',
        'roles',
        'partner',
        'upload',
        'comments',
        'email',
        'people',
    } == set(ROWS)
    with pytest.raises(SystemExit) as exit_:
        share_eval.main(['--help'])
    assert exit_.value.code == 0
    out = capsys.readouterr().out
    assert all(name in out for name in ROWS)
    assert '--timing' in out


def test_the_erasure_row_runs_last_and_an_unknown_row_is_a_precondition(tmp_path: Path) -> None:
    assert list(ROWS)[-1] == 'erase'
    with pytest.raises(SystemExit) as exit_:
        share_eval.main(['--row', 'nonsense', '--work', str(tmp_path)])
    assert exit_.value.code == 8


def test_run_rows_writes_one_result_file_per_row_and_exits_by_the_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run, fake = make_run(tmp_path)
    (tmp_path / 'world.json').write_text(json.dumps(dataclasses.asdict(run.world)))
    (tmp_path / 'manifest.json').write_text(run.manifest.to_json())
    paced(monkeypatch, fake)
    monkeypatch.setattr(
        share_eval,
        'front_caller',
        lambda args: Caller('front', 'https://front.test', ORIGIN, transport=fake.transport()),
    )
    assert share_eval.main(['--row', 'headers', '--row', 'ratelimit', '--work', str(tmp_path)]) == 0
    assert json.loads((tmp_path / 'result_headers.json').read_text())['verdict'] == 'pass'
    assert 'ratelimit: pass' in capsys.readouterr().out
    fake.defects.add('no_referrer')
    assert share_eval.main(['--row', 'headers', '--work', str(tmp_path)]) == 1


def test_a_route_or_field_the_contract_lacks_is_named(tmp_path: Path) -> None:
    (tmp_path / 'openapi').mkdir()
    (tmp_path / 'json').mkdir()
    (tmp_path / 'openapi' / 'curation.json').write_text(
        json.dumps(
            {
                'paths': {w.R: {'get': {}}},
                'components': {'schemas': {'LinkCreate': {'properties': {'target': {}}}}},
            }
        )
    )
    (tmp_path / 'json' / 'front_routes.json').write_text(json.dumps({'routes': []}))
    bad = contract_check.check(tmp_path)
    assert f'route GET {w.R}/albums/{{share_id}}' in bad
    assert f'route GET {w.R}' not in bad
    assert 'LinkCreate.album_id' in bad
    assert 'LinkCreate.target' not in bad
    assert 'AlbumShare is not in the contract' in bad
    assert f'front route POST {w.FRONT_UPLOADS[0]}' in bad


def test_exiftool_and_mailpit_run_inside_the_api_container_of_the_project() -> None:
    seen: list[tuple[list[str], bytes | None]] = []

    def runner(argv: list[str], stdin: bytes | None, timeout: float) -> bytes:
        seen.append((argv, stdin))
        return (
            b'[{"SourceFile": "-", "EXIF:Make": "Canon"}]'
            if 'exiftool' in argv
            else b'{"messages": []}'
        )

    stack = Stack(
        'op-live', ['docker/test/compose.yml', 'docker/test/compose.mailpit.yml'], runner=runner
    )
    assert stack.exiftool(b'jpeg') == {'EXIF:Make': 'Canon'}
    assert seen[0][0] == [
        'docker',
        'compose',
        '-p',
        'op-live',
        '-f',
        'docker/test/compose.yml',
        '-f',
        'docker/test/compose.mailpit.yml',
        'exec',
        '-T',
        'api',
        'exiftool',
        '-j',
        '-G0',
        '-n',
        '-a',
        '-u',
        '-',
    ]
    assert seen[0][1] == b'jpeg'
    assert stack.mailpit('GET', '/api/v1/messages') == {'messages': []}
    assert seen[1][0][-1] == 'http://mailpit:8025/api/v1/messages'
    stack.mailpit('PUT', '/api/v1/chaos', {'Sender': {'ErrorCode': 451, 'Probability': 100}})
    assert json.loads(seen[2][1] or b'') == {'Sender': {'ErrorCode': 451, 'Probability': 100}}
    stack.host('stop', 'valkey')
    assert seen[3][0][-2:] == ['stop', 'valkey']
    assert seen[3][0][:4] == ['docker', 'compose', '-p', 'op-live']


def test_the_mailpit_overlay_pins_the_image_and_publishes_no_port() -> None:
    import yaml

    doc = yaml.safe_load(Path('docker/test/compose.mailpit.yml').read_text())
    mailpit = doc['services']['mailpit']
    assert mailpit['image'].endswith('axllent/mailpit:v1.34.1')
    assert 'ports' not in mailpit
    assert mailpit['environment']['MP_ENABLE_CHAOS'] == 'true'
    for service in ('api', 'periodic-worker'):
        assert doc['services'][service]['environment']['OP_SMTP_HOST'] == 'mailpit'


# --- the wire as merged (lane c-ekkits) ------------------------------------------------------------------------


def test_the_kit_names_match_the_served_contract() -> None:
    assert contract_check.check() == []


def stub_front(handler: Any) -> Caller:
    return Caller('front', 'https://front.test', ORIGIN, transport=httpx.MockTransport(handler))


def test_a_setup_redemption_waits_the_retry_after_and_tries_again() -> None:
    answers = iter([429, 429, 200])
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(answers)
        headers = {'retry-after': '7'} if status == 429 else {}
        return httpx.Response(
            status, headers=headers, json={'detail': {'error': 'too_many_attempts'}}
        )

    sw.redeem(stub_front(handler), 'x', 'https://front.test/setup/TOK', 'pw', sleep=waits.append)
    assert waits == [7.0, 7.0]


def test_a_setup_redemption_gives_up_after_its_tries_and_names_the_429() -> None:
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={'retry-after': '9999'}, json={})

    with pytest.raises(sw.StepError, match='429'):
        sw.redeem(
            stub_front(handler), 'x', 'https://front.test/setup/TOK', 'pw', sleep=waits.append
        )
    assert len(waits) == sw.REDEEM_TRIES - 1
    assert max(waits) == sw.RETRY_MAX_S


def summary_front(done: int, pending: int) -> Caller:
    body = {'coverage': {'faces': {'done': done, 'pending': pending, 'failed': 0}}}
    return stub_front(lambda request: httpx.Response(200, json=body))


def test_waiting_for_photos_ignores_a_pending_count_that_holds_videos(  # smoke: waiting for photos ignores a pending count that holds videos
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sw.time, 'sleep', lambda s: None)
    sw.wait_processed(summary_front(done=293, pending=3), '/lib', photos=293, timeout=5.0)


def test_waiting_for_photos_ends_with_a_clear_error_at_its_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sw.time, 'sleep', lambda s: None)
    with pytest.raises(sw.StepError, match=r'293 photos .* \{.faces.: 3\}'):
        sw.wait_processed(summary_front(done=290, pending=3), '/lib', photos=293, timeout=0.05)


def test_the_photo_count_leaves_out_videos_and_counts_a_duplicate_once() -> None:
    uploaded = {'a.jpg': 'i1', 'b.jpg': 'i1', 'c.heic': 'i2', 'clip.mp4': 'v1', 'clip2.MOV': 'v2'}
    assert sw.photo_count(uploaded) == 2


def _identity_front(faces_of: dict[str, list[dict[str, Any]]]) -> Caller:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={'faces': faces_of[request.url.path.rsplit('/', 1)[-1]]})

    return stub_front(handler)


def _identity(n: int) -> planted.Manifest:
    items = [
        planted.Item(file=f'f{i}.jpg', source='s', kind='person_block', image_id=f'i{i}')
        for i in range(n)
    ]
    return planted.Manifest(seed=1, items=items)


def test_a_photo_with_extra_unassigned_faces_still_votes_for_its_one_assigned_person() -> None:
    faces: dict[str, list[dict[str, Any]]] = {
        'i0': [{'person_id': 'p1'}, {'person_id': None}, {'person_id': None}],
        'i1': [{'person_id': 'p1'}, {'person_id': None}],
        'i2': [{'person_id': 'p1'}],
        'i3': [{'person_id': 'p2'}, {'person_id': 'p3'}],
    }
    assert (
        sw.person_of_identity(_identity_front(faces), '/lib', _identity(4), 'person_block') == 'p1'
    )


def test_a_photo_showing_two_assigned_people_does_not_vote() -> None:
    faces = {f'i{i}': [{'person_id': 'p1'}, {'person_id': 'p2'}] for i in range(4)}
    with pytest.raises(SystemExit):
        sw.person_of_identity(_identity_front(faces), '/lib', _identity(4), 'person_block')


def test_a_plain_http_base_is_refused() -> None:
    with pytest.raises(SystemExit):
        share_eval.main(
            ['--row', 'authz', '--work', '/nonexistent-ek', '--base', 'http://front.test']
        )


def test_a_library_suffix_makes_new_libraries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prepare, 'write_exif_time', lambda p, t: None)
    monkeypatch.setattr(prepare, 'write_marker', lambda p, s: None)
    monkeypatch.setattr(sw.time, 'sleep', lambda s: None)
    fake = FakeFront()
    front = Caller('front', 'https://front.test', ORIGIN, transport=fake.transport())
    world = prepare.run_prepare(
        front, tmp_path / 'work', owner_email='owner@example.test', owner_password='pw-' + 'x' * 20,
        setup_link=None, seed=0, sources=sources(tmp_path), library_suffix='-w20',
    )  # fmt: skip
    assert set(world.projects.values()) == {s + '-w20' for s in sw.PROJECT_SLUGS.values()}
    assert set(fake.projects) == set(world.projects.values())


def test_a_people_grouping_that_meets_a_running_one_waits_for_it_and_asks_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sw.time, 'sleep', lambda s: None)
    posts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'POST':
            posts.append(1)
            if len(posts) == 1:
                return httpx.Response(
                    409, json={'detail': {'error': 'job_busy', 'active_job_id': 'auto-1'}}
                )
            return httpx.Response(202, json={'id': 'ours'})
        return httpx.Response(200, json={'status': 'completed'})

    owner = Caller('front', 'https://front.test', ORIGIN, transport=httpx.MockTransport(handler))
    sw.group_people(owner, '/curation/projects/p/library')
    assert len(posts) == 2


def test_a_zip_that_ends_with_errors_is_read_not_waited_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.bench import _share_rows_privacy as privacy

    monkeypatch.setattr(privacy.time, 'sleep', lambda s: None)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'POST':
            return httpx.Response(202, json={'id': 'z1'})
        if request.url.path.endswith('/file'):
            return httpx.Response(200, content=b'PK')
        return httpx.Response(200, json={'state': 'completed_with_errors'})

    visitor = Caller(
        'visitor', 'https://front.test', ORIGIN, transport=httpx.MockTransport(handler)
    )
    assert privacy.fetch_zip(visitor, 'link-1') == ('z1', b'PK')


def test_the_email_row_is_skipped_when_mailpit_cannot_be_reached() -> None:
    def runner(argv: list[str], stdin: bytes | None, timeout: float) -> bytes:
        raise RuntimeError('http://mailpit:8025/api/v1/messages exited 127')

    run = SimpleNamespace(stack=Stack('op-live', runner=runner))
    result = ROWS['email'](fake_as(Run, run))
    assert result.skipped
    assert 'Mailpit' in result.skipped


def test_every_choice_may_serve_the_picture_size() -> None:
    from scripts.bench import _share_judge as judge

    for choice in ('keep', 'coarse', 'drop', 'strip'):
        assert judge.photo_fields_problems(choice, {'width': 4000, 'height': 3000}) == []


def test_the_wait_after_a_password_lock_follows_retry_after() -> None:
    from scripts.bench import _share_rows_access as access

    locked = SimpleNamespace(headers={'retry-after': '840'})
    assert access.lock_wait_s(locked) == 842.0
    assert access.lock_wait_s(SimpleNamespace(headers={})) == access.LOCK_WAIT_MAX_S


def test_the_matrix_runs_destructive_routes_last_and_keeps_every_route() -> None:
    routes = (*w.ROUTES, *w.FRONT_ROUTES)
    ordered = access.in_matrix_order(routes)
    assert sorted(r.key for r in ordered) == sorted(r.key for r in routes)
    flags = [r.destructive for r in ordered]
    assert flags == sorted(flags)  # every non-destructive route first
    assert any(flags)


def test_a_write_the_tables_refuse_never_reaches_a_standing_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A faulty server may let a refused caller delete or change a fixture; the matrix then damages a spare, not
    the group, partner share, album or link that later cells and the other rows use (P15 authz, 36 cells)."""
    run, _ = make_run(tmp_path)
    standing = {
        'album': ('album_id', 'share_id'),
        'link': ('link_id',),
        'group': ('group_id',),
        'partner': ('partner_id',),
    }
    link_ids = {link['link_id'] for link in run.world.links.values()}
    own = {
        'album_id': 'album-1',
        'share_id': 'share-1',
        'group_id': 'group-1',
        'partner_id': 'partner-1',
    }
    touched: list[tuple[str, str, str]] = []
    real = access.send_cell

    def watch(caller: Any, route: w.Route, ids: dict[str, str]) -> Any:
        if (
            route.method != 'GET'
            and route.cls in ('member', 'shared', 'user')
            and route.fixture in standing
        ):
            touched.extend(
                (route.key, name, ids[name])
                for name in standing[route.fixture]
                if ids[name] == own.get(name) or (name == 'link_id' and ids[name] in link_ids)
            )
        return real(caller, route, ids)

    monkeypatch.setattr(access, 'send_cell', watch)
    access.authz(run)
    assert touched == []


def test_the_spare_guard_is_what_keeps_the_fixtures_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _ = make_run(tmp_path)
    monkeypatch.setattr(access, 'DAMAGEABLE_FIXTURES', frozenset())
    seen: list[str] = []
    real = access.send_cell

    def watch(caller: Any, route: w.Route, ids: dict[str, str]) -> Any:
        seen.append(ids['group_id'])
        return real(caller, route, ids)

    monkeypatch.setattr(access, 'send_cell', watch)
    access.authz(run)
    assert (
        'group-1' in seen
    )  # without the spare a refused caller's write is aimed at the standing group


def test_a_row_waits_out_a_lock_an_earlier_run_left_on_the_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(access, 'sleeper', lambda: waits.append)
    answers = iter(
        [
            SimpleNamespace(status=429, headers={'retry-after': '600'}),
            SimpleNamespace(status=200, headers={}),
        ]
    )
    probe = SimpleNamespace(send=lambda *_a, **_k: next(answers))
    run = SimpleNamespace(open_gate=lambda _link: probe)
    link = {'link_id': 'l1', 'password': 'pw'}
    assert access.wait_out_lock(fake_as(Run, run), link) is True
    assert waits == [602.0]
    assert access.wait_out_lock(fake_as(Run, run), link) is False
    assert waits == [602.0]


def test_the_upload_words_are_the_wire_words_and_no_oracle() -> None:
    assert judge.upload_refused(200, ['failed'])
    assert judge.upload_refused(413, [])
    assert not judge.upload_refused(200, ['success'])
    assert not judge.upload_refused(200, [])
    same = {'dup.jpg': ['success'], 'gone.jpg': ['success']}
    assert judge.upload_answers_alike(['success'], same)
    assert not judge.upload_answers_alike(['success'], {'dup.jpg': ['failed']})
    assert not judge.upload_answers_alike(
        ['duplicate'], {'dup.jpg': ['duplicate']}
    )  # a third word is an oracle


def test_the_owner_sees_the_guest_in_the_uploads_list_not_in_the_tiles() -> None:
    body = {'guests': [{'guest_name': 'Ek15 Guest', 'n_photos': 2, 'last_at': 'x'}]}
    assert judge.guest_counted(body, 'Ek15 Guest', 2)
    assert not judge.guest_counted(body, 'Ek15 Guest', 3)
    assert not judge.guest_counted(body, 'Someone', 1)
    assert not judge.guest_counted({}, 'Ek15 Guest', 1)


def test_a_copy_is_judged_by_the_recipient_result_names() -> None:
    assert judge.copy_refusal_counted(
        {'added': 1, 'not_added': 1, 'left_out_by_rules': 1, 'cancelled': False}
    )
    assert not judge.copy_refusal_counted({'photos_added': 1, 'photos_not_added': 1})
    assert not judge.copy_refusal_counted({})


def test_a_proposal_is_judged_by_the_photo_of_its_crop() -> None:
    truth = {'img-1': 'Person 3'}
    crop = {'crop_url': '/curation/s/x/photos/img-1/thumbnail'}
    assert judge.proposal_identity(crop, truth) == 'Person 3'
    assert (
        judge.proposal_identity({'crop_url': '/curation/s/x/photos/img-9/thumbnail'}, truth) is None
    )
    assert judge.proposal_identity({}, truth) is None


def test_a_referrer_policy_set_by_two_layers_is_judged_by_its_last_token() -> None:
    ok = {'Referrer-Policy': 'strict-origin-when-cross-origin, no-referrer', 'X-Robots-Tag': 'noindex, nofollow, noarchive', 'Cache-Control': 'no-store'}  # fmt: skip
    assert judge.header_problems(ok, 'json') == []
    wrong = {**ok, 'Referrer-Policy': 'no-referrer, strict-origin-when-cross-origin'}
    assert judge.header_problems(wrong, 'json') == [
        "referrer-policy: 'no-referrer, strict-origin-when-cross-origin'"
    ]
    assert judge.header_problems({**ok, 'Referrer-Policy': ''}, 'json')


# ------------------------------------------------------------------ the owner's key page lists only the owner's libraries


def key_callers(listed: list[str]) -> tuple[Caller, Caller, list[dict[str, Any]]]:
    """A viewer and an owner whose key page lists ``listed`` (the product lists only libraries the person owns)."""
    posted: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'GET':
            options = [{'label': s, 'value': 'wire-' + s} for s in listed]
            return httpx.Response(200, json={'library_options': options})
        body = json.loads(request.content) if request.content else {}
        if request.url.path.endswith('/reauth'):
            return httpx.Response(200, json={})
        posted.append(body)
        return httpx.Response(201, json={'secret': 'opk_' + body['name'].split()[-1]})

    viewer = Caller('viewer', 'https://front.test', ORIGIN, transport=httpx.MockTransport(handler))
    owner = Caller('owner', 'https://front.test', ORIGIN, transport=httpx.MockTransport(handler))
    return viewer, owner, posted


def key_world() -> sw.World:
    world = sw.World()
    world.projects = dict(sw.PROJECT_SLUGS)
    world.accounts = {n: {'password': 'pw'} for n in ('viewer', 'owner')}
    return world


def test_the_limited_key_is_limited_to_a_library_the_owner_owns_besides_the_shared_one() -> None:
    owned = [sw.PROJECT_SLUGS['main'], sw.PROJECT_SLUGS['faces_a']]  # faces_b belongs to family
    viewer, owner, posted = key_callers(owned)
    world = key_world()
    prepare.make_keys(world, viewer, owner)
    assert posted[-1]['project_id'] == 'wire-' + sw.PROJECT_SLUGS[prepare.LIMITED_KEY_LIBRARY]
    assert prepare.LIMITED_KEY_LIBRARY not in ('main', 'faces_b')
    assert set(world.ids['keys']) == {'key_read', 'key_limited'}


def test_a_key_page_without_the_limited_library_refuses_naming_both_labels() -> None:
    viewer, owner, _posted = key_callers([sw.PROJECT_SLUGS['main']])
    with pytest.raises(SystemExit):
        prepare.make_keys(key_world(), viewer, owner)


def test_the_refusal_message_names_the_label_and_the_listed_labels(
    capsys: pytest.CaptureFixture[str],
) -> None:
    viewer, owner, _posted = key_callers([sw.PROJECT_SLUGS['main']])
    with pytest.raises(SystemExit):
        prepare.make_keys(key_world(), viewer, owner)
    err = capsys.readouterr().err
    assert sw.PROJECT_SLUGS[prepare.LIMITED_KEY_LIBRARY] in err
    assert sw.PROJECT_SLUGS['main'] in err
