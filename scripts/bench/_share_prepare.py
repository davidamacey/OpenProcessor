"""``--prepare`` of the sharing evaluation: accounts, three public libraries, the planted set and every share (lane EK15).

Order (each step is idempotent on a stack that still holds an earlier prepare with the same manifest): the accounts
through the admin routes; the owner's main library from ``_share_planted.plan_main`` (everything except the five
``unprocessed`` photos, processing waited for, people grouped, the album of 300, then hidden, archived, trashed and
the rules, then the five last); the shares of INTERFACE section 11; the two ``commons_faces`` libraries for the
shared-people row; a small library each for the person who is deleted and the person of another library.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import _share_planted as planted, _share_wire as w, _share_world as sw
from scripts.bench._eval_api import refuse, write_exif_time


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.bench._share_http import Caller

ALBUMS: Final = '/albums'
SMALL_LIBRARY: Final = 3  # photos of the deleted owner's library
LINK_DAYS: Final = 30
LINK_UPLOAD_FILES: Final = 20
LINK_UPLOAD_BYTES: Final = 200_000_000
GRANTS: Final = (
    ('viewer', 'viewer'),
    ('contributor', 'contributor'),
    ('editor', 'editor'),
    ('disabled', 'viewer'),
)
KEY_SCOPES: Final = ('library.read',)


def write_marker(path: Path, marker: str) -> None:
    """The marker string in the title, caption, keywords and a face-region name of ``path`` (ExifTool struct syntax)."""
    from exiftool import ExifToolHelper

    region = (
        'RegionInfo={AppliedToDimensions={W=100,H=100,Unit=pixel},RegionList=[{Name=' + marker
        + ',Type=Face,Area={X=0.5,Y=0.5,W=0.2,H=0.2,Unit=normalized}}]}'
    )  # fmt: skip
    with ExifToolHelper() as et:
        et.execute(
            '-overwrite_original', f'-XMP-dc:Title={marker}', f'-XMP-dc:Description={marker}',
            f'-XMP-dc:Subject={marker}', f'-IPTC:Keywords={marker}', f'-XMP-mwg-rs:{region}', str(path),
        )  # fmt: skip


def stage_folder(m: planted.Manifest, folder: Path) -> None:
    planted.stage(m, folder, set_time=write_exif_time, write_marker=write_marker)


def create_album(owner: Caller, lib: str, title: str, image_ids: list[str]) -> str:
    album = sw.need(owner.send('POST', f'{lib}{ALBUMS}', json={'title': title}), 'album').json()[
        'album_id'
    ]
    for i in range(0, len(image_ids), 200):
        sw.act(owner, lib, f'albums/{album}/photos', image_ids[i : i + 200])
    return str(album)


def share_album(owner: Caller, lib: str, album_id: str, details: str = 'keep') -> str:
    body = {'details': details, 'allow_download': True, 'comments_enabled': True}
    return str(
        sw.need(
            owner.send('PUT', f'{lib}{ALBUMS}/{album_id}/share', json=body), 'album share'
        ).pick('share_id')
    )


def make_link(owner: Caller, lib: str, base: dict[str, Any], **over: Any) -> dict[str, Any]:
    body = {
        'expires_in_days': LINK_DAYS,
        'details': 'keep',
        'allow_download': True,
        'allow_upload': False,
        **base,
        **over,
    }
    made = sw.need(owner.send('POST', f'{lib}/shares/links', json=body), 'link')
    url = str(made.pick('url'))
    key = url.split('#', 1)[1] if '#' in url else None
    slug = None if key else url.rsplit('/s/', 1)[-1]
    return {
        'link_id': str(made.pick('link_id')),
        'key': key,
        'slug': slug,
        'password': body.get('password'),
        **body,
    }


def link_options(share_id_album: str, image_ids: list[str]) -> dict[str, dict[str, Any]]:
    album = {'target': 'album', 'album_id': share_id_album}
    return {
        'keep': {**album, 'details': 'keep'}, 'coarse': {**album, 'details': 'coarse'},
        'drop': {**album, 'details': 'drop'}, 'strip': {**album, 'details': 'strip'},
        'no_download': {**album, 'allow_download': False},
        'password': {**album, 'password': sw.new_password()},
        'upload': {**album, 'allow_upload': True, 'upload_max_files': LINK_UPLOAD_FILES, 'upload_max_bytes': LINK_UPLOAD_BYTES},
        'photos': {'target': 'photos', 'image_ids': image_ids},
    }  # fmt: skip


def prepare_main(world: sw.World, owner: Caller, m: planted.Manifest, work: Path) -> None:
    slug = world.projects['main']
    lib = world.lib('main')
    created = sw.make_project(owner, slug)
    folder = work / 'main'
    stage_folder(m, folder)
    names = [
        i.file
        for i in m.items
        if i.kind not in ('unprocessed',) and (created or i.kind != 'dedupe_erased')
    ]
    uploaded = sw.upload(owner, slug, folder, names)
    for file, image_id in uploaded.items():
        m.by_file()[file].image_id = image_id
    sw.wait_processed(owner, lib, sw.photo_count(uploaded))
    sw.group_people(owner, lib)
    in_album = [
        m.by_file()[f].image_id
        for f in m.album
        if m.by_file()[f].image_id and m.by_file()[f].kind != 'unprocessed'
    ]
    album = create_album(owner, lib, 'ek15 planted album', [i for i in in_album if i])
    sw.apply_planted(owner, world, m)
    late = sw.upload(owner, slug, folder, [i.file for i in m.of_kind('unprocessed')])
    for file, image_id in late.items():
        m.by_file()[file].image_id = image_id
    sw.act(owner, lib, f'albums/{album}/photos', list(late.values()))
    world.ids['main_album_id'] = album
    world.ids['main_share_id'] = share_album(owner, lib, album)
    (work / 'manifest.json').write_text(m.to_json())


def prepare_shares(
    world: sw.World, owner: Caller, m: planted.Manifest, callers: dict[str, Caller]
) -> None:
    lib = world.lib('main')
    album = world.ids['main_album_id']
    for name, role in GRANTS:
        who = world.accounts[name]['user_id']
        grant = sw.need(
            owner.send(
                'POST', f'{lib}{ALBUMS}/{album}/share/grants', json={'user_id': who, 'role': role}
            ),
            f'grant {name}',
        )
        world.ids.setdefault('grants', {})[name] = str(grant.pick('grant_id'))
    group = sw.need(
        owner.send('POST', f'{w.U}/groups', json={'name': f'ek15 family {world.projects["main"]}'}),
        'group',
    )
    world.ids['group_id'] = str(group.pick('group_id'))
    member = world.accounts['member']['user_id']
    sw.need(
        owner.send(
            'PUT', f'{w.U}/groups/{world.ids["group_id"]}/members', json={'user_ids': [member]}
        ),
        'group members',
    )
    sw.need(
        owner.send(
            'POST',
            f'{lib}{ALBUMS}/{album}/share/grants',
            json={'group_id': world.ids['group_id'], 'role': 'viewer'},
        ),
        'group grant',
    )
    by = m.by_file()
    photos = [by[f].image_id for f in m.link_photos if by[f].image_id]
    for name, body in link_options(album, [p for p in photos if p]).items():
        world.links[name] = make_link(owner, lib, body)
    sw.need(
        owner.send(
            'POST',
            f'{lib}/partners',
            json={
                'user_id': world.accounts['partner']['user_id'],
                'details': 'keep',
                'allow_download': True,
            },
        ),
        'partner',
    )
    listed = sw.need(owner.send('GET', f'{lib}/partners'), 'partners').json()
    world.ids['partner_id'] = str(
        next(p['partner_id'] for p in listed['partners'] if p['partner_id'])
    )
    disabled = callers['disabled']
    world.ids['cookies'] = {'disabled': dict(disabled.cookies)}
    sw.step_up(owner, world.accounts['owner']['password'])
    sw.need(
        owner.send(
            'PATCH',
            f'{sw.ADMIN}/users/{world.accounts["disabled"]["user_id"]}',
            json={'state': 'disabled'},
        ),
        'disable',
    )


def schedule_doomed_deletion(world: sw.World, owner: Caller, doomed: Caller) -> None:
    """Make the ``owner_deleting`` caller real: the admin schedules the deletion of ``doomed`` once their library
    and link stand. Their sessions end at once (chapter 13), so the kit keeps the cookie they held and every
    route must answer it 401 or 404; before this the person stayed active and the row judged an active
    person's 200s (P15-9)."""
    world.ids['cookies']['doomed'] = dict(doomed.cookies)
    sw.step_up(owner, world.accounts['owner']['password'])
    sw.need(
        owner.send('DELETE', f'{sw.ADMIN}/users/{world.accounts["doomed"]["user_id"]}'),
        'schedule deletion',
    )


def prepare_small(
    world: sw.World, caller: Caller, role: str, sources: planted.Sources, work: Path, link: bool
) -> None:
    slug = world.projects[role]
    lib = world.lib(role)
    sw.make_project(caller, slug)
    folder = work / role
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for n, p in enumerate(sources.coco[-SMALL_LIBRARY:]):
        names.append(f'{role}-{n}.jpg')
        shutil.copyfile(p, folder / names[-1])
    ids = sw.upload(caller, slug, folder, names)
    sw.wait_processed(caller, lib, sw.photo_count(ids))
    if link:
        album = create_album(caller, lib, f'ek15 {role}', list(ids.values()))
        world.ids[f'{role}_album_id'] = album
        world.ids[f'{role}_share_id'] = share_album(caller, lib, album)
        world.links[role] = make_link(caller, lib, {'target': 'album', 'album_id': album})
    world.ids[f'{role}_image_ids'] = list(ids.values())


def prepare_people(
    world: sw.World, owner: Caller, family: Caller, split: planted.PeopleSplit, work: Path
) -> None:
    for role, caller, rows in (
        ('faces_a', owner, split.a + split.unshared),
        ('faces_b', family, split.b),
    ):
        slug = world.projects[role]
        sw.make_project(caller, slug)
        folder = work / role
        folder.mkdir(parents=True, exist_ok=True)
        for r in rows:
            shutil.copyfile(r['source'], folder / r['file'])
        ids = sw.upload(caller, slug, folder, [r['file'] for r in rows])
        sw.wait_processed(caller, world.lib(role), sw.photo_count(ids))
        sw.group_people(caller, world.lib(role))
        world.ids[f'{role}_images'] = {
            r['file']: {
                'image_id': ids.get(r['file']),
                'identity': r['identity'],
                'unshared': 'unshared' in r,
            }
            for r in rows
        }
    album = create_album(
        owner,
        world.lib('faces_a'),
        'ek15 faces',
        [
            v['image_id']
            for v in world.ids['faces_a_images'].values()
            if v['image_id'] and not v['unshared']
        ],
    )
    share = share_album(owner, world.lib('faces_a'), album)
    world.ids['faces_a_album_id'] = album
    world.ids['faces_a_share_id'] = share
    sw.need(owner.send('POST', f'{world.lib("faces_a")}{ALBUMS}/{album}/share/grants',
                       json={'user_id': world.accounts['family']['user_id'], 'role': 'viewer'}), 'faces grant')  # fmt: skip
    world.ids['never_share'] = split.never_share


# The owner owns main (the shared library) and faces_a; faces_b is the family account's, which the owner's key page
# does not list. The limited key must name a library the owner owns other than main.
LIMITED_KEY_LIBRARY: Final = 'faces_a'


def make_keys(world: sw.World, viewer: Caller, owner: Caller) -> None:
    """A ``library.read`` key of the viewer, and one of the owner limited to another library than the shared one (only
    a library's own people list it on the key page: the viewer, who holds an album share, is answered 404
    project_not_found, and an owner key limited to the shared library would simply work on it)."""
    sw.step_up(viewer, world.accounts['viewer']['password'])
    sw.step_up(owner, world.accounts['owner']['password'])
    plain = sw.need(
        viewer.send(
            'POST', f'{w.U}/api_keys', json={'name': 'ek15 read', 'scopes': list(KEY_SCOPES)}
        ),
        'read key',
    )
    options = (
        sw.need(owner.send('GET', f'{w.U}/api_keys'), 'key page').json().get('library_options')
        or []
    )  # the project list carries no wire id; the key page names each library by it
    label = world.projects[LIMITED_KEY_LIBRARY]
    other = next((o['value'] for o in options if o.get('label') == label), None)
    if other is None:
        refuse(
            f'the owner key page does not list {label!r} ({LIMITED_KEY_LIBRARY}); it lists '
            f'{sorted(str(o.get("label")) for o in options)}: the kit expects the owner to own it'
        )
    limited = sw.need(
        owner.send('POST', f'{w.U}/api_keys', json={'name': 'ek15 limited', 'scopes': list(KEY_SCOPES), 'project_id': other}),
        'limited key',
    )  # fmt: skip
    world.ids['keys'] = {
        'key_read': str(plain.pick('secret', 'key', 'token')),
        'key_limited': str(limited.pick('secret', 'key', 'token')),
    }


def run_prepare(
    front: Caller, work: Path, *, owner_email: str, owner_password: str, setup_link: str | None, seed: int,
    sources: planted.Sources | None = None,
    data_root: Path | None = None,
    library_suffix: str = '',
) -> sw.World:  # fmt: skip
    work.mkdir(parents=True, exist_ok=True)
    if sources is None:
        if data_root is None:
            refuse('--prepare needs --data-root (the public data sets)')
        sources = planted.Sources.load(data_root)
    src = sources
    world = sw.World(
        projects={role: slug + library_suffix for role, slug in sw.PROJECT_SLUGS.items()}
    )
    owner = (
        sw.redeem(front, 'owner', setup_link, owner_password)
        if setup_link
        else sw.sign_in(front, 'owner', owner_email, owner_password)
    )
    world.accounts['owner'] = {
        'email': owner_email,
        'password': owner_password,
        'user_id': str(
            sw.need(owner.send('GET', f'{sw.AUTH}/session'), 'session').json()['user']['user_id']
        ),
    }
    callers = {
        name: sw.add_person(world, front, owner, owner_password, name, role)
        for name, role in sw.PEOPLE
    }
    m = planted.plan_main(src, seed)
    prepare_main(world, owner, m, work)
    prepare_shares(world, owner, m, callers)
    prepare_small(world, callers['doomed'], 'doomed', src, work, link=True)
    schedule_doomed_deletion(world, owner, callers['doomed'])
    prepare_small(world, callers['other'], 'other', src, work, link=False)
    prepare_people(world, owner, callers['family'], planted.plan_people(src, seed), work)
    make_keys(world, callers['viewer'], owner)
    world.save(work)
    return world
