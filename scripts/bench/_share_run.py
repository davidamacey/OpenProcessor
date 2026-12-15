"""What a row gets: the front, the world, the manifest, the stack, and the callers of INTERFACE section 12 (lane EK15)."""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from scripts.bench import (
    _share_planted as planted,
    _share_prepare as prep,
    _share_wire as w,
    _share_world as sw,
)


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.bench._share_http import Caller
    from scripts.bench._share_stack import Stack


@dataclass
class Run:
    front: Caller
    world: sw.World
    manifest: planted.Manifest
    work: Path
    stack: Stack | None = None
    options: dict[str, Any] = field(default_factory=dict)
    _people: dict[str, Caller] = field(default_factory=dict)
    _visitors: dict[str, Caller] = field(default_factory=dict)
    _dead: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, front: Caller, work: Path, stack: Stack | None, options: dict[str, Any]) -> Run:
        world = sw.World.load(work)
        manifest = planted.Manifest.from_json((work / 'manifest.json').read_text())
        return cls(front, world, manifest, work, stack, options)

    def person(self, name: str) -> Caller:
        """A signed-in person; the disabled person keeps the cookie they held when they were disabled."""
        if name not in self._people:
            cookies = self.world.ids.get('cookies', {}).get(name)
            if cookies:
                c = self.front.clone(name)
                c.cookies.update(cookies)
            else:
                acct = self.world.accounts[name]
                c = sw.sign_in(self.front, name, acct['email'], acct['password'])
            self._people[name] = c
        return self._people[name]

    def anonymous(self) -> Caller:
        return self.front.clone('anonymous')

    def keyed(self, kind: str) -> Caller | None:
        """A caller with an API key (``key_read``, ``key_limited`` from the world; ``key_job``, ``key_service`` from files)."""
        secret = self.world.ids.get('keys', {}).get(kind) or self.options.get(kind)
        if not secret:
            return None
        c = self.front.clone(kind)
        c.headers['Authorization'] = f'Bearer {secret}'
        return c

    def visitor(self, option_set: str) -> Caller:
        """A visitor who opened the link of ``option_set`` (and gave its password), cookie in the jar."""
        if option_set not in self._visitors:
            self._visitors[option_set] = self.open_link(self.world.links[option_set])
        return self._visitors[option_set]

    def open_link(self, link: dict[str, Any], password: str | None = None) -> Caller:
        c = self.front.clone('visitor')
        body = {'key': link['key']} if link.get('key') else {'slug': link['slug']}
        gate = sw.need(c.send('POST', f'{w.V}/open', json=body), 'open link')
        if gate.pick('needs_password'):
            sw.need(
                c.send(
                    'POST',
                    f'{w.V}/{link["link_id"]}/password',
                    json={'password': password or link['password']},
                ),
                'link password',
            )
        return c

    def open_gate(self, link: dict[str, Any]) -> Caller:
        """A visitor who opened a password link and has not given the password: the ``gate`` session."""
        c = self.front.clone('gate')
        body = {'key': link['key']} if link.get('key') else {'slug': link['slug']}
        sw.need(c.send('POST', f'{w.V}/open', json=body), 'open gate')
        return c

    def _new_link(self) -> dict[str, Any]:
        base = {'target': 'album', 'album_id': self.world.ids['main_album_id']}
        return prep.make_link(self.person('owner'), self.world.lib(), base)

    def dead_link_visitor(self) -> Caller:
        """A visitor whose link the owner revoked after they opened it (an expiry cannot be set under a day through
        the routes, so a revoked link stands for the dead sessions of INTERFACE section 12)."""
        if not self._dead:
            link = self._new_link()
            c = self.open_link(link)
            sw.need(
                self.person('owner').send(
                    'DELETE', f'{self.world.lib()}/shares/links/{link["link_id"]}'
                ),
                'revoke link',
            )
            self._dead = {'visitor': c, 'link_id': link['link_id']}
            self.world.ids['dead_link_id'] = link['link_id']
        visitor: Caller = self._dead['visitor']
        return visitor

    def revoked_key(self) -> str:
        """The key of a link made and revoked now (a key that was once live)."""
        link = self._new_link()
        sw.need(
            self.person('owner').send(
                'DELETE', f'{self.world.lib()}/shares/links/{link["link_id"]}'
            ),
            'revoke link',
        )
        return str(link['key'])

    def fresh_album(self, grant_id: str = '') -> dict[str, str]:
        """A new album of three plain photos shared with the viewer, contributor, editor and the group."""
        owner, lib = self.person('owner'), self.world.lib()
        some = [i.image_id for i in self.manifest.of_kind('plain')[:3] if i.image_id]
        album = prep.create_album(owner, lib, 'ek15 matrix', some)
        out = {
            'album_id': album,
            'share_id': prep.share_album(owner, lib, album),
            'grant_id': grant_id,
        }
        for who in ('viewer', 'contributor', 'editor'):
            g = owner.send(
                'POST',
                f'{lib}/albums/{album}/share/grants',
                json={'user_id': self.world.accounts[who]['user_id'], 'role': who},
            )
            if who == 'viewer':
                out['grant_id'] = str(g.pick('grant_id') or grant_id)
        owner.send(
            'POST',
            f'{lib}/albums/{album}/share/grants',
            json={'group_id': self.world.ids['group_id'], 'role': 'viewer'},
        )
        return out

    def fresh_fixture(self, route: w.Route, ids: dict[str, str]) -> dict[str, str]:
        """Ids of a share made for one call, so a write never touches a standing share (a grant for the stranger, a
        removed photo, a deleted link). Only the fixtures a write can damage are made again."""
        owner, lib = self.person('owner'), self.world.lib()
        out = dict(ids)
        if route.fixture == 'album':
            out.update(self.fresh_album(out['grant_id']))
        elif route.fixture == 'link':
            out['link_id'] = self._new_link()['link_id']
        elif route.fixture == 'group':
            out['group_id'] = str(
                sw.need(
                    owner.send(
                        'POST', f'{w.U}/groups', json={'name': 'ek15 fresh ' + secrets.token_hex(3)}
                    ),
                    'group',
                ).pick('group_id')
            )
        elif route.fixture == 'partner':
            made = owner.send(
                'POST',
                f'{lib}/partners',
                json={
                    'user_id': self.world.accounts['stranger']['user_id'],
                    'details': 'keep',
                    'allow_download': True,
                },
            )
            out['partner_id'] = self._fresh_partner_id(made, ids['partner_id'])
        return out

    def _fresh_partner_id(self, made: Any, standing: str) -> str:
        """The stranger's partner share for one write cell: the one just made, or (409 ``partner_exists``: the product
        holds one share per person) the stranger's spare one still standing. Never the world's standing partner, so a
        DELETE cell cannot revoke the partnership every later partner row reads; anything else stops the row."""
        if made.status in (200, 201) and made.pick('partner_id'):
            return str(made.pick('partner_id'))
        if made.status == 409:
            listed = sw.need(
                self.person('owner').send('GET', f'{self.world.lib()}/partners'), 'partner list'
            ).json()
            spare = [
                str(p['partner_id'])
                for p in listed.get('partners', [])
                if str(p['partner_id']) != standing
            ]
            if spare:
                return spare[0]
        raise sw.StepError(
            f'a fresh partner share answered {made.status} {made.code or ""}'.strip()
        )

    def groups_held(self) -> int:
        """How many groups the owner holds now (the product's list route answers the whole page of them)."""
        listed = sw.need(self.person('owner').send('GET', f'{w.U}/groups'), 'group list').json()
        return len(listed['groups'])

    def _delete_path(self, kind: str, ids: dict[str, str]) -> str:
        lib = self.world.lib()
        return {
            'group': f'{w.U}/groups/{ids.get("group_id")}',
            'link': f'{lib}/shares/links/{ids.get("link_id")}',
            'partner': f'{lib}/partners/{ids.get("partner_id")}',
            'album': f'{lib}/albums/{ids.get("album_id")}',
        }[kind]

    def drop(self, kind: str, ids: dict[str, str]) -> str | None:
        """Remove one fixture through the product's own delete route; ``None`` when it is gone (a cell may have
        deleted it already: 404), else what the route answered."""
        a = self.person('owner').send('DELETE', self._delete_path(kind, ids))
        if a.status in (200, 202, 204, 404):
            return None
        return f'{kind} {ids.get(kind + "_id")}: {a.status} {a.code or ""}'.strip()

    def drop_fresh(
        self, route: w.Route, standing: dict[str, str], made: dict[str, str]
    ) -> list[str]:
        """Remove what ``fresh_fixture`` made for a route (never the standing share, group, link or partner)."""
        kind = route.fixture
        if kind not in ('album', 'link', 'group', 'partner') or made.get(
            kind + '_id'
        ) == standing.get(kind + '_id'):
            return []
        problem = self.drop(kind, made)
        return [problem] if problem else []

    def drop_created(self, route: w.Route, answer: Any) -> list[str]:
        """Remove what a creating route made when the cell was let through (a group, a link, a partner)."""
        kind = {
            f'POST {w.U}/groups': 'group',
            f'POST {w.L}/shares/links': 'link',
            f'POST {w.L}/partners': 'partner',
        }.get(route.key)
        if kind is None or answer.status not in (200, 201):
            return []
        made = answer.pick(kind + '_id')
        return [x for x in [self.drop(kind, {kind + '_id': str(made)})] if x] if made else []

    def dump(self, name: str, data: Any) -> Path:
        path = self.work / f'{name}.json'
        path.write_text(json.dumps(data, indent=1, default=str))
        return path
