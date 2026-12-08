"""The scripted phone's SQLite store, its ack bookkeeping and the diff against the server's view (lane EK16).

The store holds what a phone holds after it has read the feed of ``chapters/16_lanes/INTERFACE.md`` section 5:
photos, albums and album members, one row per wire id, plus the last ack of each kind. It applies a line exactly as
the line says (a delete line deletes the one row it names, nothing cascades), so a feed that forgets a delete shows
up as an ``extra`` row in :func:`diff_views` instead of being hidden by the phone's own tidying.

An ack is ``"<kind>:<xid>:<key1>:<key2>"`` (section 5 item 3); :class:`AckBook` keeps the largest per kind and never
moves back, and only the acks of a stored page are offered for posting.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

PHOTO, ALBUM, MEMBER = 'photo.v2', 'album.v1', 'album_member.v1'
KINDS = (PHOTO, ALBUM, MEMBER)
RESET_LINE = 'sync.reset.v1'
COMPLETE_LINE = 'sync.complete.v1'
ACK_PARTS = 4

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (image_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS albums (album_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS members (
    album_id TEXT NOT NULL, image_id TEXT NOT NULL, position REAL, PRIMARY KEY (album_id, image_id)
);
CREATE TABLE IF NOT EXISTS acks (kind TEXT PRIMARY KEY, ack TEXT NOT NULL);
"""


class Ack(NamedTuple):
    kind: str
    xid: int
    key1: int
    key2: int

    @property
    def order(self) -> tuple[int, int, int]:
        return (self.xid, self.key1, self.key2)

    def text(self) -> str:
        return f'{self.kind}:{self.xid}:{self.key1}:{self.key2}'


def parse_ack(text: str) -> Ack:
    """``"photo.v2:7330213:1882:0"`` as an :class:`Ack`; anything else raises ``ValueError``."""
    parts = text.rsplit(':', ACK_PARTS - 1)
    if len(parts) != ACK_PARTS:
        raise ValueError(f'not an ack: {text!r}')
    kind, xid, key1, key2 = parts
    return Ack(kind, int(xid), int(key1), int(key2))


def acks_of(line: Mapping[str, Any]) -> list[str]:
    """The ack strings a line carries: ``ack`` (one) and ``data.acks`` (the completion line names one per kind)."""
    found = [line['ack']] if line.get('ack') else []
    return [*found, *(line.get('data') or {}).get('acks', [])]


@dataclass
class AckBook:
    """The largest ack seen per kind (never moves back) and which of them the server was already told."""

    seen: dict[str, Ack] = field(default_factory=dict)
    posted: dict[str, Ack] = field(default_factory=dict)

    def observe(self, text: str) -> bool:
        """Record an ack; ``True`` when it moved its kind forward, ``False`` for an equal or older one."""
        ack = parse_ack(text)
        held = self.seen.get(ack.kind)
        if held is not None and ack.order <= held.order:
            return False
        self.seen[ack.kind] = ack
        return True

    def unposted(self) -> list[str]:
        """The acks of kinds that moved since the last post, in kind order."""
        return [
            a.text()
            for kind, a in sorted(self.seen.items())
            if kind not in self.posted or a.order > self.posted[kind].order
        ]

    def mark_posted(self, texts: Iterable[str]) -> None:
        for text in texts:
            ack = parse_ack(text)
            held = self.posted.get(ack.kind)
            if held is None or ack.order > held.order:
                self.posted[ack.kind] = ack

    def clear(self) -> None:
        self.seen.clear()
        self.posted.clear()


@dataclass(frozen=True)
class PageResult:
    """What one stored page changed: lines applied, acks to post, and whether it was a reset or the end."""

    applied: int
    acks: list[str]
    reset: bool = False
    complete: bool = False
    ignored: int = 0


class PhoneStore:
    """A phone's database; ``path`` is a file (kept between runs) or ``:memory:``."""

    def __init__(self, path: str = ':memory:') -> None:
        self._db = sqlite3.connect(path)
        self._db.executescript(SCHEMA)
        self.book = AckBook()
        for kind, text in self._db.execute('SELECT kind, ack FROM acks'):
            self.book.observe(text)
            self.book.posted[kind] = parse_ack(text)

    def close(self) -> None:
        self._db.close()

    def clear(self) -> None:
        with self._db:
            for table in ('photos', 'albums', 'members', 'acks'):
                self._db.execute(f'DELETE FROM {table}')  # nosec B608  fixed table names
        self.book.clear()

    def apply_page(self, lines: Sequence[Mapping[str, Any]]) -> PageResult:
        """Store ``lines`` in one transaction, then (and only then) record their acks.

        A ``sync.reset.v1`` line clears the store and ends the page: the phone starts again from nothing.
        """
        if lines and lines[0]['type'] == RESET_LINE:
            self.clear()
            return PageResult(applied=0, acks=[], reset=True)
        applied = ignored = 0
        complete = False
        with self._db:
            for line in lines:
                kind = line['type']
                if kind == COMPLETE_LINE:
                    complete = True
                elif self._apply(kind, line.get('data', {})):
                    applied += 1
                else:
                    ignored += 1
        for line in lines:
            for text in acks_of(line):
                self.book.observe(text)
        with self._db:
            for ack in self.book.seen.values():
                self._db.execute(
                    'INSERT OR REPLACE INTO acks VALUES (?, ?)', (ack.kind, ack.text())
                )
        return PageResult(applied, self.book.unposted(), complete=complete, ignored=ignored)

    def _apply(self, kind: str, data: Mapping[str, Any]) -> bool:
        db = self._db
        if kind == PHOTO:
            db.execute(
                'INSERT OR REPLACE INTO photos VALUES (?, ?)', (data['image_id'], json.dumps(data))
            )
        elif kind == ALBUM:
            db.execute(
                'INSERT OR REPLACE INTO albums VALUES (?, ?)', (data['album_id'], json.dumps(data))
            )
        elif kind == MEMBER:
            db.execute(
                'INSERT OR REPLACE INTO members VALUES (?, ?, ?)',
                (data['album_id'], data['image_id'], data.get('position')),
            )
        elif kind == 'photo.delete.v2':
            db.execute('DELETE FROM photos WHERE image_id = ?', (data['image_id'],))
        elif kind == 'album.delete.v1':
            db.execute('DELETE FROM albums WHERE album_id = ?', (data['album_id'],))
        elif kind == 'album_member.delete.v1':
            db.execute(
                'DELETE FROM members WHERE album_id = ? AND image_id = ?',
                (data['album_id'], data['image_id']),
            )
        else:
            return False
        return True

    def photos(self) -> dict[str, dict[str, Any]]:
        return {i: json.loads(d) for i, d in self._db.execute('SELECT image_id, data FROM photos')}

    def albums(self) -> dict[str, dict[str, Any]]:
        return {i: json.loads(d) for i, d in self._db.execute('SELECT album_id, data FROM albums')}

    def members(self) -> dict[str, list[str]]:
        """Each album's photo ids by position (ties by id), as the app lists the album."""
        out: dict[str, list[str]] = {}
        rows = self._db.execute(
            'SELECT album_id, image_id FROM members ORDER BY album_id, position, image_id'
        )
        for album_id, image_id in rows:
            out.setdefault(album_id, []).append(image_id)
        return out

    def checkpoint(self, kind: str) -> str | None:
        held = self.book.seen.get(kind)
        return held.text() if held else None


class Diff(NamedTuple):
    """Keys the phone lacks, keys it holds that the server does not show, keys whose columns differ."""

    missing: list[str]
    extra: list[str]
    changed: dict[str, list[str]]

    @property
    def differences(self) -> int:
        return len(self.missing) + len(self.extra) + len(self.changed)


FLOAT_TOLERANCE = 1e-9


def same_value(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= FLOAT_TOLERANCE
        except (TypeError, ValueError):
            return False
    if isinstance(a, list) and isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))
    return bool(a == b)


def diff_views(
    held: Mapping[str, Mapping[str, Any]],
    served: Mapping[str, Mapping[str, Any]],
    columns: Sequence[str],
) -> Diff:
    """Compare what the phone holds with what the server shows, by key, on ``columns``.

    A column named in ``columns`` that the server's row lacks is not compared for that row (the list route
    and the feed need not carry the same extras); one both carry must be equal.
    """
    missing = sorted(set(served) - set(held))
    extra = sorted(set(held) - set(served))
    changed: dict[str, list[str]] = {}
    for key in sorted(set(held) & set(served)):
        bad = [
            c
            for c in columns
            if c in served[key] and not same_value(held[key].get(c), served[key][c])
        ]
        if bad:
            changed[key] = bad
    return Diff(missing, extra, changed)


def diff_members(held: Mapping[str, Sequence[str]], served: Mapping[str, Sequence[str]]) -> Diff:
    """Compare album members: a missing or extra album, and an album whose photo ids differ (as sets)."""
    missing = sorted(set(served) - set(held))
    extra = sorted(set(held) - set(served))
    changed = {
        a: ['members']
        for a in sorted(set(held) & set(served))
        if sorted(held[a]) != sorted(served[a])
    }
    return Diff(missing, extra, changed)
