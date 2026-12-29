"""An in-memory record for the offline tier: what ingest's commit group and its dedup lookup ask of
PostgreSQL, answered from dictionaries.

The ``record_rows`` fixture (``tests/conftest.py``) installs it for every test without the ``db``
marker. It keeps the photos (by wire id and SHA-256), the items (by wire id), the rows the group
wrote (detections, ``photo_derivatives``, ``photo_capture``, vectors, gaps, the ledger), the pending
marks and the ``crop.created`` events, and ``calls`` in the order the group made them, so a test
reads the decision. The statements themselves are ``tests/db/test_ingest_record.py``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from src.db.repos.photo_refresh import Reread
from src.domain.embedding_spaces import Role, Target
from src.domain.item_geometry import crop_revision
from src.routers.curation import ingest as ingest_route
from src.services.curation import (
    ingest_classify_write,
    ingest_dedup,
    ingest_group_rows,
    ingest_index,
    ingest_objects,
    ingest_refresh,
    ingest_rerun,
    ingest_vectors,
    object_ingest,
    upload_ingest,
)
from src.services.record import person_capture
from src.services.record.attach import AttachOutcome, _check_input


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Mapping, Sequence

    import pytest

    from src.db.repos.analysers import LedgerEntry
    from src.db.repos.library_files import StoredAtKey
    from src.db.repos.photos import NewPhoto
    from src.db.repos.vectors import VectorRow
    from src.services.record.attach import FoundObject


class _Session:
    def __init__(self) -> None:
        self.sync_session = SimpleNamespace(info={})

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    def in_transaction(self) -> bool:
        return False


async def _not_a_library(_session: Any, _project: Any) -> bool:
    return False


async def _no_claims(_session: Any, _keys: Any) -> dict[int, list[Any]]:
    return {}


def _space(target: Target, key: str) -> Any:
    return SimpleNamespace(
        id=uuid.uuid5(uuid.NAMESPACE_OID, key), space_key=key, target=target, role=Role.PRIMARY
    )


@dataclass
class Record:
    """The record of one test's project."""

    photos: dict[str, NewPhoto] = field(default_factory=dict)
    """Wire id to the row inserted."""
    photo_keys: dict[str, int] = field(default_factory=dict)
    items: dict[str, tuple[int, int]] = field(default_factory=dict)
    """Item wire id to ``(item_key, photo_key)``."""
    boxes: dict[int, Sequence[float]] = field(default_factory=dict)
    """Item key to the box the fold gave it."""
    detections: list[dict[str, Any]] = field(default_factory=list)
    """Each found object's ``detections`` row, with ``photo_key`` and ``crop_id`` added."""
    results: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    opinions: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    """Crop id to the ``class_opinions`` rows its found object carried (its class, the fold's input)."""
    captures: list[dict[str, Any]] = field(default_factory=list)
    analysers: dict[tuple[str, str, str], int] = field(default_factory=dict)
    analyser_params: dict[int, dict[str, Any]] = field(default_factory=dict)
    vectors: dict[str, dict[int, list[float]]] = field(default_factory=dict)
    """Space key to subject key to vector."""
    gaps: dict[uuid.UUID, dict[int, str]] = field(default_factory=dict)
    ledger: list[LedgerEntry] = field(default_factory=list)
    pending: list[tuple[str, list[str], str]] = field(default_factory=list)
    events: list[tuple[str, str]] = field(default_factory=list)
    """``(crop_id, image_id)`` of each ``crop.created``."""
    calls: list[tuple[str, Any]] = field(default_factory=list)
    spaces: list[Any] = field(
        default_factory=lambda: [
            _space(Target.ITEM, 'item_space'),
            _space(Target.FRAME, 'frame_space'),
        ]
    )
    missing_tables: set[str] = field(default_factory=set)
    replaced: dict[str, dict[int, int]] = field(default_factory=dict)
    """Space key to subject key to the ``input_rev`` of a vector written by ``replace_vectors``."""
    deleted_detections: list[str] = field(default_factory=list)
    erased_shas: set[str] = field(default_factory=set)
    """SHA-256 (hex) of contents erased from a source folder (the tombstones of owner ruling M13)."""
    readded: list[str] = field(default_factory=list)
    """The contents an explicit add cleared the tombstone of."""
    human_boxes: set[int] = field(default_factory=set)
    """Item keys whose box a person set: a re-run leaves their box (and its token) alone."""
    created_at: dict[str, dt.datetime] = field(default_factory=dict)
    """Wire id to when the photo was stored (set by ``insert_photos``; a test may set it)."""
    face_vector_rows: dict[int, list[float]] = field(default_factory=dict)
    """Face key to the embedding the face space holds (``face_vectors`` answers from it)."""
    faces: list[Any] = field(default_factory=list)
    """The ``PhotoFace`` rows of the still photos (a test sets them; ``delete_faces`` removes from it)."""
    contents: dict[str, Any] = field(default_factory=dict)
    """Wire id to the ``PhotoContent`` a refresh wrote last."""
    guards: list[dict[int, bytes] | None] = field(default_factory=list)
    """The ``of_content`` guard of each ``set_source_versions`` call."""
    versions_set: list[tuple[int, str]] = field(default_factory=list)
    """``(photo_key, version)`` written by ``set_source_versions``, in order."""
    next_key: int = 1

    def _key(self) -> int:
        self.next_key += 1
        return self.next_key

    def hold(self, data: bytes) -> str:
        """A photo of exactly these bytes is stored (no items, no files); its wire id."""
        from src.db.repos.photos import NewPhoto
        from src.domain.content_ref import ContentRef
        from src.services.near_duplicates.content_key import content_image_id

        content = ContentRef.of_bytes(data)
        image_id = content_image_id(content.imohash)
        self.photos[image_id] = NewPhoto(
            image_id=image_id,
            imohash=bytes.fromhex(content.imohash),
            content_sha256=bytes.fromhex(content.sha256),
            storage_key='held',
            size_bytes=content.size,
            width=1,
            height=1,
            frame=1,
            decode_route='gpu',
            source='test',
        )
        self.photo_keys[image_id] = self._key()
        return image_id

    def item_ids_of(self, image_id: str) -> list[str]:
        key = self.photo_keys[image_id]
        return sorted(cid for cid, (_, photo) in self.items.items() if photo == key)

    def vectors_of(self, space_key: str) -> dict[int, list[float]]:
        """The vectors stored in a space, by subject key."""
        return self.vectors.get(space_key, {})

    def gaps_of(self, space_key: str) -> dict[int, str]:
        """The reason each subject of a space has no vector, by subject key."""
        space = next(s for s in self.spaces if s.space_key == space_key)
        return self.gaps.get(space.id, {})

    def detection_of(self, crop_id: str) -> dict[str, Any]:
        """The ``detections`` row a found object wrote."""
        return next(d for d in self.detections if d['crop_id'] == crop_id)

    # -- the repositories ingest_index and ingest_dedup call --------------------------------------

    async def list_spaces(
        self, _s: Any, _p: Any, *, target: Target | None = None, **_kw: Any
    ) -> list[Any]:
        return [s for s in self.spaces if target is None or s.target is target]

    async def missing_vector_tables(self, _s: Any, _lock: int, spaces: Iterable[Any]) -> list[str]:
        return sorted(s.space_key for s in spaces if s.space_key in self.missing_tables)

    async def fold_context(self, _s: Any, _p: Any) -> Any:
        return SimpleNamespace()

    async def get_or_create_analyser(
        self, _s: Any, *, kind: str, name: str, version: str, params: Mapping[str, Any]
    ) -> int:
        key = (kind, name, version)
        if key not in self.analysers:
            self.analysers[key] = self._key()
            self.analyser_params[self.analysers[key]] = dict(params)
        return self.analysers[key]

    async def renditions_analyser(self, s: Any) -> int:
        return await self.get_or_create_analyser(
            s, kind='renditions', name='engine', version='1', params={}
        )

    async def capture_analyser(self, s: Any) -> int:
        return await self.get_or_create_analyser(
            s, kind='capture_parser', name='capture', version='2', params={}
        )

    async def lock_imohashes(self, _s: Any, _p: Any, imohashes: Sequence[str]) -> None:
        self.calls.append(('lock_imohashes', list(imohashes)))

    async def lock_storage_keys(self, _s: Any, _p: Any, keys: Sequence[str]) -> None:
        self.calls.append(('lock_storage_keys', list(keys)))

    async def lock_original_hashes(self, _s: Any, _lock: int, shas: Sequence[str]) -> None:
        self.calls.append(('lock_original_hashes', list(shas)))

    async def photos_by_sha256(
        self, _s: Any, _p: Any, shas: Iterable[bytes]
    ) -> dict[bytes, tuple[int, str]]:
        wanted = set(shas)
        return {
            row.content_sha256: (self.photo_keys[i], i)
            for i, row in self.photos.items()
            if row.content_sha256 in wanted
        }

    def _stored(self, image_id: str) -> StoredAtKey:
        from src.db.repos.library_files import StoredAtKey

        row = self.photos[image_id]
        return StoredAtKey(
            self.photo_keys[image_id],
            image_id,
            row.content_sha256,
            row.source_version,
            row.source_state,
            row.media_kind,
            row.width,
            row.height,
            row.frame,
            self.created_at.get(image_id, dt.datetime.now(dt.UTC)),
        )

    async def stored_at_keys(
        self, _s: Any, _p: Any, keys: Sequence[str]
    ) -> dict[str, list[StoredAtKey]]:
        """The photos at each storage key, as the storage-key probe reads them (``photo_key`` order)."""
        found: dict[str, list[StoredAtKey]] = {}
        for image_id, row in sorted(self.photos.items(), key=lambda kv: self.photo_keys[kv[0]]):
            if row.storage_key in keys:
                found.setdefault(row.storage_key, []).append(self._stored(image_id))
        return found

    # -- the repositories of a refresh (src/db/repos/photo_refresh.py) ----------------------------

    async def lock_photos(self, _s: Any, keys: Iterable[int]) -> list[int]:
        self.calls.append(('lock_photos', sorted(set(keys))))
        return sorted(set(keys))

    async def reread_for_refresh(self, _s: Any, _p: Any, keys: Sequence[int]) -> dict[int, Reread]:
        self.calls.append(('reread_for_refresh', sorted(set(keys))))
        by_key = {key: image_id for image_id, key in self.photo_keys.items()}
        return {
            k: Reread(self._stored(by_key[k]), self.photos[by_key[k]].storage_key)
            for k in sorted(set(keys))
            if k in by_key
        }

    async def clear_refreshed(
        self,
        _s: Any,
        _p: Any,
        keys: Sequence[int],
        kinds: Iterable[str],
        *,
        scopes: Mapping[str, Sequence[int]],
    ) -> None:
        self.calls.append(
            (
                'clear_refreshed',
                (sorted(set(keys)), sorted(kinds), {c: sorted(k) for c, k in scopes.items()}),
            )
        )
        cropped = set(scopes['geometry_changed'])
        self.detections = [d for d in self.detections if d['photo_key'] not in cropped]
        gone = set(keys)
        self.ledger = [e for e in self.ledger if e.photo_key not in gone]

    async def clear_derived_motion(
        self, _s: Any, photos: Mapping[int, str], *, project_key: int
    ) -> None:
        self.calls.append(('clear_derived_motion', dict(photos)))

    async def update_photo_contents(
        self, _s: Any, _p: Any, rows: Sequence[tuple[int, Any]]
    ) -> None:
        self.calls.append(('update_photo_contents', [k for k, _ in rows]))
        by_key = {key: image_id for image_id, key in self.photo_keys.items()}
        for key, content in rows:
            image_id = by_key[key]
            self.contents[image_id] = content
            self.photos[image_id] = dataclasses.replace(
                self.photos[image_id],
                imohash=content.imohash,
                content_sha256=content.content_sha256,
                size_bytes=content.size_bytes,
                width=content.width,
                height=content.height,
                frame=content.frame,
                decode_route=content.decode_route,
                source_version=content.source_version,
                source_state='present',
            )

    async def resolve_for_photos(
        self, _s: Any, _p: Any, kinds: Sequence[str], keys: Sequence[int]
    ) -> int:
        self.calls.append(('resolve_for_photos', (list(kinds), sorted(keys))))
        return 0

    async def mark_checked(self, _s: Any, _p: Any, keys: Sequence[int]) -> None:
        self.calls.append(('mark_checked', sorted(keys)))

    async def face_vectors(self, _s: Any, _p: Any, keys: Sequence[int]) -> dict[int, Any]:
        self.calls.append(('face_vectors', sorted(set(keys))))
        return {
            k: self.face_vector_rows[k] for k in sorted(set(keys)) if k in self.face_vector_rows
        }

    async def lock_faces(self, _s: Any, keys: Iterable[int]) -> list[int]:
        self.calls.append(('lock_faces', sorted(set(keys))))
        return sorted(set(keys))

    async def faces_of_photos(self, _s: Any, _p: Any, keys: Sequence[int]) -> list[Any]:
        self.calls.append(('faces_of_photos', sorted(set(keys))))
        return [f for f in self.faces if f.photo_key in set(keys)]

    async def delete_faces(self, _s: Any, _p: Any, keys: Sequence[int]) -> None:
        self.calls.append(('delete_faces', sorted(set(keys))))
        self.faces = [f for f in self.faces if f.face_key not in set(keys)]

    async def held_item_counts(
        self, _s: Any, keys: Sequence[int], found: Sequence[int]
    ) -> dict[int, int]:
        self.calls.append(('held_item_counts', sorted(set(keys))))
        return {}

    async def forget_gaps(
        self, _s: Any, space_ids: Sequence[uuid.UUID], keys: Sequence[int]
    ) -> None:
        self.calls.append(('forget_gaps', sorted(keys)))
        for space in space_ids:
            for key in keys:
                self.gaps.get(space, {}).pop(key, None)

    async def set_source_versions(
        self,
        _s: Any,
        _p: Any,
        rows: Sequence[tuple[int, str]],
        *,
        only_unset: bool = False,
        of_content: Mapping[int, bytes] | None = None,
    ) -> int:
        self.calls.append(('set_source_versions', list(rows)))
        self.guards.append(dict(of_content) if of_content is not None else None)
        self.versions_set += list(rows)
        return len(rows)

    async def known_source_identifiers(
        self, _s: Any, _p: Any, identifiers: Iterable[str]
    ) -> dict[str, str]:
        wanted = set(identifiers)
        return {
            row.source_identifier: image_id
            for image_id, row in self.photos.items()
            if row.source_identifier in wanted
        }

    async def photo_keys_by_image_id(self, _s: Any, _p: Any, ids: Iterable[str]) -> dict[str, int]:
        return {i: self.photo_keys[i] for i in ids if i in self.photo_keys}

    async def insert_photos(self, _s: Any, _p: Any, rows: Sequence[NewPhoto]) -> dict[str, int]:
        self.calls.append(('insert_photos', [r.image_id for r in rows]))
        stored: dict[str, int] = {}
        for row in rows:
            if row.image_id in self.photos:
                continue
            self.photos[row.image_id] = row
            self.created_at[row.image_id] = dt.datetime.now(dt.UTC)
            self.photo_keys[row.image_id] = stored[row.image_id] = self._key()
        return stored

    async def attach(
        self,
        _s: Any,
        _p: Any,
        photo_keys: Sequence[int],
        detections: Mapping[int, Sequence[FoundObject]],
        _context: Any,
        *,
        lock_key: int,
        results: Sequence[Any] = (),
        capture: Sequence[Mapping[str, Any]] = (),
    ) -> AttachOutcome:
        self.calls.append(('attach', list(photo_keys)))
        _check_input(photo_keys, detections)  # the real refusal: a photo or an object named twice
        known = set(self.photo_keys.values())
        keys: dict[str, int] = {}
        created: list[int] = []
        for photo in photo_keys:
            for obj in detections.get(photo, ()) if photo in known else ():
                if obj.crop_id not in self.items:
                    self.items[obj.crop_id] = (self._key(), photo)
                    self.boxes[self.items[obj.crop_id][0]] = obj.bbox
                    created.append(self.items[obj.crop_id][0])
                elif self.items[obj.crop_id][0] not in self.human_boxes:
                    self.boxes[self.items[obj.crop_id][0]] = (
                        obj.bbox
                    )  # the fold follows the machine
                keys[obj.crop_id] = self.items[obj.crop_id][0]
                self.upsert_opinions(obj.crop_id, obj.results.get('class_opinions', ()))
                self.detections = [
                    d
                    for d in self.detections
                    if (d['crop_id'], d['analyser_id'])
                    != (obj.crop_id, obj.detection['analyser_id'])
                ]
                self.detections.append(
                    {**obj.detection, 'photo_key': photo, 'crop_id': obj.crop_id}
                )
        for write in results:
            self.results += [(write.table, dict(row)) for row in write.rows]
        self.captures += [dict(row) for row in capture]
        return AttachOutcome(
            item_keys=keys,
            item_ids={cid: cid for cid in keys},
            created=tuple(sorted(created)),
            deleted=(),
            missing_photos=tuple(k for k in photo_keys if k not in known),
            frame_mismatch=(),
            applied=cast('Any', None),
        )

    def upsert_opinions(self, crop_id: str, rows: Iterable[Mapping[str, Any]]) -> None:
        """As the record upserts them: one row per source of an item."""
        new = {r['source']: dict(r) for r in rows}
        kept = [o for o in self.opinions.get(crop_id, []) if o['source'] not in new]
        self.opinions[crop_id] = kept + list(new.values())

    async def photo_keys_of_items(self, _s: Any, item_keys: Iterable[int]) -> list[int]:
        wanted = set(item_keys)
        return sorted({photo for key, photo in self.items.values() if key in wanted})

    async def lock_items(self, _s: Any, item_keys: Iterable[int]) -> list[int]:
        return sorted(set(item_keys))

    async def held_out_among(self, _s: Any, _item_keys: Iterable[int]) -> set[int]:
        return set()

    async def delete_classifier_opinions(self, _s: Any, item_keys: Iterable[int]) -> dict[int, int]:
        wanted, gone = set(item_keys), {}
        for crop_id, (key, photo) in self.items.items():
            rows = self.opinions.get(crop_id, [])
            if key in wanted and any(r['source'] == 'classifier' for r in rows):
                self.opinions[crop_id] = [r for r in rows if r['source'] != 'classifier']
                gone[key] = photo
        return gone

    async def apply(
        self, _s: Any, _p: Any, *, results: Sequence[Any] = (), item_keys: Any, context: Any
    ) -> None:
        crop_of = {key: crop_id for crop_id, (key, _) in self.items.items()}
        for write in results:
            for row in write.rows:
                self.upsert_opinions(
                    crop_of[row['item_key']], [{k: v for k, v in row.items() if k != 'item_key'}]
                )

    async def current_revisions(
        self, _s: Any, _p: Any, target: Target, keys: Sequence[int]
    ) -> dict[int, int]:
        """As the record answers it: the token of each existing item's box."""
        assert target is Target.ITEM
        return {k: crop_revision(self.boxes[k]) for k in keys if k in self.boxes}

    async def insert_vectors(
        self, _s: Any, _p: Any, _lock: int, target_space: Any, rows: Sequence[VectorRow]
    ) -> int:
        space = self.vectors.setdefault(target_space.space_key, {})
        for row in rows:
            space[row.subject_key] = list(row.embedding)
        return len(rows)

    async def replace_vectors(
        self, _s: Any, _p: Any, _lock: int, target_space: Any, rows: Sequence[VectorRow]
    ) -> int:
        if rows:
            self.replaced.setdefault(target_space.space_key, {}).update(
                {r.subject_key: r.input_rev for r in rows}
            )
        return await self.insert_vectors(_s, _p, _lock, target_space, rows)

    async def delete_vectors(
        self, _s: Any, _lock: int, spaces: Iterable[Any], subject_keys: Iterable[int]
    ) -> int:
        keys = set(subject_keys)
        for space in spaces:
            for key in keys:
                self.vectors.get(space.space_key, {}).pop(key, None)
        return len(keys)

    async def item_keys_of_photos(self, _s: Any, photo_keys: Iterable[int]) -> list[int]:
        wanted = set(photo_keys)
        return sorted(key for key, photo in self.items.values() if photo in wanted)

    async def analyser_ids_of_pairs(
        self, _s: Any, kind: str, pairs: Sequence[tuple[str, str]]
    ) -> list[int]:
        return sorted(
            v for (k, n, ver), v in self.analysers.items() if k == kind and (n, ver) in pairs
        )

    async def analyser_ids_named(self, _s: Any, kind: str, name: str) -> list[int]:
        return sorted(v for (k, n, _v), v in self.analysers.items() if k == kind and n == name)

    async def analyser_ids_of_kind(self, _s: Any, kind: str) -> list[int]:
        return sorted(v for (k, _n, _v), v in self.analysers.items() if k == kind)

    async def delete_detections(
        self,
        _s: Any,
        photo_keys: Sequence[int],
        analyser_ids: Sequence[int],
        *,
        keep_prompts: Sequence[str] = (),
    ) -> int:
        gone = [
            d
            for d in self.detections
            if d['photo_key'] in photo_keys
            and d['analyser_id'] in analyser_ids
            and d.get('prompt') not in keep_prompts
        ]
        self.detections = [d for d in self.detections if d not in gone]
        self.deleted_detections += [d['crop_id'] for d in gone]
        return len(gone)

    async def record_gaps(
        self, _s: Any, _p: Any, space_id: uuid.UUID, gaps: Sequence[tuple[int, str]]
    ) -> int:
        self.gaps.setdefault(space_id, {}).update(dict(gaps))
        return len(gaps)

    async def record_ledger(self, _s: Any, _p: Any, entries: Sequence[LedgerEntry]) -> int:
        self.ledger += list(entries)
        return len(entries)

    async def clear_stage_off(self, _s: Any, _p: Any, photo_keys: Sequence[int], kind: str) -> int:
        gone = [
            e
            for e in self.ledger
            if e.kind == kind
            and e.photo_key in set(photo_keys)
            and (e.state, e.reason) == ('skipped', 'stage_off')
        ]
        self.ledger = [e for e in self.ledger if e not in gone]
        return len(gone)

    async def enqueue_pending(
        self, _s: Any, _p: Any, level: str, ids: Iterable[str], reason: str
    ) -> int:
        members = sorted(ids)
        self.pending.append((level, members, reason))
        return len(members)

    async def apublish_crops_created(
        self, crops: Sequence[tuple[str, str]], *, session: Any = None
    ) -> None:
        self.events += list(crops)

    async def erased_positions(self, _project: uuid.UUID, files: Sequence[Any]) -> set[int]:
        return {
            i
            for i, f in enumerate(files)
            if f.key.startswith('source/') and f.content.sha256 in self.erased_shas
        }

    async def readd(self, _project: uuid.UUID, shas_hex: Sequence[str]) -> int:
        self.readded += list(shas_hex)
        cleared = self.erased_shas & set(shas_hex)
        self.erased_shas -= cleared
        return len(cleared)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        project = uuid.uuid4()

        @asynccontextmanager
        async def no_tx(session: Any, _project: Any) -> AsyncIterator[Any]:
            yield session

        async def bound() -> uuid.UUID:
            return project

        for module in (ingest_index, ingest_dedup):
            monkeypatch.setattr(module, 'async_session_factory', lambda: _Session)
            monkeypatch.setattr(module, 'project_tx', no_tx)
            monkeypatch.setattr(module, 'bound_project_id', bound)
            monkeypatch.setattr(module, 'photos_by_sha256', self.photos_by_sha256)
            monkeypatch.setattr(module, 'photo_keys_by_image_id', self.photo_keys_by_image_id)
        monkeypatch.setattr(person_capture, 'is_library', _not_a_library)
        monkeypatch.setattr(person_capture, 'load_photo_claims', _no_claims)
        monkeypatch.setattr(ingest_dedup, 'stored_at_keys', self.stored_at_keys)
        monkeypatch.setattr(ingest_dedup, 'set_source_versions', self.set_source_versions)
        monkeypatch.setattr(object_ingest, 'async_session_factory', lambda: _Session)
        monkeypatch.setattr(object_ingest, 'project_tx', no_tx)
        monkeypatch.setattr(object_ingest, 'current_project_id', lambda: project)
        monkeypatch.setattr(
            object_ingest, 'known_source_identifiers', self.known_source_identifiers
        )
        for name in (
            'fold_context',
            'renditions_analyser',
            'capture_analyser',
            'lock_imohashes',
            'lock_storage_keys',
            'stored_at_keys',
            'lock_original_hashes',
            'insert_photos',
            'attach',
            'record_ledger',
            'clear_stage_off',
            'enqueue_pending',
            'apublish_crops_created',
        ):
            monkeypatch.setattr(ingest_index, name, getattr(self, name))
        for name in (
            'list_spaces',
            'missing_vector_tables',
            'current_revisions',
            'insert_vectors',
            'item_keys_of_photos',
            'record_gaps',
        ):
            monkeypatch.setattr(ingest_vectors, name, getattr(self, name))
        for name in (
            'replace_vectors',
            'delete_vectors',
            'analyser_ids_of_pairs',
            'analyser_ids_named',
            'analyser_ids_of_kind',
            'delete_detections',
        ):
            monkeypatch.setattr(ingest_rerun, name, getattr(self, name))
        monkeypatch.setattr(ingest_group_rows, 'held_item_counts', self.held_item_counts)
        for name in (
            'photo_keys_of_items',
            'item_keys_of_photos',
            'lock_items',
            'held_out_among',
            'delete_classifier_opinions',
            'apply',
            'current_revisions',
        ):
            monkeypatch.setattr(ingest_classify_write, name, getattr(self, name))
        for name in (
            'lock_photos',
            'reread_for_refresh',
            'clear_refreshed',
            'clear_derived_motion',
            'update_photo_contents',
            'resolve_for_photos',
            'mark_checked',
            'forget_gaps',
            'faces_of_photos',
            'face_vectors',
            'delete_faces',
            'lock_faces',
            'list_spaces',
            'delete_vectors',
            'replace_vectors',
            'record_gaps',
            'record_ledger',
        ):
            monkeypatch.setattr(ingest_refresh, name, getattr(self, name))
        monkeypatch.setattr(ingest_objects, 'get_or_create_analyser', self.get_or_create_analyser)
        monkeypatch.setattr(upload_ingest, 'bound_project_id', bound)
        monkeypatch.setattr(upload_ingest, 'readd', self.readd)
        monkeypatch.setattr(ingest_route, 'current_project_id', lambda: project)
        monkeypatch.setattr(ingest_route, 'erased_positions', self.erased_positions)
