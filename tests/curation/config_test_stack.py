"""A running curation app for the test-on-crop routes.

The real app (scoped + global routers) over an in-memory config store and an
in-memory item store, with a fake VLM and a fake segmenter behind real
``httpx`` transports. Servable source images live under ``tmp_path``. Nothing
here is the code under test: it is the boundary the routes talk to.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import io
import json
import uuid
from dataclasses import dataclass, field, fields
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
from _class_registry_fake import InMemoryRegistry, use_registry
from config_store import memory_config
from PIL import Image

from curation.conftest import SCOPED, VlmApi, good_probe
from curation.derived_fakes import FakeDerivedEngine, derived_folder
from curation.query_fakes import QueryFakeOpenSearch
from src.config.curation_accessors import base_curation_config
from src.db.repos.item_records import BoxRecord, ItemRecord, ItemStateRecord
from src.services.curation.config_test_crops import StoredCrop
from src.services.curation.derived_files import DerivedPhoto


if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from src.domain import frame_engine_wire as wire

ITEMS = base_curation_config().items_index
VLM_HOST = 'a.vlm.test'
SEGMENTER_URL = 'http://seg.test:8000'
ITEM_BOX = [0.1, 0.1, 0.9, 0.9]


class Upstream:
    """``a.vlm.test`` (OpenAI-shaped) and ``seg.test`` (the segmenter service).

    Every request is recorded; ``vlm_content`` is the canned chat reply and
    ``segments`` the canned candidates (crop-frame, as the service serves)."""

    def __init__(self) -> None:
        self.vlm_content = '{}'
        self.vlm_reasoning: str | None = None
        self.vlm_requests: list[dict[str, Any]] = []
        self.vlm_delay: Any = None
        self.segments: list[dict[str, Any]] = []
        self.segment_requests: list[dict[str, Any]] = []
        self.segmenter_up = True
        #: A non-200 status the segmenter / the VLM answer with (an upstream 5xx).
        self.segmenter_status = 200
        self.vlm_status = 200
        #: Hosts besides ``*.vlm.test`` that answer chat completions.
        self.extra_vlm_hosts: set[str] = set()

    async def handle(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == 'seg.test':
            if not self.segmenter_up:
                raise httpx.ConnectError('segmenter down', request=request)
            if request.url.path == '/health':
                return httpx.Response(200, json={'status': 'healthy', 'loaded': True})
            payload = json.loads(request.content)
            self.segment_requests.append(payload)
            if self.segmenter_status != 200:
                return httpx.Response(self.segmenter_status, json={'detail': 'boom'})
            return httpx.Response(
                200,
                json={
                    'candidates': self.segments,
                    'elapsed_ms': 1.0,
                    'crop_size': [10, 10],
                    'prompt': payload['text_prompt'],
                },
            )
        is_vlm = host.endswith('.vlm.test') or host in self.extra_vlm_hosts
        if is_vlm and request.url.path.endswith('/chat/completions'):
            payload = json.loads(request.content)
            payload['_host'] = host
            self.vlm_requests.append(payload)
            if self.vlm_delay is not None:
                await self.vlm_delay()
            if self.vlm_status != 200:
                return httpx.Response(self.vlm_status, json={'error': 'boom'})
            message: dict[str, Any] = {'content': self.vlm_content}
            if self.vlm_reasoning is not None:
                message['reasoning_content'] = self.vlm_reasoning
            return httpx.Response(200, json={'choices': [{'message': message}]})
        raise httpx.ConnectError(f'no network to {host}', request=request)


@dataclass
class Stack:
    api: VlmApi
    items: QueryFakeOpenSearch
    upstream: Upstream
    registry: InMemoryRegistry
    tmp_path: Path
    image_path: str
    seeded: list[str] = field(default_factory=list)

    @property
    def client(self) -> Any:
        return self.api.client

    def seed(self, crop_id: str, **doc: Any) -> dict[str, Any]:
        item: dict[str, Any] = {
            'crop_id': crop_id,
            'image_id': hashlib.md5(crop_id.encode(), usedforsecurity=False).hexdigest(),
            'image_path': self.image_path,
            'bbox_norm': ITEM_BOX,
            'class_id': None,
            'class_name': '',
            'class_source': '',
            'class_validated': False,
            'region_status': 'pending_detection',
            'region_boxes': [],
            'region_count': 0,
            'region_rejected_count': 0,
            'region_revision': 0,
            'region_box_seq': 0,
        }
        item.update(doc)
        self.items.store.setdefault(ITEMS, {})[crop_id] = item
        self.seeded.append(crop_id)
        return item

    def post(self, path: str, **body: Any) -> Any:
        return self.client.post(f'{SCOPED}{path}', json=body)

    def snapshot(self) -> dict[str, Any]:
        """Everything the item store and the config repository hold, for a before/after comparison."""
        memory = memory_config.current()
        return {
            'items': copy.deepcopy(self.items.store),
            'configs': copy.deepcopy(
                {
                    'revisions': {str(d.id): d.revisions for d in memory.docs.values()},
                    'active': memory.active,
                    'events': memory.events,
                    'probes': memory.probes,
                    'state': memory.state,
                }
            ),
        }


class _PictureEngine(FakeDerivedEngine):
    """The fake engine writing real pictures, for the stages that decode a crop."""

    def _write(self, kind: str, name: str, derived: wire.DerivedSpec) -> None:
        buf = io.BytesIO()
        Image.new('RGB', (64, 48), (90, 120, 150)).save(buf, format='JPEG')
        folder = derived_folder(self.store, kind, derived.image_id, derived.project_key)
        (folder / name).write_bytes(buf.getvalue())


def _install_derived_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The photo front over ``tmp_path`` (where ``frame.jpg`` is) and the engine that writes the
    derived files into a store under it: the crops the routes send to the VLM come from there."""
    from _content_fake import PhotoFront

    from src.app.resources import AppResources
    from src.clients import photo_path
    from src.services.curation import derived_files

    store = tmp_path / 'store'
    store.mkdir()
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{store}')
    monkeypatch.setenv('OP_SOURCE_ROOT', str(tmp_path))
    front = PhotoFront(tmp_path)
    monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: front)
    monkeypatch.setattr(derived_files, 'call_engine', _PictureEngine(store))
    monkeypatch.setattr(AppResources, 'frame_engine_pool', object())


def record_of(doc: dict[str, Any], n: int) -> ItemRecord:
    """The typed record of a seeded item document: what ``fetch_test_crops`` reads from the store."""
    crop = uuid.UUID(int=n)
    now = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    state: dict[str, Any] = {f.name: None for f in fields(ItemStateRecord)} | {
        'photo_key': n, 'crop_id': crop, 'bbox': list(doc['bbox_norm']), 'area': 0.64, 'rank': 1,
        'geometry_source': 'detector', 'geometry_revision': 0, 'class_unresolved': False,
        'vlm_suggestion_dismissed': False, 'needs_new_class': False, 'excluded': False,
        'audit_sample': False, 'combine_conflict': False, 'region_seen_seq': 0,
        'geometry_pinned': False, 'created_at': now, 'updated_at': now, 'vlm_class_empty': False,
        'class_id': doc.get('class_id'), 'class_source': doc.get('class_source') or None,
        'label_source': doc.get('label_source') or None,
        'class_validated': bool(doc.get('class_validated')),
        'class_confidence': doc.get('confidence'), 'holdout': bool(doc.get('test_holdout')),
        'region_status': doc.get('region_status'),
        'region_validated': bool(doc.get('region_validated')),
        'region_verifier': doc.get('region_verifier'),
        'region_count': int(doc.get('region_count') or 0),
        'region_rejected_count': int(doc.get('region_rejected_count') or 0),
        'region_revision': int(doc.get('region_revision') or 0),
    }  # fmt: skip
    boxes = tuple(
        BoxRecord(
            box_id=b['box_id'], box_key=None, bbox=list(b['bbox_norm']), state=b['state'],
            score=b.get('score'), detector=b.get('detector'),
            detector_version=b.get('detector_version'), source=b.get('source'),
            bbox_correct=b.get('bbox_correct'), confidence=b.get('confidence'),
            rejection_reason=b.get('rejection_reason'), text=b.get('text'),
            text_source=b.get('text_source'), text_choice=None, text_disagreement=None,
            text_fold=None, ordinal=i, detected_at=None,
        )
        for i, b in enumerate(doc.get('region_boxes') or [], start=1)
    )  # fmt: skip
    return ItemRecord(
        item_key=n, crop_id=crop, photo_key=n, image_id=uuid.UUID(hex=doc['image_id']),
        photo_source=None, class_name=doc.get('class_name') or None,
        state=ItemStateRecord(**state), boxes=boxes,
    )  # fmt: skip


def build_stack(vlm_api: VlmApi, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Stack:
    from curation.conftest import ACTIVE
    from src.routers.curation import config_test as config_test_mod
    from src.services.curation import image_serving

    upstream = Upstream()

    async def serve(_transport: Any, request: httpx.Request) -> httpx.Response:
        return await upstream.handle(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', serve)
    monkeypatch.setattr(
        'src.services.labeling.vlm_pinning.PinnedTransport.handle_async_request', serve
    )
    monkeypatch.setenv('OP_SEGMENTER_URL', SEGMENTER_URL)
    vlm_api.dns['a.vlm.test'] = ['10.0.0.1']

    frame = tmp_path / 'frame.jpg'
    buf = io.BytesIO()
    Image.new('RGB', (400, 300), (90, 120, 150)).save(buf, format='JPEG')
    frame.write_bytes(buf.getvalue())
    monkeypatch.setattr(image_serving, '_configured_roots', lambda config=None: (tmp_path,))

    import src.config.curation_accessors as curation_config_mod

    _install_derived_engine(tmp_path, monkeypatch)
    monkeypatch.setattr(curation_config_mod, '_default_curation_config', None)

    registry = InMemoryRegistry()
    registry.add('widget')
    registry.add('gadget')
    monkeypatch.setattr(config_test_mod, 'get_class_registry', lambda: registry)
    use_registry(registry)

    items = QueryFakeOpenSearch({ITEMS: {}})

    async def fetch_test_crops(crop_ids: list[str]) -> dict[str, StoredCrop]:
        docs = items.store[ITEMS]
        return {
            crop_id: StoredCrop(
                record_of(docs[crop_id], n),
                DerivedPhoto(docs[crop_id]['image_id'], docs[crop_id]['image_path']),
                tuple(docs[crop_id]['bbox_norm']),
            )
            for n, crop_id in enumerate(crop_ids, start=1)
            if crop_id in docs
        }

    monkeypatch.setattr(config_test_mod, 'fetch_test_crops', fetch_test_crops)

    vlm_api.probe_record[0] = good_probe(root='org/a-root')
    vlm_api.ready('ua', base_url=f'http://{VLM_HOST}/v1', model='alias-a')
    assert (
        vlm_api.client.post(f'{ACTIVE}/ua/activate', json={'expected_active': None}).status_code
        == 200
    )
    return Stack(vlm_api, items, upstream, registry, tmp_path, str(frame))


def profile_body(**over: Any) -> dict[str, Any]:
    """A text-free, segmenter-only draft profile (no Triton leg)."""
    from dataclasses import asdict

    from src.config import DetectionProfile

    raw = asdict(DetectionProfile(name='p'))
    raw.pop('name')
    for key, value in raw.items():
        if isinstance(value, frozenset):
            raw[key] = sorted(value)
        elif isinstance(value, tuple):
            raw[key] = list(value)
    raw.update(
        detector_model='',
        text_reader='none',
        text_hint_enabled=False,
        segmenter_text_prompt='wheel',
        region_class_name='wheel',
        display_name='Wheels',
        display_name_singular='Wheel',
        max_regions_per_item=2,
    )
    raw.update(over)
    return raw


def namespace(**kw: Any) -> SimpleNamespace:
    return SimpleNamespace(**kw)
