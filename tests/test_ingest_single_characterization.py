"""Pins ``VisualSearchService.ingest_image`` across its branches: the response, what is
handed to OpenSearch (global/box documents, faces), which pipelines run for each flag
combination, and the failure paths.

The golden file was captured from the implementation before ``ingest_image`` was
decomposed; the lane that moved the pictures to the frame engine changed only what the engine
call changes (one call instead of three clients, the zero vector at the core encoder's width, a
detection count only when detection ran). The engine call, OpenSearch and the index writes are
scripted fakes; the hash is the real imohash of the scripted bytes.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import imohash
import numpy as np
import pytest
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError

from src.domain.content_ref import ContentRef
from src.services.visual_search import VisualSearchService
from src.utils.upstream_errors import UpstreamError
from tests._engine_fake import ScriptedProducts, install_scripted


GOLDEN = Path(__file__).parent / 'golden' / 'ingest_single_golden.json'
DATA = b'single-image-bytes'


def _hash(data: bytes) -> str:
    return imohash.hashfileobject(io.BytesIO(data)).hex()


YOLO: dict[str, Any] = {
    'num_dets': 2,
    'image_embedding': [3.0, 4.0],
    'box_embeddings': [[0.5, 0.5], [0.1, 0.9]],
    'normalized_boxes': [[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.6, 0.6]],
    'classes': [2, 0],
    'scores': [0.9, 0.8],
    'image_width': 640,
    'image_height': 480,
}


def _faces(n: int, *, numpy: bool = False, drop: str | None = None) -> dict[str, Any]:
    box = np.array([0.1, 0.1, 0.2, 0.2]) if numpy else [0.1, 0.1, 0.2, 0.2]
    out: dict[str, Any] = {
        'num_faces': n,
        'face_embeddings': [[0.1, 0.2]] * n,
        'face_boxes': [box] * n,
        'face_scores': [0.99] * n,
        'face_quality': [0.7] * n,
        'face_landmarks': [np.ones(10) if numpy else [1.0] * 10] * n,
    }
    if drop:
        out[drop] = out[drop][: n - 1]
    return out


OCR_RESULT = {
    'status': 'success',
    'num_texts': 2,
    'texts': ['AB', 'CD'],
    'boxes': [[1, 2, 3, 4]] * 2,
    'boxes_normalized': [[0.1, 0.1, 0.2, 0.2]] * 2,
    'det_scores': [0.9, 0.9],
    'rec_scores': [0.8, 0.8],
}

SCENARIOS: dict[str, dict[str, Any]] = {
    'full': {'faces': _faces(2)},
    'duplicate_found': {'existing': True},
    'duplicate_ignored_when_not_skipping': {'existing': True, 'kwargs': {'skip_duplicates': False}},
    'content_store_raises': {'content_raises': True},
    'stored_row_without_document': {'existing': True, 'orphans': True},
    'image_id_already_holds_other_bytes': {'taken': True},
    'detection_only': {
        'kwargs': {'enable_clip': False, 'enable_faces': False, 'enable_ocr': False},
    },
    'clip_only': {
        'kwargs': {'enable_detection': False, 'enable_faces': False, 'enable_ocr': False},
    },
    'faces_only': {
        'faces': _faces(2),
        'kwargs': {'enable_detection': False, 'enable_clip': False, 'enable_ocr': False},
    },
    'nothing_enabled': {
        'kwargs': {
            'enable_detection': False,
            'enable_clip': False,
            'enable_faces': False,
            'enable_ocr': False,
        },
    },
    'no_detections': {'yolo': {**YOLO, 'num_dets': 0}},
    'metadata_and_path': {'kwargs': {'metadata': {'k': 'v'}, 'image_path': '/p/x.jpg'}},
    'faces_numpy': {'faces': _faces(2, numpy=True)},
    'faces_short_scores_and_quality': {'faces': _faces(3, drop='face_scores')},
    'faces_short_quality': {'faces': _faces(3, drop='face_quality')},
    'faces_short_landmarks_skips_that_face': {'faces': _faces(2, drop='face_landmarks')},
    'face_with_empty_embedding': {
        'faces': {**_faces(2), 'face_embeddings': [[], [0.1, 0.2]]},
    },
    'face_index_raises_for_one': {'faces': _faces(3), 'face_index_fail': ['id-1_face_1']},
    'global_index_fails': {'ingest': {'global': False, 'vehicles': 0, 'people': 0, 'skipped': 0}},
    'ingest_errors_reported': {
        'ingest': {
            'global': True,
            'vehicles': 1,
            'people': 0,
            'skipped': 1,
            'errors': ['Global: x'],
        },
    },
    'near_duplicate_disabled': {'kwargs': {'detect_near_duplicates': False}},
    'near_duplicate_candidates': {'neighbours': ['old-x', 'old-y']},
    'pending_write_raises': {'pending_raises': True},
    'ocr_finds_text': {'ocr': OCR_RESULT},
    'ocr_no_text': {'ocr': {'status': 'success', 'num_texts': 0}},
    'ocr_disabled': {'ocr': OCR_RESULT, 'kwargs': {'enable_ocr': False}},
    'detector_fails': {'engine_fails': True},
    'face_stage_fails': {'faces_error': 'faces_failed'},
    'opensearch_ingest_raises': {'ingest_raises': True},
}


class FakeOpenSearch:
    def __init__(self, sc: dict[str, Any]) -> None:
        self.sc = sc
        self.calls: list[tuple[str, Any]] = []
        self.client = self

    async def msearch(self, body: list[dict[str, Any]]) -> dict[str, Any]:
        """The candidate lookup finds the scripted neighbours (cosine 1.0 with the scripted vector
        direction; the vector is normalised by the lookup)."""
        self.calls.append(('msearch', len(body) // 2))
        vector = self.sc.get('yolo', YOLO).get('image_embedding') or [1.0]
        hit = [
            {'_id': n, '_score': 1.0, '_source': {'global_embedding': vector}}
            for n in self.sc.get('neighbours', [])
        ]
        return {'responses': [{'hits': {'hits': hit}} for _ in body[::2]]}

    async def mget(self, index: str, body: dict[str, Any], **kw: Any) -> dict[str, Any]:
        """The holder's document: found, unless the scenario left a row without its document."""
        self.calls.append(('mget', {'index': index, 'ids': body['ids'], **kw}))
        return {'docs': [{'_id': i, 'found': not self.sc.get('orphans')} for i in body['ids']]}

    async def ingest_image(self, **kw: Any) -> dict[str, Any]:
        self.calls.append(('ingest_image', kw))
        if self.sc.get('ingest_raises'):
            msg = 'index down'
            raise RuntimeError(msg)
        return self.sc.get(
            'ingest', {'global': True, 'vehicles': 1, 'people': 1, 'skipped': 0, 'errors': []}
        )

    async def index_face(self, **kw: Any) -> None:
        self.calls.append(('index_face', kw))
        if kw['face_id'] in self.sc.get('face_index_fail', []):
            raise OpenSearchConnectionError('N/A', 'face index down', OSError('refused'))

    async def index_ocr_results(self, **kw: Any) -> None:
        self.calls.append(('index_ocr_results', kw))


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {'ndarray': value.tolist()}
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


async def run_scenario(
    name: str, monkeypatch: pytest.MonkeyPatch, pending_calls: Any, content_rows: Any
) -> dict[str, Any]:
    sc = SCENARIOS[name]
    opensearch = FakeOpenSearch(sc)
    engine: ScriptedProducts = install_scripted(
        monkeypatch,
        {
            DATA: {
                'yolo': sc.get('yolo', YOLO),
                'face': sc.get('faces', _faces(0)),
                'ocr': sc.get('ocr', {'status': 'success', 'num_texts': 0}),
            }
        },
        fail={DATA: UpstreamError('frame_engine', 'detect_failed')}
        if sc.get('engine_fails')
        else None,
        faces_error={DATA: sc['faces_error']} if 'faces_error' in sc else None,
    )
    if sc.get('existing'):
        content_rows.core_rows[_hash(DATA)] = ('old-1', '/old.jpg', None)
    if sc.get('taken'):
        content_rows.core_rows['taken'] = ('id-1', '/taken', ContentRef.of_bytes(b'other bytes'))
    if sc.get('content_raises'):

        async def down(_entries: Any) -> Any:
            msg = 'database down'
            raise RuntimeError(msg)

        monkeypatch.setattr('src.services.near_duplicates.content_key.resolve_many_core', down)
    svc = VisualSearchService.__new__(VisualSearchService)
    svc.opensearch = opensearch  # type: ignore[assignment]
    svc.inference = None  # type: ignore[assignment]
    if sc.get('pending_raises'):

        async def refuse(_ids: Any, _reason: str) -> int:
            msg = 'database down'
            raise RuntimeError(msg)

        monkeypatch.setattr('src.services.near_duplicates.core_pending.record_pending', refuse)
    result = await svc.ingest_image(DATA, 'id-1', **sc.get('kwargs', {}))
    return _plain(
        {
            'result': result,
            'opensearch': opensearch.calls,
            'pending': pending_calls.calls,
            'content_rows': sorted((v[0], v[1]) for v in content_rows.core_rows.values()),
            'engine_calls': [asked for _, asked in engine.calls],
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('name', sorted(SCENARIOS))
async def test_ingest_image_matches_golden(
    name: str, monkeypatch: pytest.MonkeyPatch, pending_calls: Any, content_rows: Any
) -> None:
    got = await run_scenario(name, monkeypatch, pending_calls, content_rows)
    assert got == json.loads(GOLDEN.read_text())[name]


def test_golden_file_has_exactly_the_scenarios() -> None:
    assert set(json.loads(GOLDEN.read_text())) == set(SCENARIOS)


def test_scripted_hash_is_the_real_imohash() -> None:
    golden = json.loads(GOLDEN.read_text())
    assert golden['full']['result']['imohash'] == _hash(DATA)
