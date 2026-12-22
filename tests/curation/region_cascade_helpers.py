"""The worker driver shared by the region cascade tests: item seeds and ``_drive_worker`` over a record stand-in."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

from _fake_project_registry import install_static_project_registry
from _image_helpers import make_jpeg
from _region_profile_fixture import register_profile

from curation.derived_boundary import patch_derived_boundary
from curation.vlm_opt_in import project_opts_in_to_env_vlm
from scripts.curation.worker import runner as runner_mod
from scripts.curation.worker.__main__ import parse_args
from src.services.detection.cascade_detect.ocr_recognizer import OcrUnavailableError
from src.services.detection.profile_registry import get_active_region_profile
from src.services.labeling.region_overlay import VlmBoxVerdict
from src.services.labeling.vlm_labeler import VlmLabeler
from src.services.labeling.vlm_models import VlmCombinedReply
from tests._fake_args import stub_attr


if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from curation.record_stand_in import RecordStandIn
    from src.config import DetectionProfile
    from src.services.detection.cascade_detect.candidate import RegionCandidate


CLASS_NAMES = ['sedan', 'chevycar', 'toyotacar', 'pickup']


def _profile() -> DetectionProfile:
    profile = get_active_region_profile()
    assert profile is not None
    return profile


def _chat(content: str) -> dict[str, Any]:
    return {'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}]}


def _labeler(reply: dict[str, Any] | str) -> VlmLabeler:
    lab = VlmLabeler(base_url='http://vlm.invalid/v1', usage_source=None)
    content = reply if isinstance(reply, str) else json.dumps(reply)
    stub_attr(lab, '_post_chat', AsyncMock(return_value=_chat(content)))
    return lab


def _jpeg() -> bytes:
    return make_jpeg(64, 48, (90, 90, 90))


def _combined(**over: Any) -> dict[str, Any]:
    """A realistic combined reply, as the deployment pack asks for it.

    the box-verdict fields (``region_bbox_correct`` / ``region_text``
    / ``region_confidence``) are nested one level down, under
    ``region_boxes: [{"box": 1, ...}]`` -- pass them as flat kwargs here
    (unchanged call sites) and they land on box 1.
    """
    box_overrides = {k: over.pop(k) for k in list(over) if k in _BOX_KEYS}
    reply = {
        'class_id': 1,
        'class_confidence': 'high',
        'region_visible': True,
        'region_boxes': [
            {
                'box': 1,
                'region_bbox_correct': True,
                'region_text': 'DNV20',
                'region_confidence': 'high',
                **box_overrides,
            }
        ],
    }
    reply.update(over)
    return reply


_BOX_KEYS = frozenset({'region_bbox_correct', 'region_text', 'region_confidence'})


def class_group_answer(group: str | None = None) -> Any:
    """An async stand-in for the worker's ``_class_group`` answering ``group`` for every class."""

    async def _answer(_class_name: str) -> str | None:
        return group

    return _answer


def _capture_signal_handler(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    handlers: list[Any] = []

    def _record(_self: Any, _sig: Any, cb: Any, *_a: Any) -> None:
        handlers.append(cb)

    monkeypatch.setattr(
        asyncio.get_event_loop().__class__, 'add_signal_handler', _record, raising=False
    )
    return handlers


def _item(status: str = 'pending_detection') -> dict[str, Any]:
    return {
        'crop_id': 'c1',
        'image_path': '/nonexistent/source.jpg',
        'bbox_norm': [0.1, 0.1, 0.9, 0.9],
        'region_status': status,
        'class_name': 'sedan',
        'group': 'cars',
        'class_source': 'classifier_model',
        'confidence': 0.95,
        'created_at': '2026-09-24T00:00:00+00:00',
    }


def _as_candidate_list(c: RegionCandidate | list[RegionCandidate] | None) -> list[RegionCandidate]:
    """Normalize a ``_drive_worker`` leg input to a list (a test
    can feed 2+ raw candidates per leg, not just 0 or 1)."""
    if c is None:
        return []
    if isinstance(c, list):
        return c
    return [c]


async def _drive_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    record: RecordStandIn,
    primary: RegionCandidate | list[RegionCandidate] | None,
    segmenter: RegionCandidate | list[RegionCandidate] | None,
    reply: VlmCombinedReply,
    visible: bool | None = True,
    combined_side_effect: Any = None,
    visible_side_effect: Any = None,
    until_writes: int = 1,
    until: Any = None,
    on_write: Any = None,
    class_group: Any = None,
    profile_overrides: dict[str, Any] | None = None,
    region_embed_ready: bool = False,
    vlm_active: bool = True,
) -> dict[str, Any]:
    """Run the streaming worker in continuous mode until the item is
    written plus several more polls, then stop it. Returns the mocks.
    ``visible=None``: the visibility pre-filter gives no verdict at all.
    ``combined_side_effect`` / ``visible_side_effect`` replace the VLM
    mocks' fixed answers (called with the crop list). The run stops once
    ``until_writes`` writes landed (or a timeout); ``on_write(n)`` is
    called as the n-th write is seen. ``until(mocks)`` replaces the write count as the stop
    signal, for a run that must write nothing: it ends once the mocks show the retries the test
    asserts, not at the 18 s deadline. ``class_group`` overrides the
    class -> group resolver (default: every class is group-less);
    ``profile_overrides`` re-registers the active profile with those
    dataclass fields replaced (e.g. ``secondary_shape_groups``).

    ``primary`` / ``segmenter`` each take a single :class:`RegionCandidate`,
    ``None``, OR a ``list[RegionCandidate]`` -- a list feeds N raw
    candidates through that leg's ``detect_batch_multi`` / ``segment_multi``
    in one pass, exercising the real multi-box selection/verify/write path
    instead of the single-candidate shape every pre-M8 test used.

    ``region_embed_ready`` (R-M1 re-review fix gate, 2026-09-27): every
    other test leaves this False, which is exactly the pre-existing gap
    the re-review flagged -- ``run()``'s readiness probe
    (``model_residency.is_ready(...)``) finds no engine, so the
    region-embed stage is silently disabled and no
    test here ever drove it. Passing True stubs ``model_residency.is_ready``
    to succeed so a caller can also patch
    ``src.clients.pe_encoder.PEEncoder`` and assert on the REAL written
    ``F.embedding`` / published event, instead of spying on an internal
    helper.
    """
    handlers = _capture_signal_handler(monkeypatch)
    monkeypatch.setenv('OP_REGION_WORKER_METRICS_PORT', '0')
    if profile_overrides:
        register_profile(dataclasses.replace(_profile(), **profile_overrides), default=True)

    pool = MagicMock(initialize=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(
        runner_mod.model_residency, 'is_ready', AsyncMock(return_value=region_embed_ready)
    )
    monkeypatch.setattr(runner_mod, 'open_routed_pool', AsyncMock(return_value=pool))
    monkeypatch.setattr(runner_mod, 'sync_router', AsyncMock())
    record.install(monkeypatch)
    # The worker discovers its projects through the registry; keep that read in-memory too.
    install_static_project_registry(monkeypatch)

    primary_list = _as_candidate_list(primary)
    segmenter_list = _as_candidate_list(segmenter)

    primary_det = MagicMock()
    primary_det.confidence_floor = 0.0
    primary_det.detect_batch_multi = AsyncMock(return_value=[primary_list])
    monkeypatch.setattr(runner_mod, 'RegionDetector', MagicMock(return_value=primary_det))
    ocr = MagicMock()
    # Item/region OCR is not scripted here: a read that raises means "no text read", as before.
    ocr.read_lines = AsyncMock(side_effect=OcrUnavailableError('ocr not scripted'))
    ocr.read_region_lines = AsyncMock(side_effect=OcrUnavailableError('ocr not scripted'))
    ocr.detect_regions = AsyncMock(return_value=[])
    ocr.pick_best_text_region = MagicMock(return_value=None)
    monkeypatch.setattr(runner_mod, 'PaddleOcrTextRecognizer', MagicMock(return_value=ocr))
    patch_derived_boundary(monkeypatch, _jpeg())

    seg = MagicMock(aclose=AsyncMock())
    seg.segment = AsyncMock(return_value=segmenter_list[0] if segmenter_list else None)
    seg.segment_multi = AsyncMock(return_value=segmenter_list)
    monkeypatch.setattr(runner_mod, 'SegmenterClient', MagicMock(return_value=seg))

    vlm = MagicMock(aclose=AsyncMock())
    vlm.class_names = []
    vlm.label_combined_batch = AsyncMock(
        side_effect=combined_side_effect or (lambda crops, **_kw: {c.crop_id: reply for c in crops})
    )
    vlm.region_visible_batch = AsyncMock(
        side_effect=visible_side_effect
        or (lambda crops, **_kw: {} if visible is None else {c.crop_id: visible for c in crops})
    )
    vlm_cls = MagicMock(return_value=vlm)
    monkeypatch.setattr(runner_mod, 'build_vlm_labeler', vlm_cls)
    # Stage A resolves the class group through the process-wide registry
    # singleton; without this the test depends on another test having
    # loaded it first.
    monkeypatch.setattr(
        'scripts.curation.worker.state._class_group', class_group or class_group_answer()
    )

    monkeypatch.setenv('OP_VLM_URL', 'http://vlm.invalid:8000')
    if vlm_active:
        project_opts_in_to_env_vlm(monkeypatch)
    args = parse_args(
        [
            '--frame-engine=frame_engine.invalid:8001',
            '--segmenter-url=http://seg.invalid:8000',
            '--continuous',
            '--poll-interval=0.01',
            '--batch-size=4',
            '--concurrency=2',
        ]
    )

    async def _stopper() -> None:
        # This used to be a FIXED 500 x 10ms iteration budget -- a ~5s nominal wall-clock allowance assuming
        # each `asyncio.sleep(0.01)` returns close to schedule. The actual
        # cause of the flake is plain wall-clock variance against that
        # fixed ~5s budget, not individual sleeps somehow running long
        # (a slower `asyncio.sleep(0.01)` makes 500 iterations take MORE
        # wall time, not less, so that direction was never the problem).
        # Under load (e.g. full-suite xdist runs sharing CPU across many
        # parallel workers), THIS test's own actual work -- the worker's
        # producer polls plus 6 real combined-VLM round trips across 2
        # write cycles -- can simply take longer in wall-clock terms than
        # a fixed ~5s allowance, independent of how the budget is framed;
        # an observed ~1/12 failure rate standalone confirmed it (0/12
        # with a generous budget). Switched to a deadline on the event
        # loop's own monotonic clock: 18s gives ~7x headroom over the
        # measured ~2.66s single-attempt latency, so CPU contention costs
        # wall-clock slack against a generous ceiling instead of a
        # marginal iteration count.
        seen = 0
        deadline = asyncio.get_running_loop().time() + 18.0
        while asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
            while seen < len(record.writes):
                seen += 1
                if on_write is not None:
                    on_write(seen)
            if until is not None:
                if until(mocks):
                    break
            elif seen >= until_writes:
                break
        # Keep polling well past the write so a lagged re-fetch would show.
        await asyncio.sleep(0.6)
        handlers[0]()

    mocks = {'primary': primary_det, 'seg': seg, 'vlm': vlm, 'vlm_cls': vlm_cls}
    stopper = asyncio.create_task(_stopper())
    rc = await asyncio.wait_for(runner_mod.run(args), timeout=30)
    await stopper
    assert rc == 0
    return mocks


def _accept(text: str = 'DNV20') -> VlmCombinedReply:
    return VlmCombinedReply(
        img_id='c1',
        region_visible=True,
        region_boxes=[VlmBoxVerdict(box=1, bbox_correct=True, confidence='high', text_reply=text)],
    )
