"""V-1 (fresh-start E2E findings 2026-09-25, coordinator visual review):
serving the region-drain stall cause.

The "unavailable since" timestamp is kept in the project's ``region_dependency_health`` marker
(``project_state``), so it is stable across ``api --workers`` processes and repeated polls,
rather than resetting to "just now" every time.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from src.config import DetectionProfile
from src.services.curation import region_dependency_health as rdh
from src.utils.upstream_errors import UpstreamError


pytest_plugins = ['_records_world']
pytestmark = pytest.mark.db


def _profile(**overrides: object) -> DetectionProfile:
    defaults: dict[str, Any] = {'name': 'test', 'detector_model': 'det_v1'}
    defaults.update(overrides)
    return DetectionProfile(**defaults)


async def _index(*entries: tuple[str, str]) -> list[dict[str, str]]:
    return [{'name': name, 'state': state} for name, state in entries]


class TestNoActiveProfile:
    @pytest.mark.asyncio
    async def test_empty_detector_model_means_nothing_to_check(self, session) -> None:
        """No active region profile (the off/neutral case) must report
        no dependencies at all -- not a false 'unavailable'."""

        async def _boom() -> list[dict[str, str]]:
            msg = 'must not be called when there is no active profile'
            raise AssertionError(msg)

        result = await rdh.check_region_dependencies(session, _boom, _profile(detector_model=''))
        assert result == []


class TestReadyDependencies:
    @pytest.mark.asyncio
    async def test_detector_and_segmenter_both_ready(self, session) -> None:
        """The segmenter is checked via its own HTTP health endpoint, not
        the model repository index -- SAM 3 (or whatever's configured)
        never appears in that index, so it must not need to for this to
        report ready (V-1 follow-up)."""

        async def _idx() -> list[dict[str, str]]:
            return await _index(('det_v1', 'READY'))

        async def _segmenter_ok() -> tuple[bool, str]:
            return True, 'http://segmenter:8000/health loaded=true'

        results = await rdh.check_region_dependencies(
            session, _idx, _profile(segmenter_name='sam3'), check_segmenter_health=_segmenter_ok
        )

        assert {r.model for r in results} == {'det_v1', 'sam3'}
        assert all(r.ready for r in results)
        assert all(r.unavailable_since is None for r in results)

    @pytest.mark.asyncio
    async def test_a_detector_that_loads_on_its_next_use_does_not_stall_the_queue(
        self, session
    ) -> None:
        async def _idx() -> list[dict[str, str]]:
            row = {'name': 'det_v1', 'version': '1', 'state': 'UNAVAILABLE', 'reason': 'unloaded'}
            return [row]

        results = await rdh.check_region_dependencies(session, _idx, _profile(segmenter_name=''))
        [det] = results
        assert det.ready is True
        assert det.unavailable_since is None
        assert 'next use' in det.detail
        assert rdh.stall_reason(results, pending_detection=5) is None


class TestUnavailableDependencies:
    @pytest.mark.asyncio
    async def test_model_missing_from_repository_index(self, session) -> None:
        async def _idx() -> list[dict[str, str]]:
            return []

        t0 = datetime(2026, 1, 1, tzinfo=UTC)
        results = await rdh.check_region_dependencies(
            session, _idx, _profile(segmenter_name=''), now=t0
        )

        [det] = results
        assert det.role == 'detector'
        assert det.ready is False
        assert det.unavailable_since == t0.isoformat()
        assert 'never loaded' in det.detail

    @pytest.mark.asyncio
    async def test_model_present_but_not_ready(self, session) -> None:
        async def _idx() -> list[dict[str, str]]:
            return await _index(('det_v1', 'UNAVAILABLE'))

        results = await rdh.check_region_dependencies(session, _idx, _profile(segmenter_name=''))
        [det] = results
        assert det.ready is False
        assert 'UNAVAILABLE' in det.detail

    @pytest.mark.asyncio
    async def test_unavailable_since_is_stable_across_polls(self, session) -> None:
        """The timestamp must be the FIRST time it was seen unavailable,
        not the current poll's time on every call."""

        async def _idx() -> list[dict[str, str]]:
            return []

        t0 = datetime(2026, 1, 1, tzinfo=UTC)
        first = await rdh.check_region_dependencies(session, _idx, _profile(), now=t0)
        second = await rdh.check_region_dependencies(
            session, _idx, _profile(), now=t0 + timedelta(minutes=5)
        )

        assert first[0].unavailable_since == t0.isoformat()
        assert second[0].unavailable_since == t0.isoformat()  # unchanged

    @pytest.mark.asyncio
    async def test_recovering_clears_the_persisted_since_timestamp(self, session) -> None:
        t0 = datetime(2026, 1, 1, tzinfo=UTC)

        async def _down() -> list[dict[str, str]]:
            return []

        async def _up() -> list[dict[str, str]]:
            return await _index(('det_v1', 'READY'))

        await rdh.check_region_dependencies(session, _down, _profile(), now=t0)
        recovered = await rdh.check_region_dependencies(
            session, _up, _profile(), now=t0 + timedelta(minutes=1)
        )
        assert recovered[0].ready is True
        assert recovered[0].unavailable_since is None

        # And a later outage starts a fresh "since", not the old one.
        later_down = await rdh.check_region_dependencies(
            session, _down, _profile(), now=t0 + timedelta(hours=1)
        )
        assert later_down[0].unavailable_since == (t0 + timedelta(hours=1)).isoformat()

    @pytest.mark.asyncio
    async def test_frame_engine_itself_unreachable_reports_detector_down(self, session) -> None:
        """The segmenter dependency is independent of the frame engine -- a frame engine
        outage must only affect the detector's status, not fabricate a
        segmenter failure via the wrong subsystem."""

        async def _boom() -> list[dict[str, str]]:
            raise UpstreamError('frame_engine', 'engine_unavailable')

        async def _segmenter_ok() -> tuple[bool, str]:
            return True, 'loaded=true'

        results = await rdh.check_region_dependencies(
            session, _boom, _profile(segmenter_name='sam3'), check_segmenter_health=_segmenter_ok
        )
        by_role = {r.role: r for r in results}
        assert by_role['detector'].ready is False
        assert 'repository index unavailable' in by_role['detector'].detail
        assert by_role['segmenter'].ready is True

    @pytest.mark.asyncio
    async def test_segmenter_down_reports_unavailable_independent_of_frame_engine(
        self, session
    ) -> None:
        """Segmenter health check failing must not need the model
        repository index to say so (V-1 follow-up: this used to look the
        segmenter up in the frame engine's index, which it never appears in)."""

        async def _idx() -> list[dict[str, str]]:
            return await _index(('det_v1', 'READY'))

        async def _segmenter_down() -> tuple[bool, str]:
            return False, 'http://segmenter:8000/health unreachable: connection refused'

        results = await rdh.check_region_dependencies(
            session, _idx, _profile(segmenter_name='sam3'), check_segmenter_health=_segmenter_down
        )
        by_role = {r.role: r for r in results}
        assert by_role['detector'].ready is True
        assert by_role['segmenter'].ready is False
        assert by_role['segmenter'].unavailable_since is not None
        assert 'unreachable' in by_role['segmenter'].detail

    @pytest.mark.asyncio
    async def test_segmenter_healthy_clears_stall_reason(self, session) -> None:
        async def _idx() -> list[dict[str, str]]:
            return await _index(('det_v1', 'READY'))

        async def _segmenter_ok() -> tuple[bool, str]:
            return True, 'loaded=true'

        results = await rdh.check_region_dependencies(
            session, _idx, _profile(segmenter_name='sam3'), check_segmenter_health=_segmenter_ok
        )
        assert rdh.stall_reason(results, pending_detection=42) is None

    @pytest.mark.asyncio
    async def test_segmenter_down_names_it_in_stall_reason(self, session) -> None:
        async def _idx() -> list[dict[str, str]]:
            return await _index(('det_v1', 'READY'))

        async def _segmenter_down() -> tuple[bool, str]:
            return False, 'not loaded'

        results = await rdh.check_region_dependencies(
            session, _idx, _profile(segmenter_name='sam3'), check_segmenter_health=_segmenter_down
        )
        reason = rdh.stall_reason(results, pending_detection=7)
        assert reason is not None
        assert 'segmenter (sam3)' in reason

    @pytest.mark.asyncio
    async def test_frame_engine_detector_missing_is_named_in_stall_reason(self, session) -> None:
        async def _idx() -> list[dict[str, str]]:
            return []

        results = await rdh.check_region_dependencies(session, _idx, _profile(segmenter_name=''))
        reason = rdh.stall_reason(results, pending_detection=5)
        assert reason is not None
        assert 'detector (det_v1)' in reason

    @pytest.mark.asyncio
    async def test_default_segmenter_health_checker_reports_unconfigured(
        self, session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No OP_SEGMENTER_URL/OP_SEGMENTER_URLS configured must be a clear,
        specific unavailable detail, not an opaque connection error."""
        monkeypatch.delenv('OP_SEGMENTER_URL', raising=False)
        monkeypatch.delenv('OP_SEGMENTER_URLS', raising=False)

        async def _idx() -> list[dict[str, str]]:
            return await _index(('det_v1', 'READY'))

        results = await rdh.check_region_dependencies(
            session, _idx, _profile(segmenter_name='sam3')
        )
        by_role = {r.role: r for r in results}
        assert by_role['segmenter'].ready is False
        assert by_role['segmenter'].detail == (
            'No segmenter is set up. Ask whoever runs this installation to set one up.'
        )


class TestStallReason:
    def test_none_when_nothing_pending(self) -> None:
        deps = [rdh.RegionDependencyStatus('detector', 'det_v1', False, '2026-01-01', 'down')]
        assert rdh.stall_reason(deps, pending_detection=0) is None

    def test_none_when_everything_is_ready(self) -> None:
        deps = [rdh.RegionDependencyStatus('detector', 'det_v1', True, None, 'READY')]
        assert rdh.stall_reason(deps, pending_detection=50) is None

    def test_names_the_down_dependency_and_since_when_pending(self) -> None:
        deps = [
            rdh.RegionDependencyStatus(
                'segmenter', 'sam3', False, '2026-09-25T14:02:11+00:00', 'not loaded'
            )
        ]
        reason = rdh.stall_reason(deps, pending_detection=3516)
        assert reason is not None
        assert '3516' in reason
        assert 'segmenter (sam3)' in reason
        assert '2026-09-25T14:02:11+00:00' in reason


class TestSegmenterOnlyMode:
    """A profile's detector_model may not ship (the public plate example names
    one nothing provides). The cascade then falls through to the segmenter,
    so a missing detector with a healthy segmenter is not a stall."""

    def test_missing_detector_with_ready_segmenter_is_not_a_stall(self) -> None:
        deps = [
            rdh.RegionDependencyStatus('detector', 'det_v1', False, '2026-09-25', 'missing'),
            rdh.RegionDependencyStatus('segmenter', 'sam3', True, None, 'loaded=true'),
        ]
        assert rdh.stall_reason(deps, pending_detection=3508) is None

    def test_both_down_names_both(self) -> None:
        deps = [
            rdh.RegionDependencyStatus('detector', 'det_v1', False, '2026-09-25', 'missing'),
            rdh.RegionDependencyStatus('segmenter', 'sam3', False, '2026-09-25', 'not loaded'),
        ]
        reason = rdh.stall_reason(deps, pending_detection=10)
        assert reason is not None
        assert 'detector (det_v1)' in reason
        assert 'segmenter (sam3)' in reason


class TestSegmenterOnlyProfile:
    @pytest.mark.asyncio
    async def test_a_down_segmenter_gives_a_stall_reason_without_a_detector(self, session) -> None:
        """Found live: a segmenter-only profile reported no dependencies, so
        ``stall_reason`` stayed null while the segmenter was down."""

        async def _never() -> list[dict[str, str]]:
            msg = 'there is no detector to look up'
            raise AssertionError(msg)

        async def _down() -> tuple[bool, str]:
            return False, 'connection refused'

        profile = _profile(detector_model='', segmenter_text_prompt='a thing')
        deps = await rdh.check_region_dependencies(
            session, _never, profile, check_segmenter_health=_down
        )
        assert [(d.role, d.ready) for d in deps] == [('segmenter', False)]
        reason = rdh.stall_reason(deps, pending_detection=4)
        assert reason is not None
        assert 'segmenter' in reason
