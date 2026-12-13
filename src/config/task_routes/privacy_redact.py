"""Task routes of the burned copies (plan 15 sections 4.10 and 4.11)."""

from __future__ import annotations

from src.config.queue import TaskQueues


ROUTES: dict[str, str] = {
    'op.privacy_redact.run': TaskQueues.LIBRARY,
    'op.outbound_sweep.run': TaskQueues.LIBRARY,
    'op.privacy_video_burn.run': TaskQueues.MEDIA_TRANSCODE,
}
