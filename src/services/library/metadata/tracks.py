"""Storing GPS tracks under the project's location policy, and how a track is named on the wire.

A track is one segment of a file (a video's embedded track, a GPX ``trkseg``). ``drop`` stores no
point, so no row (the table has no ``drop`` value): only the file's ``has_track`` says there was one. ``store_coarse`` stores one point
per 30 seconds, rounded (:func:`~src.domain.gps_track.apply_track_policy`). Points are numbered from 0
in time order once the policy has chosen them, so a row's ``n_points - 1`` is its last ``seq``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos.library_tracks import NewPoint, NewTrack, delete_file_segments, insert_track
from src.db.repos.library_videos import delete_embedded_tracks
from src.domain.gps_track import apply_track_policy, summarise


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.gps_track import TrackFix


def kept_segments(segments: Sequence[Sequence[TrackFix]], policy: str) -> list[list[TrackFix]]:
    """The segments the policy lets the project keep, an emptied one left out."""
    kept = [apply_track_policy(segment, policy) for segment in segments]
    return [segment for segment in kept if segment]


async def store_segments(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    source_kind: str,
    video_key: int | None,
    file_name: str,
    device: str | None,
    segments: Sequence[Sequence[TrackFix]],
    policy: str,
) -> int:
    """Replace what an earlier read of this file stored by ``segments`` under ``policy``; the rows
    written. A video's earlier tracks are those of its ``video_key``; a GPX file's are the segments
    of the same file name and start."""
    kept = kept_segments(segments, policy)
    if source_kind == 'video_embedded':
        if video_key is None:
            msg = 'an embedded track belongs to a video'
            raise ValueError(msg)
        await delete_embedded_tracks(session, video_key)
    else:
        await delete_file_segments(
            session,
            project_id,
            source_kind=source_kind,
            file_name=file_name,
            start_utcs=[segment[0].t_utc for segment in kept],
        )
    for segment in kept:
        summary = summarise(segment)
        await insert_track(
            session,
            project_id,
            NewTrack(
                source_kind=source_kind,
                video_key=video_key,
                file_name=file_name,
                device=device,
                start_utc=summary.start_utc,
                end_utc=summary.end_utc,
                n_points=summary.n_points,
                bbox=summary.bbox,
                simplified=summary.simplified,
                policy_applied=policy,
            ),
            [
                NewPoint(f.t_utc, f.lat, f.lon, f.alt_m, f.speed_mps, f.heading_deg, f.t_media_s)
                for f in segment
            ],
        )
    return len(kept)
