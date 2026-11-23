/**
 * The library's video routes (`{prefix}/library/videos/...`): one video, its route on the map, the
 * videos recorded along a track, and the playback plan with the request that starts a prepared
 * version. Wire models are the generated `contracts/ts/libraryWire.ts`. The bytes themselves
 * (`file`, `remux`, `hls/...`) are never fetched here: the player requests the served `url`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  MediaTrashResponse,
  PlaybackPlan,
  PlaybackQuery,
  PlaybackRequest,
  TrackVideos,
  VideoDetail,
  VideoTrack,
} from '$contracts/ts/libraryWire';

const JSON_HEADERS = { 'content-type': 'application/json' };

const id = encodeURIComponent;

/** One page of the videos along a track is at most this many (`TrackVideosQuery.limit`). */
export const TRACK_VIDEOS_LIMIT = 100;

/** `GET {L}/videos/{video_id}` */
export function getVideo(videoId: string, signal?: AbortSignal): Promise<VideoDetail> {
  return apiFetch<VideoDetail>(`${scoped()}/library/videos/${id(videoId)}`, {}, signal);
}

/** `GET {L}/videos/{video_id}/track`: the route in the video's own time, in segments. */
export function getVideoTrack(
  videoId: string,
  signal?: AbortSignal,
): Promise<VideoTrack> {
  return apiFetch<VideoTrack>(
    `${scoped()}/library/videos/${id(videoId)}/track`,
    {},
    signal,
  );
}

/** `GET {L}/tracks/{track_id}/videos`: the videos recorded along a track, by start time. */
export function getTrackVideos(
  trackId: string,
  query: { cursor: string | null },
  signal?: AbortSignal,
): Promise<TrackVideos> {
  return apiFetch<TrackVideos>(
    `${scoped()}/library/tracks/${id(trackId)}/videos${qs({
      ...query,
      limit: TRACK_VIDEOS_LIMIT,
    })}`,
    {},
    signal,
  );
}

/** `GET {L}/videos/{video_id}/playback`: what to play for what this browser can play; writes nothing. */
export function getPlayback(
  videoId: string,
  query: PlaybackQuery,
  signal?: AbortSignal,
): Promise<PlaybackPlan> {
  return apiFetch<PlaybackPlan>(
    `${scoped()}/library/videos/${id(videoId)}/playback${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `POST {L}/videos/{video_id}/playback`: starts or joins the preparation of one mode. */
export function postPlayback(
  videoId: string,
  body: PlaybackRequest,
  signal?: AbortSignal,
): Promise<PlaybackPlan> {
  return apiFetch<PlaybackPlan>(
    `${scoped()}/library/videos/${id(videoId)}/playback`,
    { method: 'POST', headers: JSON_HEADERS, body: JSON.stringify(body) },
    signal,
  );
}

/** `POST {L}/videos/trash` or `/videos/restore`: move videos to or out of the trash as one operation. */
export function moveVideos(ids: string[], trash: boolean): Promise<MediaTrashResponse> {
  return moveMedia('videos', ids, trash);
}

/** `POST {L}/tracks/trash` or `/tracks/restore`: the same for GPX tracks (a track read from a video
 *  goes with its video: `422 embedded_track`). */
export function moveTracks(ids: string[], trash: boolean): Promise<MediaTrashResponse> {
  return moveMedia('tracks', ids, trash);
}

function moveMedia(
  resource: 'videos' | 'tracks',
  ids: string[],
  trash: boolean,
): Promise<MediaTrashResponse> {
  return apiFetch<MediaTrashResponse>(
    `${scoped()}/library/${resource}/${trash ? 'trash' : 'restore'}`,
    {
      method: 'POST',
      headers: JSON_HEADERS,
      body: JSON.stringify({ ids, dry_run: false }),
    },
  );
}
