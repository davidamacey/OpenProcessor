/**
 * The library's video routes (`{prefix}/library/videos/...`): one video, its route on the map, the
 * moments a search matched and the people seen in it, the videos recorded along a track, the
 * playback plan with the request that starts a prepared version, and the tracks' trash (a video
 * goes to the trash as a photo does), and the analysis of videos again with the tasks asked for. Wire models are the generated
 * `contracts/ts/libraryWire.ts`. The bytes themselves (`file`, `remux`, `hls/...`) are never
 * fetched here: the player requests the served `url`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  MediaTrashResponse,
  MotionPlayback,
  PlaybackPlan,
  PlaybackQuery,
  PlaybackRequest,
  TrackVideos,
  VideoAnalysePreview,
  VideoAnalyseRequest,
  VideoAnalyseSkipped,
  VideoAnalyseStarted,
  VideoDetail,
  VideoMoments,
  VideoPeople,
  VideoPlates,
  VideoRedaction,
  VideoTrack,
} from '$contracts/ts/libraryWire';

const id = encodeURIComponent;

/** One page of the videos along a track is at most this many (`TrackVideosQuery.limit`). */
export const TRACK_VIDEOS_LIMIT = 100;

/** `GET {L}/videos/{image_id}` */
export function getVideo(imageId: string, signal?: AbortSignal): Promise<VideoDetail> {
  return apiFetch<VideoDetail>(`${scoped()}/library/videos/${id(imageId)}`, {}, signal);
}

/** `GET {L}/videos/{image_id}/track`: the route in the video's own time, in segments. */
export function getVideoTrack(
  imageId: string,
  signal?: AbortSignal,
): Promise<VideoTrack> {
  return apiFetch<VideoTrack>(
    `${scoped()}/library/videos/${id(imageId)}/track`,
    {},
    signal,
  );
}

/** `GET {L}/videos/{image_id}/redaction?from_s=`: one page of the blur and cover spans the player
 *  draws while the video plays; `next_from_s` is the `from_s` of the next page. */
export function getVideoRedaction(
  imageId: string,
  fromS: number,
  signal?: AbortSignal,
): Promise<VideoRedaction> {
  return apiFetch<VideoRedaction>(
    `${scoped()}/library/videos/${id(imageId)}/redaction${qs({ from_s: fromS })}`,
    {},
    signal,
  );
}

/** `GET {L}/videos/{image_id}/moments?q=`: the spans of this video the words match, best first. */
export function getVideoMoments(
  imageId: string,
  q: string,
  signal?: AbortSignal,
): Promise<VideoMoments> {
  return apiFetch<VideoMoments>(
    `${scoped()}/library/videos/${id(imageId)}/moments${qs({ q })}`,
    {},
    signal,
  );
}

/** `GET {L}/videos/{image_id}/people`: the people seen in this video, with the spans. */
export function getVideoPeople(
  imageId: string,
  signal?: AbortSignal,
): Promise<VideoPeople> {
  return apiFetch<VideoPeople>(
    `${scoped()}/library/videos/${id(imageId)}/people`,
    {},
    signal,
  );
}

/** `GET {L}/videos/{image_id}/plates`: the plates read in this video, by track, with the
 *  second to seek to. 400 `plate_text_off` while plate reading is off. */
export function getVideoPlates(
  imageId: string,
  signal?: AbortSignal,
): Promise<VideoPlates> {
  return apiFetch<VideoPlates>(
    `${scoped()}/library/videos/${id(imageId)}/plates`,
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

/** `GET {L}/videos/{image_id}/playback`: what to play for what this browser can play; writes nothing. */
export function getPlayback(
  imageId: string,
  query: PlaybackQuery,
  signal?: AbortSignal,
): Promise<PlaybackPlan> {
  return apiFetch<PlaybackPlan>(
    `${scoped()}/library/videos/${id(imageId)}/playback${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `POST {L}/videos/{image_id}/playback`: starts or joins the preparation of one mode. */
export function postPlayback(
  imageId: string,
  body: PlaybackRequest,
  signal?: AbortSignal,
): Promise<PlaybackPlan> {
  return apiFetch<PlaybackPlan>(
    `${scoped()}/library/videos/${id(imageId)}/playback`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
}

/** `GET {L}/photos/{image_id}/motion/playback`: the same plan for a Live or motion photo's clip, with its probes. */
export function getMotionPlayback(
  imageId: string,
  query: PlaybackQuery,
  signal?: AbortSignal,
): Promise<MotionPlayback> {
  return apiFetch<MotionPlayback>(
    `${scoped()}/library/photos/${id(imageId)}/motion/playback${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `POST {L}/photos/{image_id}/motion/playback`: starts or joins the preparation of the clip's copy. */
export function postMotionPlayback(
  imageId: string,
  body: PlaybackRequest,
  signal?: AbortSignal,
): Promise<MotionPlayback> {
  return apiFetch<MotionPlayback>(
    `${scoped()}/library/photos/${id(imageId)}/motion/playback`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
}

/** `POST {L}/tracks/trash` or `/tracks/restore`: the same for GPX tracks (a track read from a video
 *  goes with its video: `422 embedded_track`). */
export function moveTracks(ids: string[], trash: boolean): Promise<MediaTrashResponse> {
  return postMove(
    trash ? `${scoped()}/library/tracks/trash` : `${scoped()}/library/tracks/restore`,
    ids,
  );
}

function postMove(url: string, ids: string[]): Promise<MediaTrashResponse> {
  return apiFetch<MediaTrashResponse>(url, {
    method: 'POST',
    body: JSON.stringify({ ids, dry_run: false }),
  });
}

/**
 * `POST {L}/videos/analyse`: analyze the chosen videos again. 202 is the first video's job
 * (`VideoAnalyseStarted`); 200 (`VideoAnalyseSkipped`) is a backfill that started nothing because
 * every video it found would lose stored results. 409 `reanalysis_drops_outputs` carries the
 * losses in `detail.losses` until `confirm_losses` is true.
 */
export function analyseVideos(
  body: VideoAnalyseRequest,
  signal?: AbortSignal,
): Promise<VideoAnalyseStarted | VideoAnalyseSkipped> {
  return apiFetch<VideoAnalyseStarted | VideoAnalyseSkipped>(
    `${scoped()}/library/videos/analyse`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
}

/** `POST {L}/videos/analyse/preview`: how many videos that would open and what it would replace; writes nothing. */
export function previewAnalyseVideos(
  body: VideoAnalyseRequest,
  signal?: AbortSignal,
): Promise<VideoAnalysePreview> {
  return apiFetch<VideoAnalysePreview>(
    `${scoped()}/library/videos/analyse/preview`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
}
