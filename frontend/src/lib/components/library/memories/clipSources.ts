/**
 * The files the preview plays for the timeline's clip shots. A shot is a few seconds of a video,
 * shown at the preset's size, so the preview asks first for the prepared HLS version (H.264 at
 * most 1080 lines, a few megabytes a segment) and not for the original, which for a camera clip is
 * often 4K HEVC at 50 Mbit/s or more. Each video gives up to two addresses: the prepared HLS
 * version when the server has it ready, and the plain file the browser plays now (the original,
 * or a remux that is ready), which the player falls back to when the HLS version does not play.
 * Probing and the plan are the video page's own (`probeSupport`, `GET .../playback`); a video with
 * neither is left out and its shot shows its still, as the picture under the player.
 */
import { resolveApiUrl } from '$lib/api';
import { getPlayback, getVideo } from '$lib/api_libraryVideo';
import { probeSupport } from '$lib/components/library/video/playbackController.svelte';

/** Where a clip plays from: the prepared stream first, the plain file as the way back. */
export interface ClipSource {
  hls: string | null;
  file: string | null;
}

async function sourceOf(
  imageId: string,
  signal: AbortSignal,
): Promise<ClipSource | null> {
  const video = await getVideo(imageId, signal);
  const supported = await probeSupport(video.probe_types);
  const [prepared, plain] = await Promise.all([
    supported.includes('transcode')
      ? getPlayback(imageId, { supported: ['transcode'], failed: [] }, signal)
      : null,
    getPlayback(imageId, { supported, failed: [] }, signal),
  ]);
  const hls =
    prepared?.state === 'ready' && prepared.media === 'hls' && prepared.url
      ? resolveApiUrl(prepared.url)
      : null;
  const file =
    plain.state === 'ready' && plain.media === 'video' && plain.url
      ? resolveApiUrl(plain.url)
      : null;
  return hls || file ? { hls, file } : null;
}

/** Sources per video id, for the videos that can play now. A request that fails leaves that video
 *  out (its shot keeps its still); an abort rejects. */
export async function clipSources(
  imageIds: readonly string[],
  signal: AbortSignal,
): Promise<Record<string, ClipSource>> {
  const found = await Promise.all(
    imageIds.map(async (id) => {
      try {
        return [id, await sourceOf(id, signal)] as const;
      } catch (e) {
        if (signal.aborted) throw e;
        return [id, null] as const;
      }
    }),
  );
  return Object.fromEntries(
    found.filter((f): f is readonly [string, ClipSource] => f[1] !== null),
  );
}
