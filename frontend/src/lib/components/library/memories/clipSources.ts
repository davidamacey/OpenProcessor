/**
 * The files the preview plays for the timeline's clip shots: for each video, the address the
 * server's playback plan names when it is a plain file the browser plays now (the original, or a
 * remux that is ready). Probing and the plan are the video page's own (`probeSupport`,
 * `GET .../playback`); a video with no such file yet, or only an HLS version, is left out and
 * its shot shows its still, as the picture under the player.
 */
import { resolveApiUrl } from '$lib/api';
import { getPlayback, getVideo } from '$lib/api_libraryVideo';
import { probeSupport } from '$lib/components/library/video/playbackController.svelte';

async function sourceOf(imageId: string, signal: AbortSignal): Promise<string | null> {
  const video = await getVideo(imageId, signal);
  const supported = await probeSupport(video.probe_types);
  const plan = await getPlayback(imageId, { supported, failed: [] }, signal);
  return plan.state === 'ready' && plan.media === 'video' && plan.url
    ? resolveApiUrl(plan.url)
    : null;
}

/** Address per video id, for the videos that can play now. A request that fails leaves that video
 *  out (its shot keeps its still); an abort rejects. */
export async function clipSources(
  imageIds: readonly string[],
  signal: AbortSignal,
): Promise<Record<string, string>> {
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
    found.filter((f): f is readonly [string, string] => f[1] !== null),
  );
}
