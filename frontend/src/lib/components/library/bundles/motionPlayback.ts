/**
 * What a Live or motion photo's clip plays: the served plan (`motion/playback`), never the member
 * file's address. The first answer carries the probes the browser is asked about (the clip's codecs
 * are not on the photo); the answers that follow are the video player's own `PlaybackController`
 * over the motion routes, so a clip the browser cannot open is remuxed or transcoded by the server
 * and every state (preparing, unavailable, failed) comes with its served sentence.
 */
import { getMotionPlayback, postMotionPlayback } from '$lib/api_libraryVideo';
import type {
  MotionPlayback,
  PlaybackQuery,
  PlaybackRequest,
} from '$contracts/ts/libraryWire';
import {
  PlaybackController,
  type ProbeEnv,
} from '$components/library/video/playbackController.svelte';

/** The two calls of the motion route; injected in tests. */
export interface MotionApi {
  get: (
    imageId: string,
    query: PlaybackQuery,
    signal?: AbortSignal,
  ) => Promise<MotionPlayback>;
  post: (
    imageId: string,
    body: PlaybackRequest,
    signal?: AbortSignal,
  ) => Promise<MotionPlayback>;
}

const motionApi: MotionApi = { get: getMotionPlayback, post: postMotionPlayback };

/** Asks for the probes, then plans for what this browser answers yes to. */
export async function openMotionPlayback(
  imageId: string,
  options: { api?: MotionApi; env?: ProbeEnv; signal?: AbortSignal } = {},
): Promise<PlaybackController> {
  const api = options.api ?? motionApi;
  const first = await api.get(imageId, { supported: [], failed: [] }, options.signal);
  const controller = new PlaybackController({
    video: { probe_types: first.probe_types, width: null },
    imageId,
    api,
    env: options.env,
  });
  await controller.start();
  return controller;
}
