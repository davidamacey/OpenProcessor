/**
 * Loads the pictures of a memory ahead of the playhead. The stage only mounts the `<img>` of the
 * shot on screen, so without this each picture is requested at the moment its shot starts: a
 * picture the server has not made yet (its first request) holds the shot blank for as long as
 * that takes. The served pictures are `immutable` and cached for a year, so a picture fetched
 * here is in the browser's cache when the stage asks for it. A few at a time, so the server's
 * first-time preparation of them is not a burst; the browser decodes each picture off the main
 * thread before it is needed (`$lib/virtual/warm`, the one picture warmer the lists use too, here
 * started at once rather than when the browser is idle).
 */
import { PictureWarmer } from '$lib/virtual/warm';

/** How many pictures are asked for at once. */
export const WARM_PARALLEL = 3;

/** Starts loading `urls` in order, each once; stops when `signal` aborts. */
export function warmPictures(
  urls: readonly string[],
  signal: AbortSignal,
  parallel: number = WARM_PARALLEL,
): void {
  if (signal.aborted) return;
  const warmer = new PictureWarmer(
    () => ({ inFlight: parallel, pictures: urls.length }),
    {
      idle: false,
    },
  );
  signal.addEventListener('abort', () => warmer.cancel(), { once: true });
  warmer.warm(urls.map((src) => ({ src })));
}
