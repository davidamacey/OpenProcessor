/**
 * Loads the pictures of a memory ahead of the playhead. The stage only mounts the `<img>` of the
 * shot on screen, so without this each picture is requested at the moment its shot starts: a
 * picture the server has not made yet (its first request) holds the shot blank for as long as
 * that takes. The served pictures are `immutable` and cached for a year, so a picture fetched
 * here is in the browser's cache when the stage asks for it. A few at a time, so the server's
 * first-time preparation of them is not a burst; `Image.decode()` has the browser decode the
 * picture off the main thread before it is needed (MDN, `HTMLImageElement.decode()`).
 */

/** How many pictures are asked for at once. */
export const WARM_PARALLEL = 3;

async function load(url: string, signal: AbortSignal): Promise<void> {
  const img = new Image();
  const stop = () => (img.src = '');
  signal.addEventListener('abort', stop, { once: true });
  img.src = url;
  try {
    await img.decode();
  } catch {
    // A picture that fails here fails again on the stage, which says so; nothing to do now.
  } finally {
    signal.removeEventListener('abort', stop);
  }
}

/** Starts loading `urls` in order, each once; stops when `signal` aborts. */
export function warmPictures(
  urls: readonly string[],
  signal: AbortSignal,
  parallel: number = WARM_PARALLEL,
): void {
  const queue = [...new Set(urls)];
  const next = async (): Promise<void> => {
    for (let url = queue.shift(); url !== undefined; url = queue.shift()) {
      if (signal.aborted) return;
      await load(url, signal);
    }
  };
  for (let i = 0; i < parallel; i++) void next();
}
