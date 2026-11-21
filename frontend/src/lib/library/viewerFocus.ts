/**
 * Where focus goes when the viewer closes: back to the photo's tile in the grid it was opened
 * from, so the keyboard carries on from where it left. The grid mounts after the viewer is gone,
 * so this waits for the tile, for a bounded time; a tile that never appears (the photo is far
 * down a long timeline) leaves focus where the browser puts it.
 */
const WAIT_MS = 4000;

export function focusTileWhenShown(imageId: string): void {
  const tile = (): HTMLElement | null =>
    document.querySelector<HTMLElement>(`[data-image-id="${CSS.escape(imageId)}"]`);
  const now = tile();
  if (now) {
    now.focus();
    return;
  }
  const done = (): void => {
    observer.disconnect();
    clearTimeout(timer);
  };
  const observer = new MutationObserver(() => {
    const el = tile();
    if (!el) return;
    el.focus();
    done();
  });
  const timer = setTimeout(done, WAIT_MS);
  observer.observe(document.body, { childList: true, subtree: true });
}
