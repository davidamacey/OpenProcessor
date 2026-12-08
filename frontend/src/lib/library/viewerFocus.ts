/**
 * Where focus goes when the viewer closes: back to what opened the photo (its tile in a grid, a
 * pin or a link on a track: whatever carries `data-image-id`), so the keyboard carries on from
 * where it left. The library layout remembers the opener as the viewer opens
 * (`rememberViewerOpener`); the grid mounts after the viewer is gone, so closing waits for the
 * opener's own kind of element, for a bounded time; one that never appears (the photo is far
 * down a long timeline) leaves focus where the browser puts it.
 */
const WAIT_MS = 4000;

/** The `data-testid` of the element that opened the viewer: a tile and a pin of the same photo
 *  are different openers. */
let openerKind: string | null = null;

/** Called as the viewer opens, with the element that has focus or the one that knows it is the
 *  opener (a map pin: the map moves focus to its canvas on a press). Without an opener element
 *  an earlier call stands. */
export function rememberViewerOpener(active: Element | null): void {
  const opener = active?.closest<HTMLElement>('[data-image-id]');
  if (opener?.dataset.testid) openerKind = opener.dataset.testid;
}

export function focusTileWhenShown(imageId: string): void {
  const id = CSS.escape(imageId);
  const selector = openerKind
    ? `[data-testid="${CSS.escape(openerKind)}"][data-image-id="${id}"]`
    : `[data-image-id="${id}"]`;
  openerKind = null;
  const tile = (): HTMLElement | null => document.querySelector<HTMLElement>(selector);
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
