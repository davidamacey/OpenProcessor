/**
 * The half of "the grid returns to the photo when the viewer closes" (`$lib/library/gridAnchor`)
 * for a plain scrolling list: the search results and a person's faces. The list is read page by
 * page, so the photo
 * the viewer was left on may be on a page not read yet: it reads on until the photo is in the list
 * (bounded by the list's own end), then scrolls to it.
 *
 * Create it while the page initialises (it registers `afterNavigate`).
 */
import { afterNavigate } from '$app/navigation';
import { page } from '$app/state';
import {
  rememberOpened,
  scrollTopForTile,
  takeAnchor,
  type GridAnchor,
} from '$lib/library/gridAnchor';
import { libraryPathOf } from '$lib/library/libraryUrl';

/** The month a photo of a plain list is recorded under: such a list has no months. */
export const SEARCH_SCOPE = 'search';
/** Frames to wait for a loaded tile to be laid out before giving up. */
const LAYOUT_FRAMES = 30;
/** Frames the tile must stand at its place before the list is left alone: a virtual list goes on
 *  correcting its own scroll position while the rows around the tile are measured, and its
 *  correction can land after ours. */
const STABLE_FRAMES = 4;
const SETTLE_FRAMES = 90;

const nextFrame = (): Promise<void> =>
  new Promise((done) => requestAnimationFrame(() => done()));

export class SearchReturn {
  #pending: GridAnchor | null = null;
  readonly #scroller: () => HTMLElement | null;

  constructor(scroller: () => HTMLElement | null) {
    this.#scroller = scroller;
    afterNavigate(({ from }) => {
      // Taken on every arrival so a record never outlives the visit it was made for.
      const anchor = takeAnchor(this.#listKey());
      const fromViewer =
        from?.url && libraryPathOf(from.url.pathname)?.startsWith('/library/photo/');
      this.#pending = anchor && fromViewer ? anchor : null;
    });
  }

  #listKey(): string {
    return page.url.pathname + page.url.search;
  }

  #tile(imageId: string): HTMLElement | null {
    return (
      this.#scroller()?.querySelector<HTMLElement>(
        `[data-image-id="${CSS.escape(imageId)}"]`,
      ) ?? null
    );
  }

  /** The results are opening `imageId` in the viewer: remember where its tile stood. */
  opened(imageId: string): void {
    const scroller = this.#scroller();
    const tileTop = this.#tile(imageId)?.getBoundingClientRect().top;
    const gridTop = scroller?.getBoundingClientRect().top;
    rememberOpened({
      listKey: this.#listKey(),
      imageId,
      month: SEARCH_SCOPE,
      offset: tileTop === undefined || gridTop === undefined ? 0 : tileTop - gridTop,
    });
  }

  /**
   * Scrolls to the photo the viewer was left on, once, when there is one to go back to, then hands
   * its tile to `onTile` (a list that puts the focus back on it). `has`, `hasMore` and `loadMore`
   * read the list as it is now. A virtual list draws only the rows near the screen, so `reveal`
   * brings the photo's row into the page until its tile is there to be measured.
   */
  async settle(
    has: (imageId: string) => boolean,
    hasMore: () => boolean,
    loadMore: () => Promise<void>,
    {
      onTile,
      reveal,
    }: { onTile?: (tile: HTMLElement) => void; reveal?: (imageId: string) => void } = {},
  ): Promise<void> {
    const anchor = this.#pending;
    this.#pending = null;
    if (!anchor) return;
    while (!has(anchor.imageId)) {
      // A photo that left the list (trashed in the viewer) is not there at the end: stay at the top.
      if (!hasMore()) return;
      await loadMore();
    }
    let tile: HTMLElement | null = null;
    for (let frame = 0; frame < LAYOUT_FRAMES && !tile; frame++) {
      tile = this.#tile(anchor.imageId);
      if (tile) break;
      reveal?.(anchor.imageId);
      await nextFrame();
    }
    if (!tile) return;
    this.#place(tile, anchor.offset);
    onTile?.(tile);
    await this.#hold(anchor);
  }

  /** Keeps the tile at its place until it has stood there for a few frames. */
  async #hold(anchor: GridAnchor): Promise<void> {
    let stable = 0;
    for (let frame = 0; frame < SETTLE_FRAMES && stable < STABLE_FRAMES; frame++) {
      const tile = this.#tile(anchor.imageId);
      stable = tile && this.#place(tile, anchor.offset) ? stable + 1 : 0;
      await nextFrame();
    }
  }

  /** Puts `tile` where the anchor wants it; true when it already stood there. */
  #place(tile: HTMLElement, offset: number | null): boolean {
    const scroller = this.#scroller();
    if (!scroller) return false;
    const s = scroller.getBoundingClientRect();
    const t = tile.getBoundingClientRect();
    const wanted = scrollTopForTile(
      { scrollTop: scroller.scrollTop, top: s.top, height: s.height },
      { top: t.top, height: t.height },
      offset,
    );
    if (wanted === scroller.scrollTop) return true;
    scroller.scrollTop = wanted;
    return false;
  }
}
