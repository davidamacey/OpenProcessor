/**
 * What a grid of photos does around the viewer: it records the photo it opens and, when the person
 * comes back (Back, or the viewer's close button), says which photo to scroll to. The record is
 * `$lib/library/gridAnchor`; this class is the grid's half of it, shared by every screen whose grid
 * opens the viewer, so none of them keeps its own copy.
 *
 * Create it while the component initialises (it registers `afterNavigate`).
 */
import { afterNavigate } from '$app/navigation';
import { page } from '$app/state';
import type { LibraryFilter } from '$contracts/ts/libraryWire';
import { getTimelineLocate } from '$lib/api_library';
import { rememberOpened, takeAnchor } from '$lib/library/gridAnchor';
import { libraryPathOf } from '$lib/library/libraryUrl';
import type { Zoom } from '$lib/library/timelineZoom';

export interface GridRestore {
  imageId: string;
  month: string;
  /** How far below the top of the scroller the tile stood; null: bring it to the middle. */
  offset: number | null;
}

export class GridReturn {
  /** Where the grid scrolls to now; clear it once the scroll is done. */
  restore = $state<GridRestore | null>(null);

  readonly #filter: () => LibraryFilter;
  readonly #scroller: () => HTMLElement | null;
  readonly #zoom: () => Zoom;

  /** `filter` is the list's filter (the server says in which month a stepped-to photo is);
   *  `scroller` is the grid's scrolling element; `zoom` the bucket size the grid is showing. */
  constructor(
    filter: () => LibraryFilter,
    scroller: () => HTMLElement | null,
    zoom: () => Zoom = () => 'month',
  ) {
    this.#filter = filter;
    this.#scroller = scroller;
    this.#zoom = zoom;
    afterNavigate(({ from }) => {
      // Taken on every arrival so a record never outlives the visit it was made for.
      const anchor = takeAnchor(this.#listKey());
      const fromViewer =
        from?.url && libraryPathOf(from.url.pathname)?.startsWith('/library/photo/');
      if (!anchor || !fromViewer) return;
      if (anchor.month !== null) {
        this.restore = {
          imageId: anchor.imageId,
          month: anchor.month,
          offset: anchor.offset,
        };
        return;
      }
      // A photo stepped to in the viewer: the server says which month it is in.
      this.follow(anchor.imageId);
    });
  }

  /** Scrolls to `imageId` in the bucket the server says holds it at the zoom now shown (a zoom
   *  change keeps the photo that was on screen in view). A photo that left the list is left. */
  follow(imageId: string): void {
    getTimelineLocate({
      ...this.#filter(),
      image_id: imageId,
      granularity: this.#zoom(),
    }).then(
      (where) => (this.restore = { imageId, month: where.bucket, offset: null }),
      () => {
        // A photo that left the list (trashed in the viewer): the grid opens at the top.
      },
    );
  }

  #listKey(): string {
    return page.url.pathname + page.url.search;
  }

  /** The grid is opening `imageId` (in `month`) in the viewer: remember where its tile stood. */
  opened(imageId: string, month: string): void {
    const scroller = this.#scroller();
    const tileTop = scroller
      ?.querySelector<HTMLElement>(`[data-image-id="${CSS.escape(imageId)}"]`)
      ?.getBoundingClientRect().top;
    const gridTop = scroller?.getBoundingClientRect().top;
    rememberOpened({
      listKey: this.#listKey(),
      imageId,
      month,
      offset: tileTop === undefined || gridTop === undefined ? 0 : tileTop - gridTop,
    });
  }
}
