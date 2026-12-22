/**
 * The timeline's data: the served month counts first, then a month's photos only when the grid
 * asks for it (the month nears the screen). A month loads all its pages in the served order
 * before it shows, so its rows are laid out once. Counts, order and the photos' alt text are
 * the server's; nothing here sorts or counts.
 */
import type {
  LibraryFilter,
  MomentTile,
  TimelineBucket,
} from '$contracts/ts/libraryWire';
import type { Zoom } from '$lib/library/timelineZoom';
import { LruCache, listKey } from '$lib/listCache';
import { onLibraryChanged } from '$lib/library/libraryChanges';
import { onProjectChange } from '$lib/projectChange';
import {
  TIMELINE_PAGE_LIMIT,
  type TimelineOrder,
  getTimelineBuckets,
  getTimelinePhotos,
} from '$lib/api_library';

export type SectionStatus = 'loading' | 'ready' | 'failed';

export interface TimelineSection {
  status: SectionStatus;
  photos: MomentTile[];
  error: unknown;
  /** The number the server counted up to when it stopped counting this month; null when exact. */
  cappedAt?: number | null;
}

/** What a visit to a timeline leaves for the next one: the months, the photos of the months that
 *  were read, and where the grid was scrolled to. */
interface TimelineEntry {
  buckets: TimelineBucket[];
  total: number;
  sections: Record<string, TimelineSection>;
  scrollTop: number;
}

/** A change is read this long after the first one not yet read, however many follow it, so a
 *  steady stream of commits cannot hold the timeline back. */
const LIVE_REFRESH_MS = 1500;

const MAX_TIMELINES = 4;
/** Photos kept across the timelines; a visit that read more than this is not kept. */
const MAX_PHOTOS = 20000;

const photosIn = (e: TimelineEntry): number =>
  Object.values(e.sections).reduce((n, s) => n + s.photos.length, 0);

/** The last visits to a few timelines (a filter, an order and a zoom each), so Back and a
 *  re-opened Photos open on what was on screen and read the month counts again behind it. */
export const timelineCache = new LruCache<TimelineEntry>(
  MAX_TIMELINES,
  MAX_PHOTOS,
  photosIn,
);
onProjectChange(() => timelineCache.clear());

/** The library filter with nothing narrowed: what the Photos timeline shows. */
export const NO_FILTER: LibraryFilter = {
  taken_from: null,
  taken_to: null,
  on_this_day: null,
  class_name: null,
  place: null,
  geo_bbox: null,
  camera_model: null,
  lens_model: null,
  keyword: null,
  favourite: null,
  pick: null,
  album: null,
  not_in_album: null,
  has_location: null,
  text: null,
  smart_album: null,
  person: null,
  person_any: null,
  visibility: 'default',
  collapse_stacks: null,
  quality: null,
  smiling: null,
  event: null,
  trip: null,
  folder: null,
  rule: null,
  size_min_bytes: null,
  size_max_bytes: null,
  colour: null,
  media_kind: null,
  plate_text: null,
  plate_text_match: null,
  plate_text_to_check: null,
};

export class TimelineStore {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  buckets = $state.raw<TimelineBucket[]>([]);
  total = $state(0);
  /** The count the header shows: the exact total, or, once a month page was served capped, that
   *  cap with `capped` set so it reads "10,000+" (`formatTotal`). */
  get shownTotal(): { total: number; capped: boolean } {
    const caps = Object.values(this.sections)
      .map((s) => s.cappedAt)
      .filter((c): c is number => c != null);
    return caps.length > 0
      ? { total: Math.max(...caps), capped: true }
      : { total: this.total, capped: false };
  }

  /** Month key to its photos; a month not here has not been asked for. */
  sections = $state.raw<Record<string, TimelineSection>>({});
  /** Where the grid was scrolled to on the visit a restored timeline comes from; null otherwise. */
  restoredScroll = $state<number | null>(null);

  #filter: LibraryFilter;
  #order: TimelineOrder | undefined;
  #zoom: Zoom;
  #ctrl = new AbortController();
  /** Months shown from the last visit that have not been read again yet. */
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- bookkeeping, never read by a template
  readonly #restored = new Set<string>();
  #unwatch: (() => void) | null = null;
  #liveTimer: ReturnType<typeof setTimeout> | null = null;
  /** A change has arrived that no read has started after. */
  #liveDirty = false;
  #liveReading = false;

  /** `order` is the served order inside each month (`added` is Recently added); the server's
   *  default (`taken`) when left out. */
  constructor(
    filter: LibraryFilter = NO_FILTER,
    order?: TimelineOrder,
    zoom: Zoom = 'month',
  ) {
    this.#filter = filter;
    this.#order = order;
    this.#zoom = zoom;
  }

  /** The filter the timeline shows. */
  get filter(): LibraryFilter {
    return this.#filter;
  }

  /** Shows the timeline of another filter, or another zoom level: drops what was read for the
   *  old one, reads the new bucket counts. With `restore` (opening the screen, not refreshing
   *  after a write) the last visit to this same timeline shows at once, and the counts are read
   *  behind it: a month whose count is unchanged keeps its photos, the others are read again
   *  when the grid asks. A failed read keeps the screen as it was. */
  show(
    filter: LibraryFilter,
    zoom: Zoom = this.#zoom,
    opts: { restore?: boolean } = {},
  ): Promise<void> {
    this.#ctrl.abort();
    this.#ctrl = new AbortController();
    this.#watch();
    this.#filter = filter;
    this.#zoom = zoom;
    this.restoredScroll = null;
    this.#restored.clear();
    const kept = opts.restore ? timelineCache.get(this.#cacheKey()) : undefined;
    if (!kept) {
      this.sections = {};
      return this.load();
    }
    this.buckets = kept.buckets;
    this.total = kept.total;
    this.sections = kept.sections;
    this.#restored.clear();
    for (const k of Object.keys(kept.sections)) this.#restored.add(k);
    this.restoredScroll = kept.scrollTop;
    this.error = null;
    this.status = 'ready';
    return this.#revalidate();
  }

  /** Keeps the months and photos read so far, and where the grid is scrolled to, for the next
   *  `show` with `restore` of this timeline; call it when the screen is left. */
  remember(scrollTop: number): void {
    if (this.status !== 'ready') return;
    const ready = Object.entries(this.sections).filter(([, s]) => s.status === 'ready');
    timelineCache.put(this.#cacheKey(), {
      buckets: this.buckets,
      total: this.total,
      sections: Object.fromEntries(ready),
      scrollTop,
    });
  }

  #cacheKey(): string {
    return listKey('/library/timeline', {
      filter: JSON.stringify(this.#filter),
      order: this.#order,
      zoom: this.#zoom,
    });
  }

  async #revalidate(): Promise<void> {
    const key = this.#cacheKey();
    try {
      const res = await getTimelineBuckets(
        { ...this.#filter, granularity: this.#zoom },
        this.#ctrl.signal,
      );
      // eslint-disable-next-line svelte/prefer-svelte-reactivity -- local, consumed within this call
      const before = new Map(this.buckets.map((b) => [b.key, b.count]));
      // eslint-disable-next-line svelte/prefer-svelte-reactivity -- local, consumed within this call
      const now = new Map(res.buckets.map((b) => [b.key, b.count]));
      this.buckets = res.buckets;
      this.total = res.total;
      this.sections = Object.fromEntries(
        Object.entries(this.sections).filter(([k]) => before.get(k) === now.get(k)),
      );
      for (const k of this.#restored) if (!this.sections[k]) this.#restored.delete(k);
    } catch {
      if (!this.#ctrl.signal.aborted) timelineCache.forget(key);
    }
  }

  /** Reads the bucket counts; every bucket's photos are read later, on demand. */
  async load(): Promise<void> {
    this.#watch();
    this.status = 'loading';
    this.error = null;
    try {
      const res = await getTimelineBuckets(
        { ...this.#filter, granularity: this.#zoom },
        this.#ctrl.signal,
      );
      this.buckets = res.buckets;
      this.total = res.total;
      this.sections = {};
      this.status = 'ready';
    } catch (e) {
      if (this.#ctrl.signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  /** Starts reading a month's photos unless they are read or being read. A month that came from
   *  the last visit is read again in place the first time the grid asks for it. */
  ensure(key: string): void {
    if (this.#restored.delete(key)) {
      void this.#read(key, true);
      return;
    }
    if (this.sections[key]) return;
    void this.#read(key);
  }

  /** Reads a month again after it failed. */
  retry(key: string): void {
    if (this.sections[key]?.status !== 'failed') return;
    void this.#read(key);
  }

  /** A month's photo ids in the served order; null while it is not loaded. */
  photosOf(key: string): string[] | null {
    const s = this.sections[key];
    return s?.status === 'ready' ? s.photos.map((p) => p.image_id) : null;
  }

  /** Reads the counts and every loaded month again after a write, keeping what is on screen
   *  until the fresh pages arrive. */
  async refresh(): Promise<void> {
    try {
      const res = await getTimelineBuckets(
        { ...this.#filter, granularity: this.#zoom },
        this.#ctrl.signal,
      );
      this.buckets = res.buckets;
      this.total = res.total;
    } catch {
      // The counts on screen stay; the next write or visit reads them again.
    }
    const loaded = this.buckets
      .map((b) => b.key)
      .filter((k) => this.sections[k]?.status === 'ready');
    this.sections = Object.fromEntries(loaded.map((k) => [k, this.sections[k]!]));
    await Promise.all(loaded.map((k) => this.#read(k, true)));
  }

  /** The loaded photos' ids in the order the timeline shows them. */
  loadedIds(): string[] {
    return this.buckets.flatMap((b) =>
      this.sections[b.key]?.status === 'ready'
        ? this.sections[b.key]!.photos.map((p) => p.image_id)
        : [],
    );
  }

  dispose(): void {
    this.#ctrl.abort();
    this.#unwatch?.();
    this.#unwatch = null;
    if (this.#liveTimer) clearTimeout(this.#liveTimer);
    this.#liveTimer = null;
    this.#liveDirty = false;
  }

  /** Follows the library: a change (an ingest commit, a phone's upload) reads the counts and the
   *  shown months again, with what is on screen kept until the pages arrive, so the scroll
   *  position and the selection stay. */
  #watch(): void {
    this.#unwatch ??= onLibraryChanged(() => {
      this.#liveDirty = true;
      this.#scheduleLive();
    });
  }

  /** One read at a time: changes that arrive during it are read once it has ended. */
  #scheduleLive(): void {
    if (this.#liveTimer || this.#liveReading) return;
    this.#liveTimer = setTimeout(() => void this.#readLive(), LIVE_REFRESH_MS);
  }

  async #readLive(): Promise<void> {
    this.#liveTimer = null;
    this.#liveDirty = false;
    this.#liveReading = true;
    try {
      if (this.status === 'ready') await this.refresh();
      else if (this.status === 'failed') await this.load();
    } finally {
      this.#liveReading = false;
      if (this.#liveDirty) this.#scheduleLive();
    }
  }

  #set(key: string, section: TimelineSection): void {
    this.sections = { ...this.sections, [key]: section };
  }

  async #read(key: string, keepShown = false): Promise<void> {
    if (!keepShown) this.#set(key, { status: 'loading', photos: [], error: null });
    const photos: MomentTile[] = [];
    let cursor: string | null = null;
    let cappedAt: number | null = null;
    const { signal } = this.#ctrl;
    try {
      do {
        const page = await getTimelinePhotos(
          {
            ...this.#filter,
            bucket: key,
            cursor,
            limit: TIMELINE_PAGE_LIMIT,
            ...(this.#order ? { order: this.#order } : {}),
          },
          signal,
        );
        photos.push(...page.photos);
        if (page.total_capped) cappedAt = page.total;
        cursor = page.next_cursor;
      } while (cursor);
      this.#set(key, { status: 'ready', photos, error: null, cappedAt });
    } catch (e) {
      if (signal.aborted) return;
      // A background read that fails leaves the photos on screen; the next change reads again.
      if (keepShown && this.sections[key]?.status === 'ready') return;
      this.#set(key, { status: 'failed', photos: [], error: e });
    }
  }
}
