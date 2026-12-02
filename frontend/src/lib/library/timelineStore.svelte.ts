/**
 * The timeline's data: the served month counts first, then a month's photos only when the grid
 * asks for it (the month nears the screen). A month loads all its pages in the served order
 * before it shows, so its rows are laid out once. Counts, order and the photos' alt text are
 * the server's; nothing here sorts or counts.
 */
import type { LibraryFilter, PhotoTile, TimelineBucket } from '$contracts/ts/libraryWire';
import type { Zoom } from '$lib/library/timelineZoom';
import {
  TIMELINE_PAGE_LIMIT,
  type TimelineOrder,
  getTimelineBuckets,
  getTimelinePhotos,
} from '$lib/api_library';

export type SectionStatus = 'loading' | 'ready' | 'failed';

export interface TimelineSection {
  status: SectionStatus;
  photos: PhotoTile[];
  error: unknown;
  /** The number the server counted up to when it stopped counting this month; null when exact. */
  cappedAt?: number | null;
}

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
  event: null,
  trip: null,
  folder: null,
  rule: null,
  size_min_bytes: null,
  size_max_bytes: null,
  colour: null,
  media_kind: null,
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

  #filter: LibraryFilter;
  #order: TimelineOrder | undefined;
  #zoom: Zoom;
  #ctrl = new AbortController();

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
   *  old one, reads the new bucket counts. */
  show(filter: LibraryFilter, zoom: Zoom = this.#zoom): Promise<void> {
    this.#ctrl.abort();
    this.#ctrl = new AbortController();
    this.#filter = filter;
    this.#zoom = zoom;
    this.sections = {};
    return this.load();
  }

  /** Reads the bucket counts; every bucket's photos are read later, on demand. */
  async load(): Promise<void> {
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

  /** Starts reading a month's photos unless they are read or being read. */
  ensure(key: string): void {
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
  }

  #set(key: string, section: TimelineSection): void {
    this.sections = { ...this.sections, [key]: section };
  }

  async #read(key: string, keepShown = false): Promise<void> {
    if (!keepShown) this.#set(key, { status: 'loading', photos: [], error: null });
    const photos: PhotoTile[] = [];
    let cursor: string | null = null;
    let cappedAt: number | null = null;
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
          this.#ctrl.signal,
        );
        photos.push(...page.photos);
        if (page.total_capped) cappedAt = page.total;
        cursor = page.next_cursor;
      } while (cursor);
      this.#set(key, { status: 'ready', photos, error: null, cappedAt });
    } catch (e) {
      if (this.#ctrl.signal.aborted) return;
      this.#set(key, { status: 'failed', photos: [], error: e });
    }
  }
}
