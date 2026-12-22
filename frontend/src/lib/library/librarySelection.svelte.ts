/**
 * The library's selection: single photos (held by the shared `createSelection`, the same
 * anchor and toggle as the other grids) plus whole months, chosen from a month's heading, by
 * select all, or as the months a range passes over. A month is never expanded into ids it has
 * not loaded: the server resolves it from the filter and the month key, so a range across
 * thousands of photos sends a few month keys (the wire's `LibrarySelection`, which holds no
 * exclusion list). Turning one photo off inside a chosen month turns that month into its loaded
 * photos first.
 */
import { SvelteSet } from 'svelte/reactivity';
import type {
  LibraryFilter,
  LibrarySelection as WireSelection,
  TimelineBucket,
} from '$contracts/ts/libraryWire';
import { createSelection } from '$lib/selection.svelte';

/** The most ids one request may carry (`LibrarySelection.image_ids`). */
const MAX_IDS = 5000;

/** What the selection needs from the timeline: the served months and the loaded photos. */
export interface SelectionSource {
  buckets: readonly Pick<TimelineBucket, 'key' | 'count'>[];
  /** A month's photo ids in the served order; null while it is not loaded. */
  photosOf(key: string): readonly string[] | null;
}

/** A photo and the month (bucket key) it is shown in. */
export interface PhotoRef {
  id: string;
  month: string;
}

export class LibrarySelection {
  readonly #photos = createSelection({ plainClick: 'toggle' });
  readonly months = new SvelteSet<string>();
  readonly #source: SelectionSource;
  #anchor: PhotoRef | null = null;

  constructor(source: SelectionSource) {
    this.#source = source;
  }

  /** How many photos are chosen: the single ones plus the served count of each chosen month. */
  get count(): number {
    let n = this.#photos.size;
    for (const b of this.#source.buckets) if (this.months.has(b.key)) n += b.count;
    return n;
  }

  get empty(): boolean {
    return this.#photos.size === 0 && this.months.size === 0;
  }

  has({ id, month }: PhotoRef): boolean {
    return this.#photos.has(id) || this.months.has(month);
  }

  /** Turns one photo on or off; it becomes the start of the next range. */
  toggle(photo: PhotoRef): void {
    const { id, month } = photo;
    if (this.months.has(month)) {
      this.#expand(month);
      this.#photos.ids.delete(id);
    } else if (this.#photos.has(id)) {
      this.#photos.ids.delete(id);
    } else {
      this.#photos.ids.add(id);
    }
    this.#anchor = photo;
  }

  /** Turns a whole month on or off from its heading. */
  toggleMonth(key: string): void {
    if (this.months.has(key)) {
      this.months.delete(key);
      return;
    }
    this.months.add(key);
    for (const id of this.#source.photosOf(key) ?? []) this.#photos.ids.delete(id);
  }

  /** Adds every photo from the last one turned on or off to `photo`: the two ends' months
   *  photo by photo, the months between them whole. Without a start it turns `photo` on. */
  extendTo(photo: PhotoRef): void {
    const from = this.#anchor ? this.#position(this.#anchor) : null;
    const to = this.#position(photo);
    if (!from || !to) {
      if (!this.has(photo)) this.toggle(photo);
      return;
    }
    const [lo, hi] = from.month <= to.month ? [from, to] : [to, from];
    const keys = this.#source.buckets.map((b) => b.key);
    for (let m = lo.month; m <= hi.month; m++) {
      const key = keys[m]!;
      if (m !== lo.month && m !== hi.month) {
        this.months.add(key);
        continue;
      }
      if (this.months.has(key)) continue;
      const ids = this.#source.photosOf(key) ?? [];
      const start = m === lo.month ? lo.index : 0;
      const end = m === hi.month ? hi.index : ids.length - 1;
      const [a, b] =
        lo.month === hi.month
          ? [Math.min(start, end), Math.max(start, end)]
          : [start, end];
      for (let i = a; i <= b; i++) this.#photos.ids.add(ids[i]!);
    }
  }

  /** Every month of the timeline. */
  selectAll(): void {
    this.#photos.clear();
    this.#anchor = null;
    for (const b of this.#source.buckets) this.months.add(b.key);
  }

  clear(): void {
    this.#photos.clear();
    this.months.clear();
    this.#anchor = null;
  }

  /** The selection as the wire's `LibrarySelection`s: one request for the single photos and the
   *  chosen months together (the months narrow `filter`), so a mixed selection is one write, one
   *  operation and one undo. Above 5,000 single photos the months ride with the first 5,000 ids
   *  and each further 5,000 ids is its own part. */
  parts(filter: LibraryFilter): WireSelection[] {
    const ids = [...this.#photos.ids];
    const months = this.#source.buckets
      .map((b) => b.key)
      .filter((k) => this.months.has(k));
    const out: WireSelection[] = [];
    for (let i = 0; i === 0 || i < ids.length; i += MAX_IDS) {
      const chunk = ids.slice(i, i + MAX_IDS);
      const withMonths = i === 0 && months.length > 0;
      if (chunk.length === 0 && !withMonths) break;
      out.push({
        image_ids: chunk.length > 0 ? chunk : null,
        filter: withMonths ? filter : null,
        buckets: withMonths ? months : null,
      });
    }
    return out;
  }

  #expand(month: string): void {
    this.months.delete(month);
    for (const id of this.#source.photosOf(month) ?? []) this.#photos.ids.add(id);
  }

  #position({ id, month: key }: PhotoRef): { month: number; index: number } | null {
    const month = this.#source.buckets.findIndex((b) => b.key === key);
    const index = this.#source.photosOf(key)?.indexOf(id) ?? -1;
    return month < 0 || index < 0 ? null : { month, index };
  }
}
