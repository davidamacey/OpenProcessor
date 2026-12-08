/**
 * One track as the track screen reads it: the first page (the card, the line, the photos along
 * it and the first points) shows the screen at once; the other pages of points are read one
 * after another behind it, so the slider reaches the whole track. At most `MAX_POINT_PAGES`
 * pages are read; a track longer than that says so (`morePoints`).
 */
import type { Track, TrackPoint } from '$contracts/ts/libraryWire';
import { getTrack } from '$lib/api_libraryPlaces';

/** The most pages of points one screen reads (at 2,000 points a page). */
const MAX_POINT_PAGES = 25;

export type ReadTrack = (
  trackId: string,
  pointsCursor: string | null,
  signal?: AbortSignal,
) => Promise<Track>;

const readFromServer: ReadTrack = (trackId, points_cursor, signal) =>
  getTrack(trackId, { points_cursor }, signal);

export class TrackStore {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  track = $state<Track | null>(null);
  points = $state<TrackPoint[]>([]);
  /** Points are still being read, or the page limit was reached before the last one. */
  morePoints = $state(false);
  /** Why a later page of points did not load; the points read so far stay. */
  pointsError = $state<unknown>(null);

  readonly #read: ReadTrack;
  readonly #maxPages: number;
  #ctrl = new AbortController();

  constructor(read: ReadTrack = readFromServer, maxPages = MAX_POINT_PAGES) {
    this.#read = read;
    this.#maxPages = maxPages;
  }

  /** Reads a track, replacing whatever was shown; resolves when the last page is in. */
  async load(trackId: string): Promise<void> {
    this.#ctrl.abort();
    const ctrl = (this.#ctrl = new AbortController());
    this.status = 'loading';
    this.error = null;
    this.pointsError = null;
    this.track = null;
    this.points = [];
    this.morePoints = false;
    let cursor: string | null = null;
    for (let page = 0; page < this.#maxPages; page++) {
      try {
        const got = await this.#read(trackId, cursor, ctrl.signal);
        if (ctrl.signal.aborted) return;
        if (page === 0) {
          this.track = got;
          this.status = 'ready';
        }
        this.points.push(...got.points);
        cursor = got.next_points_cursor;
        this.morePoints = cursor !== null;
      } catch (e) {
        if (ctrl.signal.aborted) return;
        if (page === 0) {
          this.status = 'failed';
          this.error = e;
        } else {
          this.pointsError = e;
          this.morePoints = true;
        }
        return;
      }
      if (cursor === null) return;
    }
  }

  dispose(): void {
    this.#ctrl.abort();
  }
}
