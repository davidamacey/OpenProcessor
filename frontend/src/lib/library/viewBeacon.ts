/**
 * The viewer's view beacon: collects the ids of the photos opened and tells the server
 * (`POST {L}/photos/viewed`), which uses them to bring back photos not seen for years. At most
 * 200 ids go in one post and posts are at least 10 seconds apart; when the page hides, what is
 * left is sent at once in chunks of 200 with `keepalive`, so it still goes while the page closes
 * (https://developer.mozilla.org/en-US/docs/Web/API/RequestInit#keepalive). A failed post is
 * dropped: a view is not worth a retry.
 */
import { apiFetch, scoped } from '$lib/api';

export const BEACON_MAX_IDS = 200;
export const BEACON_MIN_GAP_MS = 10_000;
/** How long a photo stays open before it counts as seen: opening a link or flicking past is not a view. */
export const VIEW_DWELL_MS = 3_000;

export type SendViewed = (ids: string[]) => Promise<void>;

/** `POST {L}/photos/viewed`: these photos were opened. */
export function postViewed(ids: string[]): Promise<void> {
  return apiFetch<void>(`${scoped()}/library/photos/viewed`, {
    method: 'POST',
    keepalive: true,
    body: JSON.stringify({ image_ids: ids }),
  });
}

export class ViewBeacon {
  readonly #pending = new Set<string>();
  readonly #send: SendViewed;
  readonly #now: () => number;
  #lastSent = Number.NEGATIVE_INFINITY;
  #timer: ReturnType<typeof setTimeout> | null = null;

  constructor(send: SendViewed = postViewed, now: () => number = Date.now) {
    this.#send = send;
    this.#now = now;
  }

  /** A photo was opened. */
  note(imageId: string): void {
    this.#pending.add(imageId);
    this.#schedule();
  }

  /** A photo was opened: it counts once it has stayed open for `VIEW_DWELL_MS`; the returned
   *  function drops it when the person leaves first, so a plain load writes nothing. */
  noteAfterDwell(imageId: string): () => void {
    const timer = setTimeout(() => this.note(imageId), VIEW_DWELL_MS);
    return () => clearTimeout(timer);
  }

  /** The page is hiding: everything waiting goes now, 200 at a time. */
  flushAll(): void {
    this.#clear();
    while (this.#pending.size > 0) this.#post();
  }

  dispose(): void {
    this.#clear();
  }

  #schedule(): void {
    if (this.#timer !== null || this.#pending.size === 0) return;
    const wait = Math.max(0, this.#lastSent + BEACON_MIN_GAP_MS - this.#now());
    this.#timer = setTimeout(() => {
      this.#timer = null;
      this.#post();
      this.#schedule();
    }, wait);
  }

  #clear(): void {
    if (this.#timer !== null) clearTimeout(this.#timer);
    this.#timer = null;
  }

  #post(): void {
    const ids = [...this.#pending].slice(0, BEACON_MAX_IDS);
    for (const id of ids) this.#pending.delete(id);
    if (ids.length === 0) return;
    this.#lastSent = this.#now();
    void this.#send(ids).catch(() => {});
  }
}

/** The viewer's one beacon, flushed when the page hides. */
export const viewBeacon = new ViewBeacon();

if (typeof document !== 'undefined') {
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') viewBeacon.flushAll();
  });
  window.addEventListener('pagehide', () => viewBeacon.flushAll());
}
