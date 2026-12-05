/**
 * Warms the thumbnails of the next screen of a list while the browser is idle, so they are in its
 * cache by the time they are scrolled to. The work is bounded three ways: at most `inFlight`
 * pictures load at once, at most `pictures` are queued, and a scroll or a screen's end drops what
 * is still queued and aborts what is loading (a picture the person has scrolled past is not worth
 * finishing). `Save-Data`, or a slow connection, lowers the bounds or switches the warming off
 * (https://developer.mozilla.org/en-US/docs/Web/API/NetworkInformation/saveData,
 * https://developer.mozilla.org/en-US/docs/Web/API/NetworkInformation/effectiveType).
 *
 * The browser picks the file of a picture from its `srcset` and `sizes` exactly as it does for the
 * tile that will show it, so the warmed file is the one the tile asks for. Idle time comes from
 * `requestIdleCallback`, with a short timer where Safari has none
 * (https://developer.mozilla.org/en-US/docs/Web/API/Window/requestIdleCallback). A picture is done
 * when `HTMLImageElement.decode()` settles, so the browser has also decoded it off the main thread
 * before it is needed (https://developer.mozilla.org/en-US/docs/Web/API/HTMLImageElement/decode).
 * The memory player warms the pictures of the shots ahead of the playhead with the same class
 * (`idle: false`: they are needed within seconds, so loading starts at once).
 */

/** A picture as an `<img>` takes it. */
export interface WarmPicture {
  src: string;
  srcset?: string;
  sizes?: string;
}

/**
 * The pictures of the rows after the last one on screen, as many rows as the screen shows
 * (`first` to `last`), in the order they will be scrolled to. A row laid out by its pack
 * (justified photos) says how wide each tile is drawn.
 */
export function picturesAhead<T>(
  rows: readonly { start: number; end: number; boxes?: readonly { width: number }[] }[],
  items: readonly T[],
  first: number,
  last: number,
  pictureOf: (item: T, box: { width: number } | undefined) => WarmPicture | null,
): WarmPicture[] {
  const screen = Math.max(1, last - first + 1);
  const out: WarmPicture[] = [];
  for (const row of rows.slice(last + 1, last + 1 + screen)) {
    for (let i = row.start; i < row.end; i++) {
      const picture = pictureOf(items[i]!, row.boxes?.[i - row.start]);
      if (picture) out.push(picture);
    }
  }
  return out;
}

export interface WarmLimits {
  /** Pictures loading at the same time; 0 warms nothing. */
  inFlight: number;
  /** Pictures queued for one screen. */
  pictures: number;
}

interface Connection {
  saveData?: boolean;
  effectiveType?: string;
}

/** What the connection allows: nothing on Save-Data or 2G, a trickle on 3G, else a screen ahead. */
export function limitsFor(connection: Connection | undefined): WarmLimits {
  if (connection?.saveData) return { inFlight: 0, pictures: 0 };
  switch (connection?.effectiveType) {
    case 'slow-2g':
    case '2g':
      return { inFlight: 0, pictures: 0 };
    case '3g':
      return { inFlight: 1, pictures: 8 };
    default:
      return { inFlight: 3, pictures: 24 };
  }
}

/** Runs `run` when the browser is idle (at the latest after `timeoutMs`); returns what cancels it. */
export function whenIdle(run: () => void, timeoutMs = 1000): () => void {
  if (typeof requestIdleCallback === 'function') {
    const id = requestIdleCallback(run, { timeout: timeoutMs });
    return () => cancelIdleCallback(id);
  }
  const timer = setTimeout(run, 50);
  return () => clearTimeout(timer);
}

export class PictureWarmer {
  #queue: WarmPicture[] = [];
  #active = new Set<HTMLImageElement>();
  #limits: () => WarmLimits;
  #idle: boolean;
  #stopIdle: (() => void) | null = null;

  constructor(
    limits: () => WarmLimits = () =>
      limitsFor((navigator as Navigator & { connection?: Connection }).connection),
    { idle = true }: { idle?: boolean } = {},
  ) {
    this.#limits = limits;
    this.#idle = idle;
  }

  /** Replaces what is queued with `pictures` and starts loading them when the browser is idle. */
  warm(pictures: readonly WarmPicture[]): void {
    this.cancel();
    const limits = this.#limits();
    if (limits.inFlight === 0) return;
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- local, consumed within this call
    const seen = new Set<string>();
    this.#queue = pictures
      .filter(
        (p) => !seen.has(p.src + (p.srcset ?? '')) && seen.add(p.src + (p.srcset ?? '')),
      )
      .slice(0, limits.pictures);
    if (this.#idle) this.#stopIdle = whenIdle(() => this.#pump());
    else this.#pump();
  }

  /** Drops the queue and aborts the pictures still loading. */
  cancel(): void {
    this.#stopIdle?.();
    this.#stopIdle = null;
    this.#queue = [];
    const aborted = [...this.#active];
    this.#active.clear();
    for (const img of aborted) {
      img.srcset = '';
      img.src = '';
    }
  }

  get loading(): number {
    return this.#active.size;
  }

  #pump(): void {
    const { inFlight } = this.#limits();
    while (this.#active.size < inFlight && this.#queue.length > 0) {
      this.#start(this.#queue.shift()!);
    }
  }

  #start(picture: WarmPicture): void {
    const img = new Image();
    img.decoding = 'async';
    img.fetchPriority = 'low';
    this.#active.add(img);
    if (picture.srcset) {
      img.sizes = picture.sizes ?? '';
      img.srcset = picture.srcset;
    }
    img.src = picture.src;
    // A picture that fails here fails again where it is shown, which says so; nothing to do now.
    const settled = (): void => {
      if (!this.#active.delete(img)) return;
      this.#pump();
    };
    img.decode().then(settled, settled);
  }
}
