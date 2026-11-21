/**
 * What the photo viewer shows: the photo with its served detail, its place in the served
 * context (the neighbours the arrows step to) and a filmstrip of the photos around it. The
 * filmstrip is built from the served neighbours alone, a bounded reach each way, and every
 * neighbour answer is kept, so stepping on reads only the new edge. Neighbours failing does not
 * fail the photo: it opens, with stepping off.
 */
import type { PhotoDetail, PhotoNeighbours } from '$contracts/ts/libraryWire';
import {
  getPhotoDetail,
  getPhotoNeighbours,
  photoThumbnailUrl,
} from '$lib/api_libraryMetadata';
import { neighboursQuery, type ViewerContext } from '$lib/library/viewerContext';

/** How many photos the filmstrip shows on each side of the open one. */
export const STRIP_REACH = 3;

export interface StripTile {
  id: string;
  thumbUrl: string;
}

export class PhotoViewerState {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  detail = $state.raw<PhotoDetail | null>(null);
  /** The neighbours read failed: the photo shows, stepping and the filmstrip do not. */
  contextFailed = $state(false);
  strip = $state.raw<StripTile[]>([]);

  #imageId = '';
  #ctx: ViewerContext | null = null;
  #neighbours = $state.raw<PhotoNeighbours | null>(null);
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- a read cache: nothing renders from it, `strip` and `#neighbours` are the reactive outputs
  readonly #known = new Map<string, PhotoNeighbours>();
  #ctrl = new AbortController();
  #loading: Promise<void> | null = null;

  get previousId(): string | null {
    return this.#neighbours?.previous_image_id ?? null;
  }
  get nextId(): string | null {
    return this.#neighbours?.next_image_id ?? null;
  }
  /** The photo's 0-based place in the context; null when it is not in it. */
  get position(): number | null {
    return this.#neighbours?.position ?? null;
  }
  get total(): number | null {
    return this.#neighbours ? this.#neighbours.total : null;
  }
  get totalCapped(): boolean {
    return this.#neighbours?.total_capped ?? false;
  }

  /** Opens `imageId` in `ctx`. Opening what is already open (or being opened) is a no-op, so a
   *  step can open its photo at once and the address catching up changes nothing; a later call
   *  for another photo supersedes an earlier one still reading. */
  show(imageId: string, ctx: ViewerContext): Promise<void> {
    if (
      this.#loading &&
      imageId === this.#imageId &&
      this.#ctx &&
      JSON.stringify(this.#ctx) === JSON.stringify(ctx) &&
      this.status !== 'failed'
    ) {
      return this.#loading;
    }
    return (this.#loading = this.#open(imageId, ctx));
  }

  async #open(imageId: string, ctx: ViewerContext): Promise<void> {
    this.#ctrl.abort();
    const ctrl = (this.#ctrl = new AbortController());
    const sameContext = this.#ctx && JSON.stringify(this.#ctx) === JSON.stringify(ctx);
    if (!sameContext) this.#known.clear();
    this.#imageId = imageId;
    this.#ctx = ctx;
    const first = this.detail === null;
    if (first) this.status = 'loading';
    this.contextFailed = false;
    // Stepping always starts from the photo being opened: its neighbours when they are known
    // (the strip read them ahead), else none until they arrive, never the last photo's.
    this.#neighbours = this.#known.get(imageId) ?? null;
    const detail = getPhotoDetail(imageId, ctrl.signal);
    const around = this.#read(imageId, ctx, ctrl.signal);
    try {
      this.detail = await detail;
    } catch (e) {
      if (ctrl.signal.aborted) return;
      this.error = e;
      this.status = 'failed';
      return;
    }
    this.status = 'ready';
    const n = await around;
    if (ctrl.signal.aborted) return;
    this.#neighbours = n;
    this.contextFailed = n === null;
    this.#rebuild(imageId);
    if (n) await this.#reach(imageId, ctx, ctrl.signal);
  }

  /** Reads the photo's detail again (after an edit); the context stays. */
  async refresh(): Promise<void> {
    if (!this.#ctx) return;
    this.#known.delete(this.#imageId);
    await (this.#loading = this.#open(this.#imageId, this.#ctx));
  }

  /** Forgets the neighbours read so far: the context changed under the viewer (a photo left it). */
  forgetContext(): void {
    this.#known.clear();
  }

  dispose(): void {
    this.#ctrl.abort();
  }

  async #read(
    id: string,
    ctx: ViewerContext,
    signal: AbortSignal,
  ): Promise<PhotoNeighbours | null> {
    const cached = this.#known.get(id);
    if (cached) return cached;
    try {
      const n = await getPhotoNeighbours(id, neighboursQuery(ctx), signal);
      this.#known.set(id, n);
      return n;
    } catch {
      // The photo still opens without its context; the viewer says stepping is unavailable.
      return null;
    }
  }

  /** Reads the neighbours of the photos around until the strip reaches `STRIP_REACH` each way. */
  async #reach(id: string, ctx: ViewerContext, signal: AbortSignal): Promise<void> {
    for (const side of ['previous_image_id', 'next_image_id'] as const) {
      let at = this.#known.get(id);
      for (let i = 0; i < STRIP_REACH && at; i++) {
        const next = at[side];
        if (!next) break;
        at = (await this.#read(next, ctx, signal)) ?? undefined;
        if (signal.aborted) return;
        this.#rebuild(id);
      }
    }
  }

  #rebuild(id: string): void {
    const tiles: StripTile[] = [{ id, thumbUrl: photoThumbnailUrl(id) }];
    for (const [side, add] of [
      ['previous_image_id', (t: StripTile) => tiles.unshift(t)],
      ['next_image_id', (t: StripTile) => tiles.push(t)],
    ] as const) {
      let at = this.#known.get(id);
      for (let i = 0; i < STRIP_REACH && at; i++) {
        const next = at[side];
        if (!next) break;
        add({ id: next, thumbUrl: photoThumbnailUrl(next) });
        at = this.#known.get(next);
      }
    }
    this.strip = tiles;
  }
}
