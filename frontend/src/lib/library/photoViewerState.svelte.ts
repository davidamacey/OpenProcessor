/**
 * What the photo viewer shows: the photo with its served detail, its place in the served
 * context (the neighbours the arrows step to) and a filmstrip of the photos around it. The
 * filmstrip is built from the served neighbours alone, a bounded reach each way, and every
 * neighbour answer is kept, so stepping on reads only the new edge. Neighbours failing does not
 * fail the photo: it opens, with stepping off.
 *
 * Every open is its own: it owns an abort signal, and an answer that arrives after a later open
 * began (or after the viewer was disposed) writes nothing, so the photo shown, its place and the
 * strip always belong to the photo asked for last. The kept neighbour answers are tagged with
 * the epoch of the context they were read in, so an answer read for another list (a filter
 * changed under it) can never fill this one.
 */
import type { PhotoDetail, PhotoNeighbours } from '$contracts/ts/libraryWire';
import {
  getPhotoDetail,
  getPhotoNeighbours,
  photoThumbnailUrl,
} from '$lib/api_libraryMetadata';
import { neighboursQuery, type ViewerContext } from '$lib/library/viewerContext';

/** How many photos the filmstrip shows on each side of the open one until the strip is measured. */
export const STRIP_REACH = 3;

export interface StripTile {
  id: string;
  thumbUrl: string;
}

const tileOf = (id: string): StripTile => ({ id, thumbUrl: photoThumbnailUrl(id) });

export class PhotoViewerState {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  detail = $state.raw<PhotoDetail | null>(null);
  /** The neighbours read failed: the photo shows, stepping and the filmstrip do not. */
  contextFailed = $state(false);
  strip = $state.raw<StripTile[]>([]);
  /** The photo asked for last: the filmstrip marks it at once, while its detail is on the way. */
  activeId = $state('');

  /** The photos the strip holds each side of the open one: what its measured width fits. */
  reach = $state(STRIP_REACH);

  #imageId = '';
  #ctx: ViewerContext | null = null;
  #neighbours = $state.raw<PhotoNeighbours | null>(null);
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- a read cache: nothing renders from it, `strip` and `#neighbours` are the reactive outputs
  readonly #known = new Map<string, PhotoNeighbours>();
  /** Bumped whenever the kept answers are dropped; a read started before that may not keep its answer. */
  #epoch = 0;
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
    if (!sameContext) {
      this.#forget();
      this.strip = [];
    }
    this.#imageId = imageId;
    this.#ctx = ctx;
    this.activeId = imageId;
    const first = this.detail === null;
    if (first) this.status = 'loading';
    this.contextFailed = false;
    // Stepping always starts from the photo being opened: its neighbours when they are known
    // (the strip read them ahead), else none until they arrive, never the last photo's.
    this.#neighbours = this.#known.get(imageId) ?? null;
    this.#recentre(imageId);
    const detail = getPhotoDetail(imageId, ctrl.signal);
    const around = this.#read(imageId, ctx, ctrl.signal);
    let loaded: PhotoDetail;
    try {
      loaded = await detail;
    } catch (e) {
      if (ctrl.signal.aborted) return;
      this.error = e;
      this.status = 'failed';
      return;
    }
    // A photo opened after this one began owns the viewer, whenever this answer arrives.
    if (ctrl.signal.aborted) return;
    this.detail = loaded;
    this.status = 'ready';
    const n = await around;
    if (ctrl.signal.aborted) return;
    this.#neighbours = n;
    this.contextFailed = n === null;
    this.#rebuild(imageId);
    if (n) await this.#reach(imageId, ctx, ctrl.signal);
  }

  /** Sets how many photos the strip holds each side and reads the neighbours it now lacks. The
   *  strip already built keeps its tiles; the reads are those of the photo open now. */
  setReach(reach: number): void {
    if (reach === this.reach) return;
    this.reach = reach;
    if (!this.#ctx || !this.#known.has(this.#imageId)) return;
    this.#rebuild(this.#imageId);
    void this.#reach(this.#imageId, this.#ctx, this.#ctrl.signal);
  }

  /** Reads the photo's detail again (after an edit); the context stays. */
  async refresh(): Promise<void> {
    if (!this.#ctx) return;
    this.#known.delete(this.#imageId);
    this.#epoch++;
    await (this.#loading = this.#open(this.#imageId, this.#ctx));
  }

  /** Forgets the neighbours read so far: the context changed under the viewer (a photo left it). */
  forgetContext(): void {
    this.#forget();
  }

  dispose(): void {
    this.#ctrl.abort();
  }

  #forget(): void {
    this.#known.clear();
    this.#epoch++;
  }

  async #read(
    id: string,
    ctx: ViewerContext,
    signal: AbortSignal,
  ): Promise<PhotoNeighbours | null> {
    const cached = this.#known.get(id);
    if (cached) return cached;
    const epoch = this.#epoch;
    try {
      const n = await getPhotoNeighbours(id, neighboursQuery(ctx), signal);
      if (epoch === this.#epoch) this.#known.set(id, n);
      return n;
    } catch {
      // The photo still opens without its context; the viewer says stepping is unavailable.
      return null;
    }
  }

  /** Reads the neighbours of the photos around until the strip reaches `reach` each way. */
  async #reach(id: string, ctx: ViewerContext, signal: AbortSignal): Promise<void> {
    for (const side of ['previous_image_id', 'next_image_id'] as const) {
      let at = this.#known.get(id);
      for (let i = 0; i < this.reach && at; i++) {
        const next = at[side];
        if (!next) break;
        at = (await this.#read(next, ctx, signal)) ?? undefined;
        if (signal.aborted) return;
        this.#rebuild(id);
      }
    }
  }

  /** The strip for a photo just asked for, before its neighbours are in: the window around it
   *  when they were read ahead, else the tiles already shown (it is one of them when it was
   *  clicked) or itself alone. */
  #recentre(id: string): void {
    if (this.#known.has(id)) this.#rebuild(id);
    else if (!this.strip.some((t) => t.id === id)) this.strip = [tileOf(id)];
  }

  #rebuild(id: string): void {
    const tiles: StripTile[] = [tileOf(id)];
    for (const [side, add] of [
      ['previous_image_id', (t: StripTile) => tiles.unshift(t)],
      ['next_image_id', (t: StripTile) => tiles.push(t)],
    ] as const) {
      let at = this.#known.get(id);
      for (let i = 0; i < this.reach && at; i++) {
        const next = at[side];
        if (!next) break;
        add(tileOf(next));
        at = this.#known.get(next);
      }
    }
    this.strip = tiles;
  }
}
