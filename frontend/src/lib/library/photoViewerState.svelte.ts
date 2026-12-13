/**
 * What the photo viewer shows: the photo with its served detail, its place in the served
 * context (the neighbours the arrows step to) and a filmstrip of the photos around it. One read
 * of the neighbours route answers the whole window the strip shows, a bounded reach each way, and
 * every answer is kept with the windows of the photos inside it, so stepping to one of them is
 * answered at once and reads only to fill the side that ran out. Neighbours failing does not
 * fail the photo: it opens, with stepping off.
 *
 * Every open is its own: it owns an abort signal, and an answer that arrives after a later open
 * began (or after the viewer was disposed) writes nothing, so the photo shown, its place and the
 * strip always belong to the photo asked for last. The kept answers are tagged with the epoch of
 * the context they were read in, so an answer read for another list (a filter changed under it)
 * can never fill this one.
 */
import type {
  PhotoDetail,
  PhotoNeighbours,
  PictureRedaction,
} from '$contracts/ts/libraryWire';
import { getPhotoDetail, getPhotoNeighbours } from '$lib/api_libraryMetadata';
import {
  MAX_NEIGHBOUR_REACH,
  around,
  covers,
  fill,
  heldFromRead,
  kindHeld,
  stripIds,
  type Held,
} from '$lib/library/neighbourWindow';
import { neighboursQuery, type ViewerContext } from '$lib/library/viewerContext';

/** How many photos the filmstrip shows on each side of the open one until the strip is measured. */
export const STRIP_REACH = 3;

export interface StripTile {
  id: string;
  /** The served thumbnail (with its `c` cache key); absent until a read serves one for the photo. */
  thumbUrl: string | undefined;
  /** What is drawn over the thumbnail (the served blur and cover). */
  redact: PictureRedaction;
}

/** A photo whose redaction nothing served is covered whole. */
const UNKNOWN: PictureRedaction = { redact: [], redact_pending: true };

export class PhotoViewerState {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  detail = $state.raw<PhotoDetail | null>(null);
  /** The neighbours read failed: the photo shows, stepping and the filmstrip do not. */
  contextFailed = $state(false);
  strip = $state.raw<StripTile[]>([]);
  /** The photo asked for last: the filmstrip marks it at once, while its detail is on the way. */
  activeId = $state('');

  /** The photos the strip holds each side of the open one: what its measured width fits, at most
   *  what one read can ask for. */
  reach = $state(STRIP_REACH);

  #imageId = '';
  #ctx: ViewerContext | null = null;
  #neighbours = $state.raw<PhotoNeighbours | null>(null);
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- a read cache: nothing renders from it, `strip` and `#neighbours` are the reactive outputs
  readonly #held = new Map<string, Held>();
  /** The served thumbnail of each photo a kept read listed, dropped with the windows so a changed
   *  photo's new `c` is never mixed with an old one. */
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- a read cache: `strip` is the reactive output
  readonly #thumbs = new Map<string, string>();
  /** What is drawn over each thumbnail of `#thumbs`, kept and dropped with it. */
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- a read cache: `strip` is the reactive output
  readonly #redactions = new Map<string, PictureRedaction>();
  /** Bumped whenever the kept answers are dropped; a read started before that may not keep its answer. */
  #epoch = 0;
  #ctrl = new AbortController();
  #loading: Promise<void> | null = null;

  get previousId(): string | null {
    return this.#neighbours?.before[0] ?? null;
  }
  get nextId(): string | null {
    return this.#neighbours?.after[0] ?? null;
  }
  /** The served previews of the previous and the next photo, which the viewer loads while the
   *  open one is looked at so a step shows its picture at once. A video has no picture worth
   *  loading ahead, and a side with nothing served (the list's end) adds none. */
  get preloadUrls(): string[] {
    const n = this.#neighbours;
    if (!n) return [];
    return [
      n.before_kinds[0] === 'video' ? '' : (n.before_preview_urls[0] ?? ''),
      n.after_kinds[0] === 'video' ? '' : (n.after_preview_urls[0] ?? ''),
    ].filter((url) => url !== '');
  }
  /** The photo a step towards `side` opens. A photo at the edge of the window read for its
   *  neighbour has no neighbour on that side until its own read is in, so a key pressed in that
   *  gap waits for the read instead of being dropped; null at the list's own end. */
  async neighbourToStep(side: 'before' | 'after'): Promise<string | null> {
    const known = this.#neighbours?.[side][0];
    if (known) return known;
    await this.#loading;
    return this.#neighbours?.[side][0] ?? null;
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
    // Stepping always starts from the photo being opened: its neighbours when the window read
    // for another photo holds it, else none until they arrive, never the last photo's.
    const have = this.#held.get(imageId);
    this.#neighbours = have?.n ?? null;
    this.#recentre(imageId);
    const detail = getPhotoDetail(imageId, ctrl.signal);
    const around = this.#read(imageId, ctx, ctrl.signal);
    if (!(await this.#showDetail(detail, ctrl.signal))) return;
    let n = await around;
    if (ctrl.signal.aborted) return;
    // The strip was measured wider while this read was out: one more read fills it.
    if (n && n !== have && !covers(n, this.reach)) {
      n = await this.#read(imageId, ctx, ctrl.signal);
      if (ctrl.signal.aborted) return;
    }
    this.#neighbours = n?.n ?? null;
    this.contextFailed = n === null;
    this.#rebuild(imageId);
  }

  /** Shows the photo's detail, or the error that failed it; false when the open is over (it failed
   *  or a later open took the viewer). */
  async #showDetail(detail: Promise<PhotoDetail>, signal: AbortSignal): Promise<boolean> {
    try {
      const loaded = await detail;
      // A photo opened after this one began owns the viewer, whenever this answer arrives.
      if (signal.aborted) return false;
      this.detail = loaded;
      // The open photo's own tile: the neighbours serve no thumbnail for the photo they were read for.
      if (!this.#thumbs.has(loaded.image_id)) {
        this.#thumbs.set(loaded.image_id, loaded.preview_url);
        this.#redactions.set(loaded.image_id, {
          redact: loaded.redact,
          redact_pending: loaded.redact_pending,
        });
      }
      this.status = 'ready';
      return true;
    } catch (e) {
      if (!signal.aborted) {
        this.error = e;
        this.status = 'failed';
      }
      return false;
    }
  }

  /** Sets how many photos the strip holds each side (at most one read's reach) and reads the
   *  window of the photo open now when the one held is narrower. A strip that gets narrower
   *  keeps its tiles and reads nothing. */
  setReach(reach: number): void {
    const next = Math.min(reach, MAX_NEIGHBOUR_REACH);
    if (next === this.reach) return;
    this.reach = next;
    const have = this.#held.get(this.#imageId);
    if (!this.#ctx || !have) return;
    this.#rebuild(this.#imageId);
    if (!covers(have, next))
      void this.#refill(this.#imageId, this.#ctx, this.#ctrl.signal);
  }

  /** Reads the photo's detail again (after an edit); what was kept of the list is read again too,
   *  an edit may have moved the photo in it. */
  async refresh(): Promise<void> {
    if (!this.#ctx) return;
    this.#forget();
    await (this.#loading = this.#open(this.#imageId, this.#ctx));
  }

  /** Forgets the windows read so far: the context changed under the viewer (a photo left it). */
  forgetContext(): void {
    this.#forget();
  }

  dispose(): void {
    this.#ctrl.abort();
  }

  #forget(): void {
    this.#held.clear();
    this.#thumbs.clear();
    this.#redactions.clear();
    this.#epoch++;
  }

  /** The window of `id` at the strip's reach: the one held when it fills the strip, else one read
   *  of the route. A failed read answers the narrower window held, or none. */
  async #read(id: string, ctx: ViewerContext, signal: AbortSignal): Promise<Held | null> {
    const have = this.#held.get(id);
    if (have && covers(have, this.reach)) return have;
    const reach = this.reach;
    const epoch = this.#epoch;
    try {
      const answer = await getPhotoNeighbours(id, neighboursQuery(ctx, reach), signal);
      const read = heldFromRead(answer, reach);
      if (epoch === this.#epoch) this.#keep(id, read);
      return read;
    } catch {
      // The photo still opens without its context; the viewer says stepping is unavailable.
      return have ?? null;
    }
  }

  /** Keeps a read, and the window of every other photo in it unless one held fills a strip better. */
  #keep(id: string, read: Held): void {
    // The route does not say what the photo it was read for is; a window that lists it does, and
    // otherwise it is taken for a photo, the kind most of a library is.
    const kind = kindHeld(id, this.#held.values()) ?? 'photo';
    this.#held.set(id, read);
    const { before, after, before_thumbnail_urls: bu, after_thumbnail_urls: au } = read.n;
    before.forEach((other, i) => {
      this.#thumbs.set(other, bu[i] ?? '');
      this.#redactions.set(other, read.n.before_redactions[i] ?? UNKNOWN);
    });
    after.forEach((other, i) => {
      this.#thumbs.set(other, au[i] ?? '');
      this.#redactions.set(other, read.n.after_redactions[i] ?? UNKNOWN);
    });
    const own = {
      thumbnailUrl: this.#thumbs.get(id) ?? '',
      redaction: this.#redactions.get(id) ?? UNKNOWN,
    };
    for (const [other, derived] of around(id, kind, own, read)) {
      const held = this.#held.get(other);
      if (!held || fill(derived) >= fill(held)) this.#held.set(other, derived);
    }
  }

  async #refill(id: string, ctx: ViewerContext, signal: AbortSignal): Promise<void> {
    const n = await this.#read(id, ctx, signal);
    if (signal.aborted || id !== this.#imageId || !n) return;
    this.#neighbours = n.n;
    this.#rebuild(id);
  }

  /** The strip for a photo just asked for, before its own read is in: the window around it when
   *  one read held it, else the tiles already shown (it is one of them when it was clicked) or
   *  itself alone. */
  #recentre(id: string): void {
    if (this.#held.has(id)) this.#rebuild(id);
    else if (!this.strip.some((t) => t.id === id)) this.strip = [this.#tile(id)];
  }

  #tile(id: string): StripTile {
    return {
      id,
      thumbUrl: this.#thumbs.get(id) || undefined,
      redact: this.#redactions.get(id) ?? UNKNOWN,
    };
  }

  #rebuild(id: string): void {
    const held = this.#held.get(id);
    this.strip = (held ? stripIds(id, held.n, this.reach) : [id]).map((i) =>
      this.#tile(i),
    );
  }
}
