/**
 * The window of photos the neighbours route serves around one photo, and what a step inside it
 * already knows. A read answers `reach` photos each side in one request; the photos of that window
 * are the same list, so stepping to one of them is answered from it (its own window is a slice) and
 * only the side that ran out is read again.
 */
import type { PhotoNeighbours, PictureRedaction } from '$contracts/ts/libraryWire';

/** The most photos each side one read can ask for: the route's `reach` maximum, which
 *  `neighbourWindow.test.ts` pins to the generated contract. */
export const MAX_NEIGHBOUR_REACH = 25;

/** A neighbours answer and how many photos each side it is known to hold: `Infinity` on a side
 *  where the list ended (a window shorter than asked is the list's own edge, not a gap). */
export interface Held {
  n: PhotoNeighbours;
  before: number;
  after: number;
}

/** What a read of `reach` answered. */
export function heldFromRead(n: PhotoNeighbours, reach: number): Held {
  return {
    n,
    before: n.before.length < reach ? Infinity : reach,
    after: n.after.length < reach ? Infinity : reach,
  };
}

/** Whether `held` already fills a strip of `reach` photos each side. */
export function covers(held: Held, reach: number): boolean {
  return held.before >= reach && held.after >= reach;
}

/** The kind another held window names for `id`, when one lists it as a neighbour. */
export function kindHeld(id: string, windows: Iterable<Held>): string | null {
  for (const { n } of windows) {
    const b = n.before.indexOf(id);
    if (b >= 0) return n.before_kinds[b] ?? null;
    const a = n.after.indexOf(id);
    if (a >= 0) return n.after_kinds[a] ?? null;
  }
  return null;
}

/** What is known of the photo a window was read for, which the route lists no picture for: its served
 *  thumbnail ('' when none is known) and what is drawn over it. */
export interface OwnPicture {
  thumbnailUrl: string;
  redaction: PictureRedaction;
}

/** The photos of the window in list order, with the photo it was read for at `at`. */
function ordered(
  id: string,
  kind: string,
  own: OwnPicture,
  n: PhotoNeighbours,
): {
  ids: string[];
  kinds: string[];
  urls: string[];
  previews: string[];
  redactions: PictureRedaction[];
  at: number;
} {
  return {
    ids: [...n.before].reverse().concat(id, n.after),
    kinds: [...n.before_kinds].reverse().concat(kind, n.after_kinds),
    urls: [...n.before_thumbnail_urls]
      .reverse()
      .concat(own.thumbnailUrl, n.after_thumbnail_urls),
    redactions: [...n.before_redactions]
      .reverse()
      .concat(own.redaction, n.after_redactions),
    // The route serves no preview for the photo it was read for, and that one is on screen.
    previews: [...n.before_preview_urls].reverse().concat('', n.after_preview_urls),
    at: n.before.length,
  };
}

/** Every other photo of the window as if it had been read: its own before and after are the slices
 *  of the same list, its place shifts by how far it is from the photo read. `own` is what is known
 *  of the photo read (the route serves no picture for it). */
export function around(
  id: string,
  kind: string,
  own: OwnPicture,
  held: Held,
): Map<string, Held> {
  const { ids, kinds, urls, previews, redactions, at } = ordered(id, kind, own, held.n);
  const out = new Map<string, Held>();
  ids.forEach((other, j) => {
    if (j === at) return;
    const before = ids.slice(0, j).reverse();
    const after = ids.slice(j + 1);
    const beforeKinds = kinds.slice(0, j).reverse();
    const afterKinds = kinds.slice(j + 1);
    const beforeUrls = urls.slice(0, j).reverse();
    const afterUrls = urls.slice(j + 1);
    const beforePreviews = previews.slice(0, j).reverse();
    const afterPreviews = previews.slice(j + 1);
    const beforeRedactions = redactions.slice(0, j).reverse();
    const afterRedactions = redactions.slice(j + 1);
    out.set(other, {
      n: {
        ...held.n,
        before,
        after,
        before_kinds: beforeKinds,
        after_kinds: afterKinds,
        before_thumbnail_urls: beforeUrls,
        after_thumbnail_urls: afterUrls,
        before_preview_urls: beforePreviews,
        after_preview_urls: afterPreviews,
        before_redactions: beforeRedactions,
        after_redactions: afterRedactions,
        position: held.n.position === null ? null : held.n.position + (j - at),
      },
      before: held.before === Infinity ? Infinity : before.length,
      after: held.after === Infinity ? Infinity : after.length,
    });
  });
  return out;
}

/** How well a held answer fills a strip: the smaller side. */
export function fill(held: Held): number {
  return Math.min(held.before, held.after);
}

/** The photo's id and at most `reach` of its neighbours each side, in list order. */
export function stripIds(id: string, n: PhotoNeighbours, reach: number): string[] {
  return [...n.before.slice(0, reach).reverse(), id, ...n.after.slice(0, reach)];
}
