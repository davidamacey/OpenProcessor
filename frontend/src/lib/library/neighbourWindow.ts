/**
 * The window of photos the neighbours route serves around one photo, and what a step inside it
 * already knows. A read answers `reach` photos each side in one request; the photos of that window
 * are the same list, so stepping to one of them is answered from it (its own window is a slice) and
 * only the side that ran out is read again.
 */
import type { PhotoNeighbours } from '$contracts/ts/libraryWire';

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

/** The photos of the window in list order, with the photo it was read for at `at`. */
function ordered(id: string, n: PhotoNeighbours): { ids: string[]; at: number } {
  return { ids: [...n.before].reverse().concat(id, n.after), at: n.before.length };
}

/** Every other photo of the window as if it had been read: its own before and after are the slices
 *  of the same list, its place shifts by how far it is from the photo read. */
export function around(id: string, held: Held): Map<string, Held> {
  const { ids, at } = ordered(id, held.n);
  const out = new Map<string, Held>();
  ids.forEach((other, j) => {
    if (j === at) return;
    const before = ids.slice(0, j).reverse();
    const after = ids.slice(j + 1);
    out.set(other, {
      n: {
        ...held.n,
        before,
        after,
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
