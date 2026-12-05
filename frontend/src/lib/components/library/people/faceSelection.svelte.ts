/**
 * What is chosen in a grid of faces: single faces (click or tap, a shift range, the keys), the
 * faces loaded so far, or the whole list. The whole list is a filter and the faces turned off
 * inside it, never a list of ids the grid has not loaded: the server reads the list itself, so
 * "Select all 4,200" is one small request. The count of a whole list is the served total less the
 * faces turned off.
 */
import { SvelteSet } from 'svelte/reactivity';
import type { FaceSelect } from '$contracts/ts/libraryWire';
import type { FaceBatch } from '$lib/api_libraryPeople';
import { formatCount } from '$lib/format/count';

/** The most faces one act takes (the server's bound). */
export const FACES_AT_ONCE = 5000;

/** What the list the grid shows is, for the server: its source and, for a person's faces, the
 *  state it is narrowed to. */
export type FaceListSource = Pick<FaceSelect, 'source' | 'state'>;

export class FaceSelection {
  /** The faces chosen one by one (or as the loaded ones). Not used while `whole`. */
  readonly chosen = new SvelteSet<string>();
  /** The faces turned off inside a whole-list selection. */
  readonly off = new SvelteSet<string>();
  /** Every face of the list is chosen, less `off`. */
  whole = $state(false);
  #anchor = $state<string | null>(null);
  readonly #total: () => number;
  readonly #source: () => FaceListSource;

  constructor(total: () => number, source: () => FaceListSource) {
    this.#total = total;
    this.#source = source;
  }

  get count(): number {
    return this.whole ? Math.max(0, this.#total() - this.off.size) : this.chosen.size;
  }

  get empty(): boolean {
    return this.count === 0;
  }

  /** Why an act cannot take this selection; null when it can. */
  get tooMany(): string | null {
    return this.count > FACES_AT_ONCE
      ? `At most ${formatCount(FACES_AT_ONCE)} faces at once: choose fewer.`
      : null;
  }

  has(id: string): boolean {
    return this.whole ? !this.off.has(id) : this.chosen.has(id);
  }

  /** Turns one face on or off; it becomes the start of the next range. */
  toggle(id: string): void {
    const held = this.whole ? this.off : this.chosen;
    if (held.has(id)) held.delete(id);
    else held.add(id);
    this.#anchor = id;
  }

  /** A press on a face: with Shift, every face from the last one toggled to this one (in the order
   *  shown) is chosen; else it is toggled. */
  press(id: string, e: { shiftKey: boolean }, shown: readonly string[]): void {
    if (e.shiftKey && this.#anchor !== null) this.extendTo(id, shown);
    else this.toggle(id);
  }

  /** Chooses every face from the last one toggled to `id`; with no start, just `id`. */
  extendTo(id: string, shown: readonly string[]): void {
    const from = this.#anchor === null ? -1 : shown.indexOf(this.#anchor);
    const to = shown.indexOf(id);
    if (from < 0 || to < 0) {
      if (!this.has(id)) this.toggle(id);
      return;
    }
    const [lo, hi] = from <= to ? [from, to] : [to, from];
    for (let i = lo; i <= hi; i++) {
      if (this.whole) this.off.delete(shown[i]!);
      else this.chosen.add(shown[i]!);
    }
    this.#anchor = id;
  }

  /** Chooses the faces loaded so far (and only those). */
  selectLoaded(shown: readonly string[]): void {
    this.whole = false;
    this.off.clear();
    this.chosen.clear();
    for (const id of shown) this.chosen.add(id);
  }

  /** Chooses every face of the list, loaded or not. */
  selectAll(): void {
    this.whole = true;
    this.chosen.clear();
    this.off.clear();
    this.#anchor = null;
  }

  clear(): void {
    this.whole = false;
    this.chosen.clear();
    this.off.clear();
    this.#anchor = null;
  }

  /** Forgets faces an act took off the list. */
  forget(gone: Iterable<string>): void {
    for (const id of gone) {
      this.chosen.delete(id);
      this.off.delete(id);
    }
  }

  /** The selection as the server takes it: ids, or the list with the faces turned off. */
  batch(extra: Pick<FaceBatch, 'dry_run' | 'expected_count'> = {}): FaceBatch {
    if (!this.whole) return { face_ids: [...this.chosen], ...extra };
    return {
      select: { ...this.#source(), except_face_ids: [...this.off] },
      ...extra,
    };
  }
}
