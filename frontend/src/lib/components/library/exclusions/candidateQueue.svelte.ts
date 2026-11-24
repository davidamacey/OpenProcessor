/**
 * The review of a rule's candidates, one photo at a time, best match first as the server orders
 * them. A decision goes to the server and the list is read again, so the next photo takes the
 * place of the one decided; skipping only moves on. Nothing here ranks or counts.
 */
import type { ExclusionCandidatePhoto } from '$contracts/ts/libraryWire';
import type { CursorList } from '$lib/components/library/people/cursorList.svelte';
import {
  decideCandidates,
  type Decision,
} from '$lib/components/library/exclusions/exclusionActs';

/** Read the next page when this few photos are left ahead. */
const PREFETCH_AHEAD = 5;

export class CandidateQueue {
  index = $state(0);
  busy = $state(false);

  readonly list: CursorList<ExclusionCandidatePhoto>;
  readonly #ruleId: string;

  constructor(list: CursorList<ExclusionCandidatePhoto>, ruleId: string) {
    this.list = list;
    this.#ruleId = ruleId;
  }

  get current(): ExclusionCandidatePhoto | null {
    return this.list.items[this.index] ?? null;
  }

  get position(): number {
    return this.index + 1;
  }

  get canPrev(): boolean {
    return this.#stepTo(-1) !== null;
  }

  get canNext(): boolean {
    return this.#stepTo(1) !== null;
  }

  prev(): void {
    this.#move(-1);
  }

  /** Moves on without a decision; the skipped photo stays in the queue. */
  next(): void {
    this.#move(1);
  }

  #stepTo(by: -1 | 1): number | null {
    const to = this.index + by;
    return to >= 0 && to < this.list.items.length ? to : null;
  }

  #move(by: -1 | 1): void {
    const to = this.#stepTo(by);
    if (to === null) return;
    this.index = to;
    if (this.list.items.length - to <= PREFETCH_AHEAD) void this.list.more();
  }

  /** Decides the photo on screen; the next one takes its place. False when the write failed. */
  async decide(decision: Decision): Promise<boolean> {
    const photo = this.current;
    if (!photo || this.busy) return false;
    this.busy = true;
    const ok = await decideCandidates(
      this.#ruleId,
      [photo.image_id],
      decision,
      () => void this.refresh(),
    );
    this.busy = false;
    return ok;
  }

  /** Reads the queue again (after a decision or an undo), keeping the place. */
  async refresh(): Promise<void> {
    await this.list.load(true);
    this.index = Math.min(this.index, Math.max(0, this.list.items.length - 1));
  }
}
