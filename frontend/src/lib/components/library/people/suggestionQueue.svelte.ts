/**
 * The "same person?" queue: the suggestions of one person, one at a time, closest first as the
 * server orders them. A verdict goes to the server and the queue reads again, so the next face
 * takes the place of the one judged; skipping only moves on. Nothing here ranks or counts.
 */
import type { FaceCard } from '$contracts/ts/libraryWire';
import { judgeFaces, type FaceVerdict } from '$lib/components/library/people/peopleActs';
import type { CursorList } from '$lib/components/library/people/cursorList.svelte';

/** Read the next page when this few faces are left ahead. */
const PREFETCH_AHEAD = 5;

export class SuggestionQueue {
  /** Where the person is in the list: the face on screen is `list.items[index]`. */
  index = $state(0);
  busy = $state(false);

  readonly list: CursorList<FaceCard>;
  readonly #personId: string;
  readonly #name: () => string | null;

  constructor(list: CursorList<FaceCard>, personId: string, name: () => string | null) {
    this.list = list;
    this.#personId = personId;
    this.#name = name;
  }

  get current(): FaceCard | null {
    return this.list.items[this.index] ?? null;
  }

  /** The face number shown ("3 of 7"): its place in the served total. */
  get position(): number {
    return this.index + 1;
  }

  get canPrev(): boolean {
    return this.index > 0;
  }

  get canNext(): boolean {
    return this.index < this.list.items.length - 1;
  }

  prev(): void {
    if (this.canPrev) this.index -= 1;
  }

  /** Moves on without a verdict; the skipped face stays in the queue. */
  next(): void {
    if (!this.canNext) return;
    this.index += 1;
    if (this.list.items.length - this.index <= PREFETCH_AHEAD) void this.list.more();
  }

  /** Confirms or rejects the face on screen; the next one takes its place. */
  async judge(verdict: FaceVerdict): Promise<boolean> {
    const face = this.current;
    if (!face || this.busy) return false;
    this.busy = true;
    const ok = await judgeFaces(
      verdict,
      this.#personId,
      this.#name(),
      [face.face_id],
      () => void this.refresh(),
    );
    this.busy = false;
    return ok;
  }

  /** Reads the queue again (after a verdict or an undo), keeping the place. */
  async refresh(): Promise<void> {
    await this.list.load(true);
    this.index = Math.min(this.index, Math.max(0, this.list.items.length - 1));
  }
}
