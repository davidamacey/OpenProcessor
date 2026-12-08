/**
 * One open stack: its members best first, and the acts on it. The server ranks and explains;
 * this holds the answer and the revision a change is written against. A top change that the
 * server refuses as stale (409) reads the stack again, so the person sees what changed.
 */
import type { LibraryOpResponse, Stack } from '$contracts/ts/libraryWire';
import { breakStack, getStack, keepStackTop, setStackTop } from '$lib/api_libraryStacks';
import { apiErrorText } from '$lib/api_errors';
import { toastStore } from '$stores/toast.svelte';

export class StackStore {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  stack = $state.raw<Stack | null>(null);
  /** The id of the member whose top change is being written. */
  busyTop = $state<string | null>(null);

  readonly groupId: string;
  #ctrl = new AbortController();

  constructor(groupId: string) {
    this.groupId = groupId;
  }

  /** Reads the stack; `quiet` keeps it on screen until the fresh answer arrives. */
  async load(quiet = false): Promise<void> {
    this.#ctrl.abort();
    this.#ctrl = new AbortController();
    const signal = this.#ctrl.signal;
    if (!quiet) this.status = 'loading';
    this.error = null;
    try {
      this.stack = await getStack(this.groupId, signal);
      this.status = 'ready';
    } catch (e) {
      if (signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  /** A person's pick of the top photo, written against the revision on screen. */
  async setTop(imageId: string): Promise<void> {
    const current = this.stack;
    if (!current || this.busyTop) return;
    this.busyTop = imageId;
    try {
      this.stack = await setStackTop(this.groupId, {
        image_id: imageId,
        expected_revision: current.revision,
      });
    } catch (e) {
      toastStore.error(apiErrorText(e));
      await this.load(true);
    } finally {
      this.busyTop = null;
    }
  }

  /** The two writes the screen runs through `runAct`, which tells the served count and offers Undo. */
  keepTop = (): Promise<LibraryOpResponse> =>
    keepStackTop(this.groupId, { dry_run: false, image_id: null });
  unstack = (): Promise<LibraryOpResponse> => breakStack(this.groupId);

  dispose(): void {
    this.#ctrl.abort();
  }
}
