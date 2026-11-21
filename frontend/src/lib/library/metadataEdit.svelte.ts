/**
 * One metadata edit as a dialog drives it: a dry run that asks the server what the edit would
 * change (checked once the input settles, the newest answer wins), then the real write with a
 * message that carries the served count and an Undo that withdraws the recorded operation. A
 * large edit comes back as a job: it is followed, and its end is told. The words of a refusal
 * are the server's own.
 */
import type { MetadataOpResponse } from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { undoLibraryOperation } from '$lib/api_library';
import { plural } from '$lib/format/plural';
import { followJob } from '$lib/jobs/followJob';
import { toastStore } from '$stores/toast.svelte';

/** Sends the edit; `dry` asks only what it would change. */
export type EditCall = (dry: boolean) => Promise<MetadataOpResponse>;

const SETTLE_MS = 300;
const UNDO_TTL_MS = 8000;

export class EditSession {
  status = $state<'idle' | 'checking' | 'ready' | 'applying' | 'failed'>('idle');
  preview = $state.raw<MetadataOpResponse | null>(null);
  error = $state<string | null>(null);
  #seq = 0;
  #timer: ReturnType<typeof setTimeout> | undefined;

  /** Asks the dry run once the input has been still for a moment. */
  schedule(call: EditCall): void {
    clearTimeout(this.#timer);
    const mine = ++this.#seq;
    this.status = 'checking';
    this.error = null;
    this.#timer = setTimeout(() => void this.#check(call, mine), SETTLE_MS);
  }

  /** Forgets the pending check and the answer shown (the input is no longer a valid edit). */
  reset(): void {
    clearTimeout(this.#timer);
    this.#seq++;
    this.status = 'idle';
    this.preview = null;
    this.error = null;
  }

  async #check(call: EditCall, mine: number): Promise<void> {
    try {
      const answer = await call(true);
      if (mine !== this.#seq) return;
      this.preview = answer;
      this.status = 'ready';
    } catch (e) {
      if (mine !== this.#seq) return;
      this.preview = null;
      this.error = apiErrorText(e);
      this.status = 'failed';
    }
  }

  /** Writes the edit. `done` words what happened for the served count ("3 photos"); `changed`
   *  re-reads the screen after the write and after an undo. False when the server refused (the
   *  reason stays in the dialog). */
  async apply(
    call: EditCall,
    done: (photos: string) => string,
    changed: () => void,
  ): Promise<boolean> {
    clearTimeout(this.#timer);
    this.#seq++;
    this.status = 'applying';
    try {
      const answer = await call(false);
      const photos = plural(answer.n_media, 'photo');
      if (answer.job_id) {
        toastStore.push({ kind: 'info', text: `Changing ${photos} in the background` });
        void this.#finishJob(answer.job_id, done(photos), changed);
      } else {
        toastStore.push({
          kind: 'success',
          text: done(photos),
          ttl_ms: UNDO_TTL_MS,
          ...(answer.op_id
            ? { action: { label: 'Undo', run: () => void undo(answer.op_id!, changed) } }
            : {}),
        });
        changed();
      }
      this.status = 'idle';
      return true;
    } catch (e) {
      this.error = apiErrorText(e);
      this.status = 'failed';
      return false;
    }
  }

  async #finishJob(jobId: string, text: string, changed: () => void): Promise<void> {
    try {
      const job = await followJob(jobId);
      if (job.status === 'completed' || job.status === 'completed_with_errors') {
        toastStore.success(text);
      } else {
        toastStore.error(job.error_message ?? 'The change did not finish. Try it again.');
      }
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
    changed();
  }
}

async function undo(opId: string, changed: () => void): Promise<void> {
  try {
    await undoLibraryOperation(opId);
    toastStore.success('Undone');
  } catch (e) {
    toastStore.error(apiErrorText(e));
  }
  changed();
}
