/**
 * A job this screen started, followed to its end with `followJob`: the state while it goes, the
 * served reason when it does not finish, and then the screen's own re-read. `dispose` stops the
 * polling when the screen closes. A refused start rejects, so the caller says it where it says
 * its other refusals.
 */
import { apiErrorText } from '$lib/api_errors';
import { followJob } from '$lib/jobs/followJob';
import { JOB_DONE_STATUSES, type JobStatus, type JobView } from '$lib/types_jobs';
import { toastStore } from '$stores/toast.svelte';

export interface StartedJob {
  id: string;
  kind_label: string;
}

const STATE_WORDS: Partial<Record<JobStatus, string>> = {
  queued: 'Waiting to start',
  cancelling: 'Cancelling',
};

export class FollowedJob {
  busy = $state(false);
  /** What the job is doing, in words; null before the first read and after the end. */
  state = $state<string | null>(null);
  failure = $state<string | null>(null);
  #ctrl = new AbortController();

  async run(start: () => Promise<StartedJob>, onended?: () => unknown): Promise<void> {
    if (this.busy) return;
    this.busy = true;
    this.failure = null;
    const { signal } = this.#ctrl;
    try {
      const { id, kind_label: label } = await start();
      if (signal.aborted) return;
      toastStore.success(`${label} started`);
      this.state = `${label}: started`;
      let ended: JobView;
      try {
        ended = await followJob(id, {
          signal,
          onUpdate: (job) =>
            (this.state = `${label}: ${STATE_WORDS[job.status] ?? 'Running'}`),
        });
      } catch (e) {
        if (!signal.aborted)
          this.failure = `${label}: the status could not be read. ${apiErrorText(e)}`;
        return;
      }
      if (JOB_DONE_STATUSES.includes(ended.status))
        toastStore.success(`${label} finished`);
      else this.failure = ended.error_message ?? `${label} did not finish`;
      await onended?.();
    } finally {
      this.busy = false;
      this.state = null;
    }
  }

  dispose(): void {
    this.#ctrl.abort();
  }
}
