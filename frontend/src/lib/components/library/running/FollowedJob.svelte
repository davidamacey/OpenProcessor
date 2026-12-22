<script lang="ts">
  /**
   * One job this screen started, followed to its end: its state while it runs, then that it
   * finished, or the served message that says why not. Following stops when the screen closes.
   */
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { followJob } from '$lib/jobs/followJob';
  import { opStatusLine } from '$lib/labelOps/opStatusLine';
  import { JOB_DONE_STATUSES, type JobView } from '$lib/types_jobs';

  interface Props {
    jobId: string;
    label: string;
    /** True while the job is being followed, so the act that started it can wait. */
    busy?: boolean;
    /** The job left the statuses it moves out of by itself: read the screen again. */
    onended: (job: JobView) => void;
  }
  let { jobId, label, busy = $bindable(false), onended }: Props = $props();

  let job = $state.raw<JobView | null>(null);
  let ended = $state(false);
  let lost = $state<string | null>(null);
  const ctrl = new AbortController();

  async function follow(): Promise<void> {
    lost = null;
    busy = true;
    try {
      const last = await followJob(jobId, {
        signal: ctrl.signal,
        onUpdate: (j) => (job = j),
      });
      job = last;
      ended = true;
      onended(last);
    } catch (e) {
      if (!ctrl.signal.aborted) lost = apiErrorText(e);
    } finally {
      if (!ctrl.signal.aborted) busy = false;
    }
  }

  onMount(() => {
    void follow();
    return () => ctrl.abort();
  });

  /** How a job that did not finish stands, when the server gives no reason of its own. */
  const stopped = (j: JobView): string =>
    j.pause_reason ??
    opStatusLine(j, 'Running') ??
    (j.status === 'cancelled' ? 'Canceled' : 'Interrupted');
  const failure = $derived(
    ended && job?.status === 'failed'
      ? (job.error_message ?? 'The job failed without a message.')
      : null,
  );
</script>

<div class="text-meta text-fg-2" aria-live="polite" data-testid="followed-job">
  {#if lost}
    <p class="text-danger-text" role="alert">
      The state of {label} could not be read: {lost}
    </p>
    <Button size="sm" data-testid="followed-job-retry" onclick={() => void follow()}>
      Check again
    </Button>
  {:else if failure}
    <p class="text-danger-text" role="alert">{label} failed: {failure}</p>
  {:else if ended && job && JOB_DONE_STATUSES.includes(job.status)}
    <p>
      {label} finished{job.status === 'completed_with_errors' ? ' with errors' : ''}
    </p>
    {#if job.error_message}<p class="text-warn-text">{job.error_message}</p>{/if}
  {:else if ended && job}
    <p>{label}: {stopped(job)}</p>
  {:else}
    <p>{label}: {opStatusLine(job, 'Running') ?? 'Starting'}</p>
  {/if}
</div>
