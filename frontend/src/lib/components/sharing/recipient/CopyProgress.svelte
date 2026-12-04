<script lang="ts">
  /**
   * The contributor's copy from their own library into a shared album: how far it is while it
   * runs (the served status route, read every two seconds) and, when it ends, the served sentence
   * and the three counts (added, not added, left out by their own rules). The copy runs as the
   * album's owner, so the job routes do not show it; nothing here words an outcome itself.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { JobRefWire, SharedCopyStatus } from '$contracts/ts/libraryWire';
  import { getSharedCopy } from '$lib/api_sharing';

  interface Props {
    shareId: string;
    job: JobRefWire;
    /** The album's photos are read again. */
    onrefresh: () => void;
    ondismiss: () => void;
  }
  let { shareId, job, onrefresh, ondismiss }: Props = $props();

  const POLL_MS = 2000;
  const ENDED = ['completed', 'completed_with_errors', 'failed', 'cancelled'];

  let copy = $state.raw<SharedCopyStatus | null>(null);
  const ended = $derived(copy !== null && ENDED.includes(copy.status));
  const failed = $derived(ended && copy?.result === null);

  $effect(() => {
    const ctrl = new AbortController();
    let reading = false;
    const timer = setInterval(() => {
      if (reading) return;
      reading = true;
      getSharedCopy(shareId, job.id, ctrl.signal)
        .then((got) => {
          copy = got;
          if (ENDED.includes(got.status)) clearInterval(timer);
        })
        .catch(() => undefined) // a read that failed is tried again at the next tick
        .finally(() => (reading = false));
    }, POLL_MS);
    return () => {
      clearInterval(timer);
      ctrl.abort();
    };
  });
</script>

<div
  class="mb-3 flex flex-wrap items-center gap-2 rounded-card border border-line bg-surface-1 px-3 py-2 text-body text-fg-1"
  role="status"
  data-testid="copying"
>
  <Icon
    name={!ended ? 'loader-circle' : failed ? 'triangle-alert' : 'circle-check'}
    class={ended
      ? failed
        ? 'text-danger-text'
        : 'text-success-text'
      : 'animate-spin text-fg-2'}
  />
  <div class="min-w-0 flex-1">
    {#if ended && copy}
      <p>{copy.message}</p>
      {#if copy.result}
        <ul class="mt-1 flex flex-wrap gap-x-4 text-meta text-fg-2">
          <li data-testid="copy-added">Added {copy.result.added}</li>
          <li data-testid="copy-not-added">Not added {copy.result.not_added}</li>
          <li data-testid="copy-left-out">
            Left out by your rules {copy.result.left_out_by_rules}
          </li>
        </ul>
      {/if}
    {:else}
      <p>{job.label}</p>
      {#if copy?.done != null && copy.total != null}
        <p class="text-meta text-fg-2" data-testid="copy-progress">
          {copy.done} of {copy.total}
        </p>
      {/if}
    {/if}
  </div>
  {#if ended}
    <Button size="sm" icon="refresh-cw" onclick={onrefresh} data-testid="copy-refresh">
      Show new photos
    </Button>
    <Button size="sm" variant="ghost" icon="x" aria-label="Dismiss" onclick={ondismiss} />
  {/if}
</div>
