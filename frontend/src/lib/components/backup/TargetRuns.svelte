<script lang="ts">
  /**
   * The recent runs of one target, newest first, each in the server's own sentence (what it
   * backed up, or why it did not) and the sentence of its check. Read by the served cursor.
   */
  import { onMount } from 'svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { BackupRuns } from '$contracts/ts/libraryWire';
  import { getBackupRuns } from '$lib/api_backup';
  import { formatInstant } from '$lib/format/date';
  import { CHIP_TONES } from './targetTones';

  const STATUS_WORDS: Record<string, string> = {
    running: 'Running',
    succeeded: 'Done',
    failed: 'Failed',
    partial: 'Partial',
  };

  interface Props {
    targetId: string;
  }
  let { targetId }: Props = $props();

  let list = $state<BackupRuns | null>(null);
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let moreBusy = $state(false);
  let moreError = $state<unknown>(null);
  const ctrl = new AbortController();

  async function load(): Promise<void> {
    status = 'loading';
    try {
      list = await getBackupRuns(targetId, null, ctrl.signal);
      status = 'ready';
    } catch (e) {
      if (ctrl.signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  async function more(): Promise<void> {
    if (!list?.next_cursor || moreBusy) return;
    moreBusy = true;
    moreError = null;
    try {
      const next = await getBackupRuns(targetId, list.next_cursor, ctrl.signal);
      list = { ...next, runs: [...list.runs, ...next.runs] };
    } catch (e) {
      if (!ctrl.signal.aborted) moreError = e;
    } finally {
      moreBusy = false;
    }
  }

  onMount(() => {
    void load();
    return () => ctrl.abort();
  });
</script>

<div data-testid="target-runs">
  {#if status === 'loading'}
    <Skeleton lines={3} />
  {:else if status === 'failed'}
    <ErrorState title="The runs did not load" {error} onretry={() => void load()} />
  {:else if list && list.runs.length === 0}
    <EmptyState icon="recent" title="Nothing has run yet" />
  {:else if list}
    <ul class="divide-y divide-line rounded-card border border-line">
      {#each list.runs as run (run.run_id)}
        <li class="flex flex-col gap-0.5 p-3" data-testid="backup-run">
          <p class="flex flex-wrap items-center gap-2">
            <span data-testid="run-status">
              <Chip tone={CHIP_TONES[run.tone]}>
                {STATUS_WORDS[run.status] ?? run.status}
              </Chip>
            </span>
            {#if run.verified_at}
              <span data-testid="run-checked">
                <Chip
                  tone="success"
                  icon="circle-check"
                  title={`Checked ${formatInstant(run.verified_at)}`}
                >
                  Checked {formatInstant(run.verified_at)}
                </Chip>
              </span>
            {/if}
          </p>
          <p class="text-body text-fg-1">{run.message}</p>
          {#if run.verify}
            <p class="text-meta text-fg-2">{run.verify.message}</p>
          {/if}
          <p class="text-meta text-fg-3">
            {formatInstant(run.finished_at ?? run.started_at)}
          </p>
        </li>
      {/each}
    </ul>
    {#if list.next_cursor}
      <InfiniteFooter
        shown={list.runs.length}
        total={list.total}
        capped={list.total_capped}
        unknown={list.total_unknown}
        noun="runs"
        loading={moreBusy}
        error={moreError}
        testid="runs-more"
        onmore={more}
      />
    {/if}
  {/if}
</div>
