<script lang="ts">
  /**
   * The copies a target can be restored to, newest first, read by the served cursor. Each row
   * says what the copy holds (the served label and summary), how big it is and whether it was
   * checked; "Restore" opens the restore dialog for that point. The parent keys this component
   * to read the list again after a backup.
   */
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { RestorePoint, RestorePoints } from '$contracts/ts/libraryWire';
  import { getRestorePoints } from '$lib/api_backup';
  import { formatBytes } from '$lib/format/bytes';
  import { formatInstant } from '$lib/format/date';
  import { maintenance } from '$stores/maintenance.svelte';
  import RestoreDialog from './RestoreDialog.svelte';

  interface Props {
    targetId: string;
  }
  let { targetId }: Props = $props();

  let list = $state<RestorePoints | null>(null);
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let moreBusy = $state(false);
  let moreError = $state<unknown>(null);
  let chosen = $state<RestorePoint | null>(null);
  const ctrl = new AbortController();

  async function load(): Promise<void> {
    status = 'loading';
    try {
      list = await getRestorePoints(targetId, null, ctrl.signal);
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
      const next = await getRestorePoints(targetId, list.next_cursor, ctrl.signal);
      list = { ...next, points: [...list.points, ...next.points] };
    } catch (e) {
      if (!ctrl.signal.aborted) moreError = e;
    } finally {
      moreBusy = false;
    }
  }

  function open(point: RestorePoint): void {
    if (maintenance.state.level === 'off') chosen = point;
  }

  onMount(() => {
    void load();
    return () => ctrl.abort();
  });
</script>

<div data-testid="restore-points">
  {#if status === 'loading'}
    <Skeleton lines={3} />
  {:else if status === 'failed'}
    <ErrorState title="The copies did not load" {error} onretry={() => void load()} />
  {:else if list && list.points.length === 0}
    <EmptyState
      icon="archived"
      title="There is no copy to restore yet"
      description="Back up now to make the first one."
    />
  {:else if list}
    <ul class="divide-y divide-line rounded-card border border-line">
      {#each list.points as point (point.run_id)}
        <li
          class="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 p-3"
          data-testid="restore-point"
        >
          <div class="min-w-0 flex-1">
            <p class="text-body font-semibold text-fg-1">
              {point.taken_at ? formatInstant(point.taken_at) : point.label}
            </p>
            <p class="text-body text-fg-2">{point.summary}</p>
            <p class="flex flex-wrap items-center gap-2 text-meta text-fg-3">
              <span class="tabular-nums">{formatBytes(point.size_bytes)}</span>
              <span data-testid="point-checked">
                {#if point.verified}
                  <Chip
                    tone="success"
                    icon="circle-check"
                    title={`Restore test passed ${formatInstant(point.verified_at)}`}
                  >
                    Restore tested
                  </Chip>
                {:else}
                  <Chip
                    icon="circle-help"
                    title="No restore test has been run on this copy"
                  >
                    Not tested yet
                  </Chip>
                {/if}
              </span>
            </p>
          </div>
          <Button
            icon="rotate-ccw"
            class="touch:min-h-11"
            disabled={maintenance.state.level !== 'off'}
            disabledReason={maintenance.state.message}
            data-testid="restore-open"
            onclick={() => open(point)}
          >
            Restore
          </Button>
        </li>
      {/each}
    </ul>
    {#if list.next_cursor}
      <InfiniteFooter
        shown={list.points.length}
        total={list.total}
        capped={list.total_capped}
        unknown={list.total_unknown}
        noun="copies"
        loading={moreBusy}
        error={moreError}
        testid="restore-points-more"
        onmore={more}
      />
    {/if}
  {/if}
</div>

{#if chosen}
  <RestoreDialog {targetId} point={chosen} onclose={() => (chosen = null)} />
{/if}
