<script lang="ts">
  /**
   * Where face grouping stands, on the People screen: when it last ran, how many faces are
   * not in a group yet (both served), and the button that groups the new faces. The run is the
   * screen's to follow; `version` moves when the people changed, and the status is read again.
   * Without the status the button still works.
   */
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { GroupingStatus } from '$contracts/ts/libraryWire';
  import { getGroupingStatus } from '$lib/api_libraryPeople';
  import { pluralTotal } from '$lib/format/count';
  import { formatInstant } from '$lib/format/date';

  interface Props {
    version: number;
    /** A grouping run is under way. */
    busy: boolean;
    ongroup: () => void;
  }
  let { version, busy, ongroup }: Props = $props();

  let status = $state<GroupingStatus | null>(null);
  let phase = $state<'loading' | 'ready' | 'failed'>('loading');

  async function read(signal: AbortSignal): Promise<void> {
    try {
      status = await getGroupingStatus(signal);
      phase = 'ready';
    } catch (e) {
      if (signal.aborted) return;
      phase = 'failed';
    }
  }

  $effect(() => {
    void version;
    const ctrl = new AbortController();
    void read(ctrl.signal);
    return () => ctrl.abort();
  });

  const when = formatInstant;
</script>

<div
  class="mb-4 flex flex-wrap items-center gap-x-4 gap-y-2 text-body text-fg-2"
  data-testid="grouping-status"
>
  {#if phase === 'loading'}
    <Skeleton lines={1} class="w-64" />
  {:else if phase === 'failed'}
    <span>The grouping status could not be read.</span>
  {:else if status}
    <span>
      {#if status.last_run_at}
        Last grouped {when(status.last_run_at)}.
      {:else}
        Faces have not been grouped yet.
      {/if}
      {#if status.faces_unassigned_unknown}
        Many faces may not be in a group yet.
      {:else if status.faces_unassigned > 0}
        <span class="tabular-nums">
          {pluralTotal(status.faces_unassigned, status.faces_unassigned_capped, 'face')}
        </span> not in a group yet.
      {/if}
    </span>
  {/if}
  <Button size="sm" icon="refresh-cw" loading={busy} onclick={ongroup}>
    Group new faces
  </Button>
</div>
