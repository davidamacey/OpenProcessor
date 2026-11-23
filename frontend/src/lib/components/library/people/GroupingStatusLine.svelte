<script lang="ts">
  /**
   * Where face grouping stands, on the People screen: when it last ran, how many faces are
   * not in a group yet (both served), and the button that groups the new faces. Without the
   * status the button still works.
   */
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { GroupingStatus } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getGroupingStatus, startGrouping } from '$lib/api_libraryPeople';
  import { pluralTotal } from '$lib/format/count';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    /** The grouping run was started: the screen reads its list again when it ends. */
    onstarted?: () => void;
  }
  let { onstarted }: Props = $props();

  let status = $state<GroupingStatus | null>(null);
  let phase = $state<'loading' | 'ready' | 'failed'>('loading');
  let busy = $state(false);

  async function read(signal?: AbortSignal): Promise<void> {
    phase = 'loading';
    try {
      status = await getGroupingStatus(signal);
      phase = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      phase = 'failed';
    }
  }

  $effect(() => {
    const ctrl = new AbortController();
    void read(ctrl.signal);
    return () => ctrl.abort();
  });

  async function group(): Promise<void> {
    busy = true;
    try {
      const job = await startGrouping();
      toastStore.success(`${job.kind_label} started`);
      onstarted?.();
      void read();
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }

  const when = (iso: string): string =>
    new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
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
        <span class="tabular-nums"
          >{pluralTotal(
            status.faces_unassigned,
            status.faces_unassigned_capped,
            'face',
          )}</span
        > not in a group yet.
      {/if}
    </span>
  {/if}
  <Button size="sm" icon="refresh-cw" loading={busy} onclick={() => void group()}
    >Group new faces</Button
  >
</div>
