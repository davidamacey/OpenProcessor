<script lang="ts">
  /**
   * Wraps `<AutoLabelPanel>` with the ingest-aware gate
   * (Ingest UI plan §A.5):
   * blocked while the upload run is active, or while the served region
   * drain isn't `drained`, or while the drain fetch itself is failing.
   *
   * BA-3 (landed, OpenProcessor c5c606f): the gate reads the server's own
   * `drained` verdict (`total_unfinished` read 0 for
   * `IngestConfigResponse.region_drain.stable_polls` consecutive polls) instead
   * of a raw `total_unfinished === 0` reading — no client-side stability
   * window either way, the server now computes the same one every client
   * used to have to invent independently.
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import AutoLabelPanel from '$components/AutoLabelPanel.svelte';
  import { formatTime } from '$lib/format/time';
  import type { IngestRunState } from '$lib/ingest/ingestRunController.svelte';
  import type { IngestRegionDrainResponse } from '$contracts/ts/curationWire';

  interface Props {
    runState: IngestRunState;
    drain: IngestRegionDrainResponse | null;
    drainError: boolean;
    drainObservedAt: number | null;
  }
  let { runState, drain, drainError, drainObservedAt }: Props = $props();

  const gate = $derived.by(() => {
    if (
      runState === 'uploading' ||
      runState === 'waiting' ||
      runState === 'paused' ||
      runState === 'prefiltering'
    ) {
      return { blocked: true, reason: 'Finish or cancel the upload first' };
    }
    if (drainError) {
      return { blocked: true, reason: 'Worklog unavailable' };
    }
    if (drain && !drain.drained) {
      return {
        blocked: true,
        reason:
          drain.total_unfinished > 0
            ? `Region detection still has ${drain.total_unfinished} items queued (served worklog)`
            : `Worklog just reached zero — waiting for the served stability verdict`,
      };
    }
    return null;
  });

  const note = $derived(
    !gate && drainObservedAt !== null
      ? `Worklog drained as of ${formatTime(drainObservedAt, '')}`
      : null,
  );
</script>

<div class="space-y-2">
  {#if note}
    <p class="text-caption text-fg-3">{note}</p>
  {/if}
  <Disclosure
    data-testid="auto-label-advanced"
    class="surface p-3"
    summaryClass="text-control text-fg-1"
  >
    {#snippet summary()}Advanced: auto-label run{/snippet}
    <div class="mt-3"><AutoLabelPanel {gate} /></div>
  </Disclosure>
</div>
