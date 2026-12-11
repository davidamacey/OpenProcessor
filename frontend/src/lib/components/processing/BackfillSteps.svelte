<script lang="ts">
  /**
   * What turning stages on offers for the photos stored while they were off: the served
   * sentence of each step and one button that runs it. The buttons start the served reprocess
   * or run; the word next to a started one is that job's own status.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { BackfillStep, ProcessingView } from '$contracts/ts/curationWire';
  import type { BackfillRunner } from '$lib/processing/backfillRunner.svelte';

  let {
    steps,
    kind,
    runner,
  }: { steps: BackfillStep[]; kind: ProcessingView['kind']; runner: BackfillRunner } =
    $props();

  function statusText(stage: string): string | null {
    const s = runner.states[stage];
    if (!s) return null;
    if (s.phase === 'starting') return 'Starting';
    if (s.phase === 'running') return s.status.replaceAll('_', ' ');
    if (s.phase === 'failed') return s.error;
    return s.error
      ? `${s.status.replaceAll('_', ' ')}: ${s.error}`
      : s.status.replaceAll('_', ' ');
  }
</script>

{#if steps.length > 0}
  <ul class="flex flex-col gap-2" data-testid="processing-backfill">
    {#each steps as step (step.stage)}
      {@const text = statusText(step.stage)}
      <li
        class="flex flex-wrap items-center gap-3 rounded border border-line bg-surface px-3 py-2 text-body"
        data-testid="backfill-step-{step.stage}"
      >
        <span class="min-w-0 flex-1">{step.sentence}</span>
        {#if text}
          <span
            class="text-meta text-fg-3"
            role="status"
            data-testid="backfill-status-{step.stage}"
          >
            {text}
          </span>
        {/if}
        <button
          type="button"
          class="btn btn-sm"
          data-testid="backfill-run-{step.stage}"
          disabled={runner.busy(step.stage)}
          onclick={() => void runner.run(step, kind)}
        >
          <Icon name="play" size={14} />
          Run now
        </button>
      </li>
    {/each}
  </ul>
{/if}
