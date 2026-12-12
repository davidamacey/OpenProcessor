<script lang="ts">
  /**
   * What turning video tasks on offers for the videos analyzed while they were off: the served
   * sentence of each step and one button that runs it. After a pass the served sentences of the
   * videos the server left alone (a run would have replaced stored results) are listed, and a
   * run that opened a page of videos with more to come says to run it again.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { VideoBackfillStep } from '$contracts/ts/curationWire';
  import type { VideoBackfillRunner } from '$lib/processing/videoBackfillRunner.svelte';

  let { steps, runner }: { steps: VideoBackfillStep[]; runner: VideoBackfillRunner } =
    $props();

  function statusText(stage: string): string | null {
    const s = runner.states[stage];
    if (!s) return null;
    if (s.phase === 'starting') return 'Starting';
    if (s.phase === 'failed') return s.error;
    if (s.phase === 'running') return s.status.replaceAll('_', ' ');
    const status = s.status ? s.status.replaceAll('_', ' ') : 'nothing to run';
    return s.error ? `${status}: ${s.error}` : status;
  }
</script>

{#if steps.length > 0}
  <ul class="flex flex-col gap-2" data-testid="video-backfill-steps">
    {#each steps as step (step.stage)}
      {@const text = statusText(step.stage)}
      {@const state = runner.states[step.stage]}
      <li
        class="flex flex-col gap-2 rounded border border-line bg-surface px-3 py-2 text-body"
        data-testid="video-backfill-step-{step.stage}"
      >
        <div class="flex flex-wrap items-center gap-3">
          <span class="min-w-0 flex-1">{step.sentence}</span>
          {#if text}
            <span
              class="text-meta text-fg-3"
              role="status"
              data-testid="video-backfill-status-{step.stage}"
            >
              {text}
            </span>
          {/if}
          <button
            type="button"
            class="btn btn-sm touch:min-h-11"
            data-testid="video-backfill-run-{step.stage}"
            disabled={runner.busy(step.stage)}
            onclick={() => void runner.run(step)}
          >
            <Icon name="play" size={14} />
            Run now
          </button>
        </div>
        {#if state?.phase === 'finished'}
          {#each state.skipped as loss (loss.kind + loss.stage)}
            <p
              class="flex items-start gap-2 text-meta text-warn-text"
              data-testid="video-backfill-skipped-{step.stage}"
            >
              <Icon name="triangle-alert" size={14} class="mt-0.5 shrink-0" />
              {loss.sentence}
            </p>
          {/each}
          {#if state.moreRemain}
            <p class="text-meta text-fg-2" data-testid="video-backfill-more-{step.stage}">
              More videos lack this task. Run it again to open the next ones.
            </p>
          {/if}
        {/if}
      </li>
    {/each}
  </ul>
{/if}
