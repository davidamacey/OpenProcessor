<script lang="ts">
  /**
   * The state of an "Analyze again" run while it is active, and why a run failed or its progress
   * could not be read, with Retry for the latter.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { AnalysisFollow } from './analysisFollow.svelte';

  let { follow }: { follow: AnalysisFollow } = $props();
</script>

{#if follow.running}
  <p
    class="flex items-center gap-2 text-body text-fg-1"
    role="status"
    data-testid="video-analysis-run"
  >
    <Icon name="loader-circle" size={16} class="shrink-0 animate-spin" />
    {follow.running}
  </p>
{/if}
{#if follow.problem}
  <div
    class="flex flex-wrap items-center gap-2 rounded-card border border-warn-line bg-warn-soft p-3 text-body text-fg-1"
    role="alert"
    data-testid="video-analysis-problem"
  >
    <Icon name="triangle-alert" size={16} class="shrink-0" />
    <span class="min-w-0 flex-1 break-words">{follow.problem.words}</span>
    {#if follow.problem.unread}
      <Button
        size="sm"
        icon="refresh-cw"
        class="touch:min-h-11"
        onclick={() => follow.retry()}
      >
        Retry
      </Button>
    {/if}
  </div>
{/if}
