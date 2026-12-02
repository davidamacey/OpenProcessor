<script lang="ts">
  /**
   * Where the analysis of one video stands, in the server's words: a line with a progress bar
   * while it runs, and the served sentence when it is waiting, off or refused. Nothing is shown
   * once it is done, or before the video is queued.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { VideoAnalysis } from '$contracts/ts/libraryWire';

  interface Props {
    analysis: VideoAnalysis | null;
  }
  let { analysis }: Props = $props();

  const shown = $derived(analysis !== null && analysis.state !== 'done');
  const running = $derived(
    analysis?.state === 'analysing' || analysis?.state === 'waiting',
  );
  const refused = $derived(analysis?.state === 'refused');
</script>

{#if analysis && shown}
  <div
    class="flex flex-col gap-2 rounded-card border p-3 {refused
      ? 'border-warn-line bg-warn-soft'
      : 'border-info-line bg-info-soft'}"
    role="status"
    data-testid="video-analysis"
    data-state={analysis.state}
  >
    <p class="flex items-start gap-2 text-body text-fg-1">
      <Icon
        name={running ? 'loader-circle' : refused ? 'triangle-alert' : 'info'}
        size={16}
        class="mt-0.5 shrink-0 {analysis.state === 'analysing' ? 'animate-spin' : ''}"
      />
      <span data-testid="video-analysis-words">{analysis.words}</span>
    </p>
    {#if analysis.state === 'analysing' && analysis.progress !== null}
      <div
        class="h-2 w-full overflow-hidden rounded-chip bg-surface-3"
        role="progressbar"
        aria-label="Part of the video that is analysed"
        aria-valuemin="0"
        aria-valuemax="100"
        aria-valuenow={Math.round(analysis.progress * 100)}
        data-testid="video-analysis-progress"
      >
        <div class="h-full bg-accent" style:width="{analysis.progress * 100}%"></div>
      </div>
    {/if}
  </div>
{/if}
