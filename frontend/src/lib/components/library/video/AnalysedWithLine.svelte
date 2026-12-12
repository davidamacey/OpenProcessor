<script lang="ts">
  /**
   * What the stored analysis of a video ran, from `VideoDetail.analysed_with`: the served task
   * labels, the detector, the still interval, and the served note when it is not known exactly.
   * A flag says when the library's video choice now asks for something else. Nothing is shown
   * for a video that was not analyzed yet.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { AnalysedWith } from '$contracts/ts/libraryWire';

  let { analysed }: { analysed: AnalysedWith | null } = $props();
</script>

{#if analysed}
  <div class="flex flex-col gap-1 text-meta text-fg-2" data-testid="video-analysed-with">
    <p data-testid="video-analysed-with-line">
      <span class="text-fg-1">Analyzed with</span>
      {analysed.stages.length > 0
        ? analysed.stages.join(', ')
        : 'no tasks'}{analysed.detector ? `, ${analysed.detector}` : ''}, a still every {analysed.sample_every_s}
      s{analysed.keep_stills ? ', stills kept' : ''}.
    </p>
    {#if analysed.differs_from_library}
      <p class="flex items-center gap-1" data-testid="video-analysed-differs">
        <Icon name="info" size={14} class="shrink-0" />
        The library's video choice now asks for something else.
      </p>
    {/if}
    {#if analysed.note}
      <p data-testid="video-analysed-note">{analysed.note}</p>
    {/if}
  </div>
{/if}
