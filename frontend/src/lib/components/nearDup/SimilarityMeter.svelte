<!--
  How alike a copy is to its group's representative, in the served words ("Nearly identical") with a
  meter drawn from the served percent and tone from the served band. The raw cosine stays for
  people who want it, folded into a details line.
-->
<script lang="ts">
  import Disclosure from '$components/ui/Disclosure.svelte';
  import type { NearDupSimilarity } from '$contracts/ts/curationWire';

  let {
    similarity,
    cosine,
  }: {
    similarity: NearDupSimilarity;
    /** The member's cosine to the representative, for the details line only. */
    cosine: number;
  } = $props();

  const TONE: Record<NearDupSimilarity['band'], string> = {
    nearly_identical: 'bg-success',
    very_similar: 'bg-accent',
    similar: 'bg-warn',
  };
</script>

<div class="flex flex-col gap-1" data-testid="similarity-meter">
  <span class="text-body font-medium text-fg-1">{similarity.words}</span>
  <div
    class="h-2 overflow-hidden rounded-chip bg-surface-2"
    role="meter"
    aria-label="Similarity to the representative"
    aria-valuemin="0"
    aria-valuemax="100"
    aria-valuenow={similarity.percent}
    aria-valuetext={similarity.words}
  >
    <div
      class="h-full rounded-chip {TONE[similarity.band]}"
      style:width="{similarity.percent}%"
      data-testid="similarity-fill"
    ></div>
  </div>
  <Disclosure class="text-caption text-fg-3">
    {#snippet summary()}Details{/snippet}
    <p class="pl-5">Cosine to the representative {cosine.toFixed(3)}</p>
  </Disclosure>
</div>
