<script lang="ts">
  /**
   * The segmenter beside a profile's segmenter fields: the one served notice (what is the case,
   * what to do next, `SegmenterNotice`) and, when one is set up, the limits the server applies
   * (`GET /config/vocabulary` `segmenters[]`: the candidate cap and the segmenter's own score
   * floor). No client cap or floor exists.
   */
  import SegmenterNotice from '$components/openVocab/SegmenterNotice.svelte';
  import type { SegmenterAvailability } from '$lib/types_openVocab';
  import type { VocabSegmenter } from '$lib/types_profiles';

  interface Props {
    status: SegmenterAvailability;
    segmenters: VocabSegmenter[];
  }

  let { status, segmenters }: Props = $props();
</script>

<div class="flex flex-col gap-2" data-testid="segmenter-status">
  <SegmenterNotice segmenter={status} />
  {#each segmenters as s (s.name)}
    <p class="text-meta text-fg-2" data-testid="segmenter-row">
      {s.choice.label}: candidate cap
      <span class="tabular-nums text-fg-1">{s.max_candidates ?? '—'}</span>, default score
      floor <span class="tabular-nums text-fg-1">{s.default_min_score ?? '—'}</span>
    </p>
  {/each}
</div>
