<script lang="ts">
  /**
   * The line under the plate switch while reading is off: how many photos hold a vehicle large
   * enough to read, in the server's own sentence, so the person knows what turning it on will
   * look at. Absent when the count cannot be read: it is a hint, not a gate.
   */
  import { onMount } from 'svelte';
  import { getPlateEstimate } from '$lib/api_libraryPlateAdmin';

  let sentence = $state<string | null>(null);

  onMount(() => {
    const ctrl = new AbortController();
    getPlateEstimate(ctrl.signal).then(
      (e) => (sentence = e.sentence),
      () => (sentence = null),
    );
    return () => ctrl.abort();
  });
</script>

{#if sentence}
  <p class="text-meta text-fg-2" data-testid="plate-estimate">{sentence}</p>
{/if}
