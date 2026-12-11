<script lang="ts">
  /**
   * What the chosen stages cost, as the server's own sentences: one warning per feature that
   * does not work for new photos. Photos stored earlier keep their data; the sentences speak of
   * new photos. Nothing is derived here, and with no warning the list is not drawn.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { FeatureEffect } from '$contracts/ts/curationWire';

  let { effects }: { effects: FeatureEffect[] } = $props();
  const warnings = $derived(effects.filter((e) => !e.available && !!e.sentence));
</script>

{#if warnings.length > 0}
  <ul class="flex flex-col gap-2" data-testid="processing-effects">
    {#each warnings as w (w.feature)}
      <li
        class="flex items-start gap-2 rounded border border-warn-line bg-warn-soft px-3 py-2 text-body text-warn-text"
        data-testid="processing-effect-{w.feature}"
      >
        <Icon name="triangle-alert" size={16} class="mt-0.5" />
        <span><span class="font-semibold">{w.label}.</span> {w.sentence}</span>
      </li>
    {/each}
  </ul>
{/if}
