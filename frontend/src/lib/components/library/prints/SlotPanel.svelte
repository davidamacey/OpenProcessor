<script lang="ts">
  /**
   * The photo being looked at: how sharp it prints in its box (the server's level and sentence),
   * whether the person chose it, and the server's warning when it can no longer be printed.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { PrintSlot, PrintWarning } from '$contracts/ts/libraryWire';
  import ResolutionBadge from './ResolutionBadge.svelte';

  interface Props {
    slot: PrintSlot;
    /** Which photo of its page this is, counting from 1. */
    number: number;
    /** The server's warnings for this slot. */
    warnings: readonly PrintWarning[];
  }
  let { slot, number, warnings }: Props = $props();
</script>

<section
  class="flex flex-col gap-2 rounded-card border border-line bg-surface-1 p-3"
  aria-label="Photo {number}"
  data-testid="slot-panel"
>
  <h2 class="text-title font-semibold text-fg-1">Photo {number}</h2>
  <div class="flex flex-wrap items-center gap-2">
    <ResolutionBadge level={slot.ppi_level} words={slot.ppi_words} ppi={slot.ppi} />
    {#if slot.locked}
      <span class="chip chip-neutral" data-testid="slot-locked">
        <Icon name="lock" size={12} />Your choice
      </span>
    {/if}
  </div>
  {#each warnings as warning (warning.code + (warning.slot_id ?? ''))}
    <p
      class="flex items-start gap-2 text-body text-warn-text"
      role="status"
      data-testid="slot-warning"
    >
      <Icon name="triangle-alert" size={16} class="mt-0.5 shrink-0" />
      {warning.sentence}
    </p>
  {/each}
</section>
