<script lang="ts">
  /**
   * The photo being looked at: how sharp it prints in its box (the server's level and sentence),
   * whether the person chose it, the server's warning when it can no longer be printed, and what
   * can be done with it: put another photo in its place, move its crop, or hand it back to the
   * layout once the person had chosen it.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { PrintSlot, PrintWarning } from '$contracts/ts/libraryWire';
  import ResolutionBadge from './ResolutionBadge.svelte';

  interface Props {
    slot: PrintSlot;
    /** Which photo of its page this is, counting from 1. */
    number: number;
    /** The server's warnings for this slot. */
    warnings: readonly PrintWarning[];
    /** An edit is on its way; the acts wait for it. */
    busy: boolean;
    onswap: () => void;
    oncrop: () => void;
    onreset: () => void;
  }
  let { slot, number, warnings, busy, onswap, oncrop, onreset }: Props = $props();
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
  <div class="flex flex-wrap gap-2">
    <Button
      icon="swap"
      class="touch:min-h-11"
      disabled={busy}
      onclick={onswap}
      data-testid="slot-swap"
    >
      Swap photo
    </Button>
    <Button
      icon="crop"
      class="touch:min-h-11"
      disabled={busy || slot.stale}
      disabledReason={slot.stale
        ? 'Swap this photo first: it can no longer be printed'
        : undefined}
      onclick={oncrop}
      data-testid="slot-crop"
    >
      Adjust crop
    </Button>
    {#if slot.locked}
      <Button
        icon="rotate-ccw"
        variant="ghost"
        class="touch:min-h-11"
        disabled={busy}
        onclick={onreset}
        data-testid="slot-reset"
      >
        Reset to automatic
      </Button>
    {/if}
  </div>
</section>
