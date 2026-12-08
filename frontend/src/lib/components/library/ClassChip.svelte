<script lang="ts">
  /**
   * An object class as a chip (a filter, a recognised object). A filter chip ("Object: widget",
   * `onremove`) is a `FilterChip` with its own remove button, like every other filter chip; the
   * items of the `class.chip.menu` mount point are a menu beside it. A recognised object with
   * items is a menu, without any a plain chip. Class identity is the name.
   */
  import FilterChip from '$components/library/FilterChip.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Menu from '$components/ui/Menu.svelte';
  import { SLOTS } from '$lib/library/slots';

  interface Props {
    className: string;
    /** The words shown for the class (a served display name); the class name when absent. */
    label?: string;
    /** Takes the class out of the list's filter. */
    onremove?: () => void;
  }
  let { className, label, onremove }: Props = $props();
  const shown = $derived(label ?? className);

  const extra = $derived(SLOTS['class.chip.menu'].flatMap((fill) => fill(className)));
  const text = $derived(`Object: ${shown}`);
</script>

{#if onremove}
  <span class="inline-flex items-center gap-1">
    <FilterChip {text} {onremove} testid="class-chip" />
    {#if extra.length > 0}
      <Menu
        label="More for {text}"
        items={extra}
        triggerIcon="chevron-down"
        triggerClass="touch-hit inline-flex size-6 items-center justify-center rounded-chip hover:text-fg-1"
        triggerTestid="class-chip-menu"
      />
    {/if}
  </span>
{:else if extra.length > 0}
  <Menu
    label={shown}
    items={extra}
    triggerClass="chip chip-accent min-h-6 gap-1"
    triggerTestid="class-chip"
  />
{:else}
  <Chip tone="accent">{shown}</Chip>
{/if}
