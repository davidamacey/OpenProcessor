<script lang="ts">
  /**
   * An object class as a chip (a filter, a recognised object). A filter chip ("Object: widget",
   * `onremove`) is a `FilterChip` with its own remove button; the items of the `class.chip.menu`
   * mount point turn it into a menu with "Remove filter" among them. A recognised object
   * without any item is a plain chip. Class identity is the name.
   */
  import FilterChip from '$components/library/FilterChip.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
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
  const items = $derived<MenuItem[]>([
    ...(onremove
      ? [{ id: 'remove', label: 'Remove filter', icon: 'x' as const, onselect: onremove }]
      : []),
    ...extra,
  ]);
</script>

{#if onremove && extra.length === 0}
  <FilterChip {text} {onremove} testid="class-chip" />
{:else if items.length > 0}
  <Menu
    label={onremove ? text : shown}
    {items}
    triggerClass="chip chip-accent min-h-6 gap-1"
    triggerTestid="class-chip"
  />
{:else}
  <Chip tone="accent">{shown}</Chip>
{/if}
