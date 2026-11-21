<script lang="ts">
  /**
   * An object class as a chip (a filter, a recognised object): its name, and a menu with
   * "Remove filter" when the chip filters a list plus the items of the `class.chip.menu` mount
   * point. Without any item it is a plain chip. Class identity is the name.
   */
  import Chip from '$components/ui/Chip.svelte';
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import { SLOTS } from '$lib/library/slots';

  interface Props {
    className: string;
    /** Takes the class out of the list's filter. */
    onremove?: () => void;
  }
  let { className, onremove }: Props = $props();

  const items = $derived<MenuItem[]>([
    ...(onremove
      ? [{ id: 'remove', label: 'Remove filter', icon: 'x' as const, onselect: onremove }]
      : []),
    ...SLOTS['class.chip.menu'].flatMap((fill) => fill(className)),
  ]);
</script>

{#if items.length > 0}
  <Menu
    label={className}
    {items}
    triggerClass="chip chip-accent min-h-6 gap-1"
    triggerTestid="class-chip"
  />
{:else}
  <Chip tone="accent">{className}</Chip>
{/if}
