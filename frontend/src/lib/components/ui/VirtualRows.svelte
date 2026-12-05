<script lang="ts" generics="T">
  /**
   * A long list of full-width rows with a line between them, optionally in a bordered frame (the
   * file and run lists of the cleanup, import and folder screens): `VirtualList` with one row per
   * item and the row's rule drawn by the row itself, since a virtualised row has no siblings for
   * `divide-y` to work on.
   */
  import type { Snippet } from 'svelte';
  import VirtualList, { type KeptList } from '$components/ui/VirtualList.svelte';

  interface Props {
    items: readonly T[];
    itemKey: (item: T) => string;
    /** The content of one row. */
    row: Snippet<[item: T, index: number]>;
    label: string;
    total?: number;
    capped?: boolean;
    unknown?: boolean;
    busy?: boolean;
    kept?: KeptList;
    /** Draw the rounded border and surface round the rows. */
    frame?: boolean;
    testid?: string;
  }
  let {
    items,
    itemKey,
    row,
    label,
    total = 0,
    capped = false,
    unknown = true,
    busy = false,
    kept,
    frame = false,
    testid,
  }: Props = $props();
</script>

<div class={frame ? 'overflow-hidden rounded-card border border-line bg-surface-1' : ''}>
  <!-- The last row's rule is pulled under the frame's own border or the end of the list. -->
  <div class="-mb-px">
    <VirtualList
      {items}
      {itemKey}
      {label}
      {total}
      {capped}
      {unknown}
      {busy}
      {kept}
      {testid}
    >
      {#snippet item(value, index)}
        <div class="border-b border-line">{@render row(value, index)}</div>
      {/snippet}
    </VirtualList>
  </div>
</div>
