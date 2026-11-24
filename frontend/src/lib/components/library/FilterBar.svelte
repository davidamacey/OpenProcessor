<script lang="ts">
  /**
   * The filter bar above every library list screen: the screen's own filter chips (`children`)
   * and whatever fills the `list.filterbar` mount point. Absent when it holds nothing.
   */
  import type { Snippet } from 'svelte';
  import type { LibraryFilter } from '$contracts/ts/libraryWire';
  import { SLOTS } from '$lib/library/slots';

  interface Props {
    filter: LibraryFilter;
    children?: Snippet;
  }
  let { filter, children }: Props = $props();

  const fillers = SLOTS['list.filterbar'];
</script>

{#if children || fillers.length > 0}
  <div
    class="flex flex-wrap items-center gap-2 px-4 pb-2 md:px-gutter [&:not(:has(*))]:hidden"
    role="toolbar"
    aria-label="Filters"
    data-testid="library-filter-bar"
  >
    {@render children?.()}
    {#each fillers as Filler, i (i)}
      <Filler {filter} />
    {/each}
  </div>
{/if}
