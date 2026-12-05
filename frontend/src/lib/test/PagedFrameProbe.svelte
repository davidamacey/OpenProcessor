<script lang="ts">
  import PagedFrame from '$components/account/PagedFrame.svelte';
  import type { PagedList } from '$components/account/pagedList.svelte';

  let {
    list,
  }: { list: PagedList<string, { rows: string[]; next_cursor: string | null }> } =
    $props();
</script>

<PagedFrame {list} noun="rows" emptyTitle="None" emptyDescription="Nothing.">
  <ul>
    {#each list.items as row (row)}
      <li>{row}</li>
    {/each}
  </ul>
</PagedFrame>
