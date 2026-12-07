<script lang="ts">
  /**
   * The sort control of a Workspace view. The options and the applied sort
   * are the server's; when it applied another sort than the one asked for,
   * the served reason is shown instead of silently re-ordering.
   */
  interface SortOption {
    id: string;
    label: string;
  }

  interface Props {
    options: SortOption[];
    applied: string;
    fallbackReason?: string | null;
    onchange: (id: string) => void;
    testid?: string;
  }

  let {
    options,
    applied,
    fallbackReason = null,
    onchange,
    testid = 'sort-select',
  }: Props = $props();
</script>

<label
  class="flex min-w-0 max-w-full flex-wrap items-center gap-x-2 gap-y-1 text-meta text-fg-2 sm:flex-nowrap"
>
  <span>Sort</span>
  <select
    class="select min-w-0 max-w-full"
    value={applied}
    onchange={(e) => onchange(e.currentTarget.value)}
    data-testid={testid}
  >
    {#each options as o (o.id)}
      <option value={o.id}>{o.label}</option>
    {/each}
  </select>
  {#if fallbackReason}
    <span
      class="min-w-0 basis-full text-warn-text sm:basis-auto"
      data-testid="sort-fallback"
    >
      {fallbackReason}
    </span>
  {/if}
</label>
