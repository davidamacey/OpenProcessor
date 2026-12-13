<script lang="ts" generics="T extends { vehicle_id: string; text: string }">
  /**
   * The other plates a vehicle was read with (in the same photo or video, or at the same
   * places): one row per plate with the served facts, each a link to that vehicle's page, paged
   * by the served cursor in a virtual list. A change of `reloadKey` (the person moved the window
   * or the radius) reads the list again. A server refusal is shown in its own sentence.
   */
  import { untrack, type Snippet } from 'svelte';
  import { resolve } from '$app/paths';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { vehiclePath } from '$lib/library/vehiclesView';
  import { createPager } from '$lib/pager.svelte';

  interface Props {
    /** One served page; the cursor is the previous page's `next_cursor`. */
    fetchPage: (
      cursor: string | null,
    ) => Promise<{ rows: T[]; next_cursor: string | null }>;
    /** The line of served facts under a plate. */
    detail: (row: T) => string;
    /** What the list holds, plural, and its accessible name. */
    noun: string;
    emptyTitle: string;
    emptyDescription: string;
    /** Changes when the list must be read again. */
    reloadKey: string;
    controls?: Snippet;
    testid: string;
  }
  let {
    fetchPage,
    detail,
    noun,
    emptyTitle,
    emptyDescription,
    reloadKey,
    controls,
    testid,
  }: Props = $props();

  const pager = createPager<T>({
    fetchPage: async (cursor) => {
      const page = await fetchPage(cursor);
      return { items: page.rows, next_cursor: page.next_cursor };
    },
    keyOf: (r) => r.vehicle_id,
  });

  $effect(() => {
    void reloadKey;
    untrack(() => void pager.loadFirst());
  });
</script>

<div class="flex flex-col gap-3" data-testid={testid}>
  {#if controls}
    <div class="flex flex-wrap items-end gap-x-4 gap-y-2">{@render controls()}</div>
  {/if}
  {#if pager.loading}
    <div class="flex flex-col gap-2" data-testid="{testid}-loading">
      {#each [0, 1, 2] as n (n)}
        <Skeleton block class="h-14" />
      {/each}
    </div>
  {:else if pager.error && pager.items.length === 0}
    <ErrorState
      title="The list did not load"
      message={pager.error}
      onretry={() => void pager.loadFirst()}
    />
  {:else if pager.items.length === 0}
    <EmptyState icon="car" title={emptyTitle} description={emptyDescription} />
  {:else}
    <VirtualList
      items={pager.items}
      itemKey={(r) => r.vehicle_id}
      rowGap={8}
      label={noun}
      unknown
      busy={pager.loadingMore}
      testid="{testid}-list"
    >
      {#snippet item(r)}
        <a
          href={resolve(libraryHref(vehiclePath(r.vehicle_id)) as '/')}
          class="flex items-center gap-3 rounded-card border border-line bg-surface-1 p-3 hover:bg-surface-2 touch:min-h-11"
          data-testid="related-vehicle"
          data-vehicle-id={r.vehicle_id}
        >
          <Icon name="car" size={20} class="shrink-0 text-fg-2" />
          <span class="flex min-w-0 flex-col">
            <code class="truncate text-body font-medium text-fg-1">{r.text}</code>
            <span class="text-meta text-fg-2 tabular-nums">{detail(r)}</span>
          </span>
        </a>
      {/snippet}
    </VirtualList>
    {#if pager.hasMore}
      <InfiniteFooter
        shown={pager.items.length}
        total={0}
        capped={false}
        unknown
        {noun}
        loading={pager.loadingMore}
        error={pager.error}
        testid="{testid}-more"
        onmore={() => pager.loadMore()}
      />
    {/if}
  {/if}
</div>
