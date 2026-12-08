<script lang="ts">
  /**
   * The photos of text on an object: the items whose boxes carry one text (a group) or match a
   * reading that was searched for. Each tile opens the item in the Workspace. The list, its total
   * and its empty sentence are the server's.
   */
  import { onMount, untrack } from 'svelte';
  import { resolve } from '$app/paths';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { getThumbUrl } from '$lib/api_cropRead';
  import { listPhotosOfText, type TextPhotoQuery } from '$lib/api_identityText';
  import { identityTextWords as words } from '$lib/identityText/wordsStore.svelte';
  import { pluralTotal } from '$lib/format/count';
  import { createPager } from '$lib/pager.svelte';
  import { projectHref } from '$lib/projectPaths';
  import type { Crop } from '$lib/types';

  const PAGE = 60;
  let { query }: { query: TextPhotoQuery } = $props();

  let emptyMessage = $state<string | null>(null);
  const pager = createPager<Crop>({
    fetchPage: async (cursor) => {
      const res = await listPhotosOfText(query, cursor, PAGE);
      emptyMessage = res.empty_message ?? null;
      return res;
    },
    keyOf: (c) => c.id,
  });

  $effect(() => {
    untrack(() => void pager.loadFirst());
  });
  onMount(() => void words.ensure());

  const hrefOf = (c: Crop): string =>
    projectHref(`/workspace?view=gallery&focus=${encodeURIComponent(`item:${c.id}`)}`);
</script>

{#if pager.loading}
  <div
    class="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-6"
    data-testid="photos-loading"
  >
    {#each Array.from({ length: 12 }, (_, i) => i) as i (i)}
      <Skeleton block class="aspect-square" />
    {/each}
  </div>
{:else if pager.error && pager.items.length === 0}
  <ErrorState
    title="The photos did not load"
    message={pager.error}
    onretry={() => void pager.loadFirst()}
  />
{:else if pager.items.length === 0}
  <EmptyState
    icon="search"
    title="No photos found"
    description={emptyMessage ?? words.noPhotosSentence}
  />
{:else}
  <p class="mb-3 text-meta text-fg-2 tabular-nums" data-testid="photos-total">
    {pluralTotal(pager.total, pager.totalCapped, 'photo')}
  </p>
  <ul
    class="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-6"
    data-testid="photos-grid"
  >
    {#each pager.items as crop (crop.id)}
      <li>
        <a
          class="surface block overflow-hidden hover:bg-surface-2"
          href={resolve(hrefOf(crop) as '/')}
          data-testid="photo-tile"
        >
          <img
            src={getThumbUrl(crop.thumbnail_url)}
            alt=""
            loading="lazy"
            class="aspect-square w-full bg-surface-1 object-contain"
          />
          <span
            class="block truncate px-2 py-1.5 text-meta text-fg-2"
            title={crop.class_name ?? ''}
          >
            {crop.class_name ?? 'No class yet'}
          </span>
        </a>
      </li>
    {/each}
  </ul>
  {#if pager.hasMore}
    <InfiniteFooter
      shown={pager.items.length}
      total={pager.total}
      capped={pager.totalCapped}
      unknown={pager.totalUnknown}
      noun="photos"
      loading={pager.loadingMore}
      error={pager.error}
      testid="photos-more"
      onmore={() => pager.loadMore()}
    />
  {/if}
{/if}
