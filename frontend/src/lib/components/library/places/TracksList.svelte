<script lang="ts">
  /**
   * The GPS tracks of the library as cards: the file, the device, when it ran and how many
   * points it holds. A card opens the track on the map. Names, times and counts are the
   * server's.
   */
  import { untrack } from 'svelte';
  import { resolve } from '$app/paths';
  import LibraryHomeLink from '$components/library/LibraryHomeLink.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
  import type { TrackCard } from '$contracts/ts/libraryWire';
  import { getTracks } from '$lib/api_libraryPlaces';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { formatRange } from '$lib/library/trackTime';
  import { listKey } from '$lib/listCache';
  import { createPager } from '$lib/pager.svelte';
  import { gridPack } from '$lib/virtual/pack';

  interface Props {
    /** Tells the page how to word its title line. */
    onloaded?: (summary: string) => void;
  }
  let { onloaded }: Props = $props();

  const pager = createPager<TrackCard>({
    fetchPage: async (cursor) => {
      const res = await getTracks({ cursor });
      return {
        items: res.tracks,
        total: res.total,
        total_capped: res.total_capped,
        total_unknown: res.total_unknown,
        next_cursor: res.next_cursor,
      };
    },
    keyOf: (t) => t.track_id,
    cacheKey: () => listKey('/library/tracks'),
  });
  /** Cards at least this wide, as many to a row as the pane holds. */
  const TRACK_PACK = gridPack<TrackCard>({ min: 300, gap: 12 });

  $effect(() => {
    untrack(() => void pager.loadFirst({ restore: true }));
  });

  $effect(() => {
    if (pager.loaded && pager.total > 0)
      onloaded?.(
        `${pager.totalText} ${pager.total === 1 && !pager.totalCapped ? 'track' : 'tracks'}`,
      );
  });

  const when = (t: TrackCard): string =>
    formatRange(Date.parse(t.start_utc), Date.parse(t.end_utc));
</script>

{#if pager.loading}
  <div class="grid gap-3 md:grid-cols-2 xl:grid-cols-3" data-testid="tracks-loading">
    {#each Array.from({ length: 6 }, (_, i) => i) as i (i)}
      <Skeleton block class="h-24" />
    {/each}
  </div>
{:else if pager.error && pager.items.length === 0}
  <ErrorState
    title="Your tracks did not load"
    message={pager.error}
    onretry={() => void pager.loadFirst()}
  />
{:else if pager.items.length === 0}
  <EmptyState
    icon="track"
    title="No tracks yet"
    description="GPS tracks from a GPX file or a video appear here, with the photos taken along them."
  >
    {#snippet action()}
      <LibraryHomeLink />
    {/snippet}
  </EmptyState>
{:else}
  <VirtualList
    items={pager.items}
    itemKey={(t) => t.track_id}
    pack={TRACK_PACK}
    columnGap={12}
    rowGap={12}
    label="GPS tracks"
    total={pager.total}
    capped={pager.totalCapped}
    unknown={pager.totalUnknown}
    busy={pager.loadingMore}
    kept={pager}
    testid="tracks-grid"
  >
    {#snippet item(track)}
      <a
        class="surface flex h-full items-start gap-3 p-4 hover:bg-surface-2 touch:min-h-11"
        href={resolve(
          libraryHref(`/library/tracks/${encodeURIComponent(track.track_id)}`) as '/',
        )}
        data-testid="track-card"
      >
        <Icon name="track" size={20} class="mt-0.5 text-fg-3" />
        <span class="min-w-0">
          <span
            class="block truncate text-body font-medium text-fg-1"
            title={track.title}
          >
            {track.title}
          </span>
          <span class="block text-meta text-fg-2">{when(track)}</span>
          <span class="block truncate text-meta text-fg-2" title={track.file_name}>
            {track.file_name}
          </span>
          <span class="block text-meta text-fg-2 tabular-nums">
            {plural(track.n_points, 'point')}{track.device ? `, ${track.device}` : ''}
          </span>
        </span>
      </a>
    {/snippet}
  </VirtualList>
  {#if pager.hasMore}
    <InfiniteFooter
      shown={pager.items.length}
      total={pager.total}
      capped={pager.totalCapped}
      unknown={pager.totalUnknown}
      noun="tracks"
      loading={pager.loadingMore}
      error={pager.error}
      testid="tracks-more"
      onmore={() => pager.loadMore()}
    />
  {/if}
{/if}
