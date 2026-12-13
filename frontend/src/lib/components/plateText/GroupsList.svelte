<script lang="ts">
  /**
   * The groups of plate text: items whose boxes carry one text, in the order of the texts. A
   * card shows one picture of the group, its text and its count, and opens the group's photos.
   * Texts, counts and dates are the server's; while the mode is off the server answers no group
   * and the list says nothing is stored.
   */
  import { untrack } from 'svelte';
  import { SvelteSet } from 'svelte/reactivity';
  import { resolve } from '$app/paths';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PlateTextGroup } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { listPlateTextGroups } from '$lib/api_plateText';
  import { pluralTotal } from '$lib/format/count';
  import { plural } from '$lib/format/plural';
  import { formatDay } from '$lib/format/date';
  import { createPager } from '$lib/pager.svelte';
  import { projectHref } from '$lib/projectPaths';
  import OffNotice from './OffNotice.svelte';

  const PAGE = 40;
  let mode = $state<string | null>(null);

  const pager = createPager<PlateTextGroup>({
    fetchPage: async (cursor) => {
      const res = await listPlateTextGroups(cursor, PAGE);
      mode = res.effective_mode;
      return {
        items: res.groups,
        total: res.total,
        total_capped: res.total_capped,
        total_unknown: res.total_unknown,
        next_cursor: res.next_cursor,
      };
    },
    keyOf: (g) => g.representative.same_text_as,
    onReset: () => (mode = null),
  });

  $effect(() => {
    untrack(() => void pager.loadFirst());
  });

  const hrefOf = (g: PlateTextGroup): string =>
    projectHref(
      `/plate_text/group?same_text_as=${encodeURIComponent(g.representative.same_text_as)}`,
    );
  const failed = new SvelteSet<string>();
  const dayOf = (iso: string): string => formatDay(iso);
  /** One day when the group was found on one day, else the first and last day. */
  const whenOf = (g: PlateTextGroup): string => {
    const first = dayOf(g.first_indexed_at);
    const last = dayOf(g.last_indexed_at);
    return first === last ? first : `${first} to ${last}`;
  };
</script>

{#if pager.loading}
  <div class="grid gap-3 md:grid-cols-2 xl:grid-cols-3" data-testid="groups-loading">
    {#each Array.from({ length: 6 }, (_, i) => i) as i (i)}
      <Skeleton block class="h-28" />
    {/each}
  </div>
{:else if pager.error && pager.items.length === 0}
  <ErrorState
    title="The groups did not load"
    message={pager.error}
    onretry={() => void pager.loadFirst()}
  />
{:else if mode === 'off'}
  <OffNotice />
{:else if pager.items.length === 0}
  <EmptyState
    icon="type"
    title="No text found yet"
    description="Groups appear here when a model reads the same text on more than one photo."
  />
{:else}
  <p class="mb-3 text-meta text-fg-2" data-testid="groups-total">
    {pluralTotal(pager.total, pager.totalCapped, 'group')}, in text order
  </p>
  <ul class="grid gap-3 md:grid-cols-2 xl:grid-cols-3" data-testid="groups-grid">
    {#each pager.items as group (group.representative.same_text_as)}
      <li>
        <a
          class="surface flex h-full items-start gap-3 p-3 hover:bg-surface-2 touch:min-h-11"
          href={resolve(hrefOf(group) as '/')}
          data-testid="group-card"
        >
          {#if group.representative.thumbnail_url === null || failed.has(group.representative.same_text_as)}
            <span
              class="flex h-20 w-20 shrink-0 items-center justify-center rounded border border-line bg-surface-1 text-center text-caption text-fg-3"
            >
              No preview
            </span>
          {:else}
            <img
              src={resolveApiUrl(group.representative.thumbnail_url)}
              alt=""
              loading="lazy"
              class="h-20 w-20 shrink-0 rounded border border-line bg-surface-1 object-cover"
              onerror={() => failed.add(group.representative.same_text_as)}
            />
          {/if}
          <span class="min-w-0">
            <span
              class="block truncate text-title font-semibold text-fg-1 tabular-nums"
              title={group.text ?? undefined}
              data-testid="group-text"
            >
              {group.text ?? 'Text hidden'}
            </span>
            <span class="block text-meta text-fg-2 tabular-nums">
              {plural(group.n_items, 'photo')}
            </span>
            <span class="block text-meta text-fg-3">{whenOf(group)}</span>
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
      noun="groups"
      loading={pager.loadingMore}
      error={pager.error}
      testid="groups-more"
      onmore={() => pager.loadMore()}
    />
  {/if}
{/if}
