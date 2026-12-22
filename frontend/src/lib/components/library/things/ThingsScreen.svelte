<script lang="ts">
  /**
   * Things: what the library's photos show (pets, places, scenes), each as a card with its photo
   * count under the group heading the server gave it. A card opens that thing's photos. The
   * names, headings, counts and the sentence that says why things are off are all served.
   */
  import { resolve } from '$app/paths';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import EncoderMismatchNotice from '$components/library/encoder/EncoderMismatchNotice.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type {
    MeaningGroup,
    MeaningItem,
    MeaningStatus,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getThings, getThingsStatus } from '$lib/api_libraryThings';
  import { pluralTotal } from '$lib/format/count';
  import { encoderMismatchMessage } from '$lib/library/encoderMismatch';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { createPager } from '$lib/pager.svelte';
  import CollectionCard from '../collections/CollectionCard.svelte';
  import CollectionGrid from '../collections/CollectionGrid.svelte';
  import { thingSections } from './thingsView';
  import TileSizeBar from '$components/ui/TileSizeBar.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import { gridPack } from '$lib/virtual/pack';

  type ThingEntry =
    | { kind: 'heading'; group: string; heading: string }
    | { kind: 'thing'; thing: MeaningItem };

  let phase = $state<'loading' | 'off' | 'ready' | 'failed'>('loading');
  let failure = $state('');
  let status = $state.raw<MeaningStatus | null>(null);
  let groups = $state.raw<MeaningGroup[]>([]);
  // The served sentence when the library's photos are of another search model than the install's.
  let mismatch = $state<string | null>(null);

  const things = createPager<MeaningItem>({
    fetchPage: async (cursor) => {
      const page = await getThings({ cursor }).catch((e: unknown) => {
        mismatch = encoderMismatchMessage(e);
        throw e;
      });
      const seen = new Set(groups.map((g) => g.group));
      groups = [...groups, ...page.groups.filter((g) => !seen.has(g.group))];
      return { items: page.items, next_cursor: page.next_cursor };
    },
    keyOf: (t) => t.meaning_id,
  });
  const entries = $derived(
    thingSections(things.items, groups).flatMap((section): ThingEntry[] => [
      ...(section.heading
        ? [{ kind: 'heading' as const, group: section.group, heading: section.heading }]
        : []),
      ...section.items.map((thing) => ({ kind: 'thing' as const, thing })),
    ]),
  );
  /** Cards at least this wide, as many to a row as the pane holds; a heading takes a row. */
  const THINGS_PACK = $derived(
    gridPack<ThingEntry>({
      min: tileSizeStore.px('collections', 180),
      gap: 16,
      full: (e) => e.kind === 'heading',
    }),
  );

  async function load(): Promise<void> {
    phase = 'loading';
    groups = [];
    mismatch = null;
    try {
      status = await getThingsStatus();
      if (status.state === 'off') {
        phase = 'off';
        return;
      }
      await things.loadFirst();
      failure = things.error ?? '';
      phase = things.error ? 'failed' : 'ready';
    } catch (e) {
      mismatch = encoderMismatchMessage(e);
      failure = apiErrorText(e);
      phase = 'failed';
    }
  }

  $effect(() => {
    void load();
  });

  function hrefOf(t: MeaningItem): string {
    return libraryHref(`/library/things/${encodeURIComponent(t.meaning_id)}`);
  }
</script>

{#snippet jobsLink()}
  <a
    class="btn btn-primary touch:min-h-11"
    href={resolve(libraryHref('/library/jobs') as '/')}
    data-testid="things-jobs-link"
  >
    Open Jobs
  </a>
{/snippet}

<PageShell width="full" data-testid="things-page">
  <PageHeader title="Things" />

  {#if phase === 'loading'}
    <div data-testid="things-loading"><CollectionGrid loading /></div>
  {:else if phase === 'failed' && mismatch}
    <EncoderMismatchNotice title="Your things did not load" message={mismatch} />
  {:else if phase === 'failed'}
    <ErrorState
      title="Your things did not load"
      message={failure}
      onretry={() => void load()}
    />
  {:else if phase === 'off'}
    <EmptyState
      icon="things"
      title="Things are off"
      description={status?.reason}
      action={jobsLink}
    />
  {:else if things.items.length === 0}
    <EmptyState
      icon="things"
      title="No things found yet"
      description={status?.reason}
      action={jobsLink}
    />
  {:else}
    <TileSizeBar family="collections" />
    <VirtualList
      items={entries}
      itemKey={(e) => (e.kind === 'heading' ? `heading:${e.group}` : e.thing.meaning_id)}
      pack={THINGS_PACK}
      columnGap={16}
      rowGap={16}
      label="Things"
      total={0}
      unknown
      busy={things.loadingMore}
      testid="things-groups"
    >
      {#snippet item(entry)}
        {#if entry.kind === 'heading'}
          <h2
            id="things-{entry.group}"
            class="mt-4 text-title font-semibold text-fg-1"
            data-testid="things-heading"
          >
            {entry.heading}
          </h2>
        {:else}
          <CollectionCard
            href={hrefOf(entry.thing)}
            title={entry.thing.label}
            detail={pluralTotal(entry.thing.count, entry.thing.count_capped, 'photo')}
            coverUrl={entry.thing.cover_url}
            redact={entry.thing.redact}
            redactPending={entry.thing.redact_pending}
            icon="things"
            testid="thing-card"
          />
        {/if}
      {/snippet}
    </VirtualList>
    {#if things.hasMore}
      <InfiniteFooter
        shown={things.items.length}
        total={0}
        capped={false}
        unknown
        noun="things"
        loading={things.loadingMore}
        error={things.error}
        testid="things-more"
        onmore={() => things.loadMore()}
      />
    {/if}
  {/if}
</PageShell>
