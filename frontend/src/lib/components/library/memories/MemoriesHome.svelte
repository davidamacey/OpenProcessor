<script lang="ts">
  /**
   * Memories: today's featured photos, then the memories of one state (suggested, saved or
   * dismissed) and, if chosen, one kind; both are in the address. Memories still collecting
   * photos are their own group. The order, the kinds and the counts are the server's; a long
   * list pages by the served cursor.
   */
  import { SvelteURLSearchParams } from 'svelte/reactivity';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import LibraryHomeLink from '$components/library/LibraryHomeLink.svelte';
  import CollectionGrid from '$components/library/collections/CollectionGrid.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Section from '$components/ui/Section.svelte';
  import Tabs from '$components/ui/Tabs.svelte';
  import type { FeaturedPhoto } from '$contracts/ts/libraryWire';
  import { getFeatured } from '$lib/api_libraryMemories';
  import { libraryHref } from '$lib/library/libraryUrl';
  import BuildMemories from './BuildMemories.svelte';
  import FeaturedStrip from './FeaturedStrip.svelte';
  import MemoryCard from './MemoryCard.svelte';
  import MemoryFromWords from './MemoryFromWords.svelte';
  import MemoryKinds from './MemoryKinds.svelte';
  import { MemoriesList } from './memoriesList.svelte';
  import { STAGE_DRAFT, STAGE_WORDS, STATE_TABS, STATE_WORDS } from './memoryWords';

  const STATE_KEY = 'state';
  const KIND_KEY = 'kind';
  const list = new MemoriesList();
  const drafts = new MemoriesList();
  let featured = $state.raw<FeaturedPhoto[]>([]);
  let featuredFailed = $state<unknown>(null);

  const shown = $derived.by(() => {
    const asked = page.url.searchParams.get(STATE_KEY);
    return (STATE_TABS as readonly (string | null)[]).includes(asked)
      ? asked!
      : STATE_TABS[0];
  });

  const kind = $derived(page.url.searchParams.get(KIND_KEY));

  $effect(() => {
    void list.open({ state: shown, kind, stage: null });
    return () => list.close();
  });

  $effect(() => {
    void drafts.open({ state: shown, kind, stage: STAGE_DRAFT });
    return () => drafts.close();
  });

  /** A build finished: the lists read again, so the memories it made show with no reload. */
  function reload(): void {
    void list.open({ state: shown, kind, stage: null });
    void drafts.open({ state: shown, kind, stage: STAGE_DRAFT });
  }

  async function loadFeatured(signal?: AbortSignal): Promise<void> {
    featuredFailed = null;
    try {
      featured = (await getFeatured(signal)).photos;
    } catch (e) {
      if (!signal?.aborted) featuredFailed = e;
    }
  }

  $effect(() => {
    const ctrl = new AbortController();
    void loadFeatured(ctrl.signal);
    return () => ctrl.abort();
  });

  function go(state: string, chosen: string | null): void {
    const params = new SvelteURLSearchParams();
    if (state !== STATE_TABS[0]) params.set(STATE_KEY, state);
    if (chosen) params.set(KIND_KEY, chosen);
    const base = libraryHref('/library/memories');
    const query = params.toString();
    void goto(resolve((query ? `${base}?${query}` : base) as '/'), {
      replaceState: true,
    });
  }

  const EMPTY: Record<string, { title: string; description: string }> = {
    suggested: {
      title: 'No memories to suggest yet',
      description:
        'Memories are made from your processed photos. New ones appear here when there is a trip, an event or a day worth remembering.',
    },
    saved: {
      title: 'No saved memories',
      description: 'Save a suggested memory to keep it here.',
    },
    dismissed: {
      title: 'No dismissed memories',
      description: 'A memory you dismiss waits here, and you can bring it back.',
    },
  };
</script>

<PageShell width="full" data-testid="memories-page">
  <PageHeader
    title="Memories"
    description="Slideshows made from your photos: trips, events and days worth remembering."
  >
    {#snippet actions()}
      <BuildMemories onmade={reload} />
    {/snippet}
  </PageHeader>

  <MemoryFromWords />

  {#if featuredFailed}
    <ErrorState
      title="Today's photos did not load"
      error={featuredFailed}
      onretry={() => void loadFeatured()}
    />
  {:else if featured.length > 0}
    <FeaturedStrip photos={featured} />
  {/if}

  <div class="mb-4">
    <Tabs
      label="Memories by state"
      value={shown}
      items={STATE_TABS.map((id) => ({ id, label: STATE_WORDS[id] ?? id }))}
      onselect={(id) => go(id, kind)}
    />
  </div>

  <MemoryKinds kinds={list.kinds} value={kind} onselect={(chosen) => go(shown, chosen)} />

  {#if drafts.status === 'failed' && list.status !== 'failed'}
    <ErrorState
      title="Memories still collecting did not load"
      error={drafts.error}
      onretry={() => void drafts.open({ state: shown, kind, stage: STAGE_DRAFT })}
    />
  {:else if drafts.cards.length > 0}
    <Section
      title={STAGE_WORDS[STAGE_DRAFT]!}
      description="Photos of a recent trip or event are still arriving. Open one to finish it now."
    >
      <CollectionGrid>
        {#each drafts.cards as memory (memory.memory_id)}
          <MemoryCard {memory} />
        {/each}
      </CollectionGrid>
    </Section>
  {/if}

  {#if list.status === 'loading'}
    <CollectionGrid loading />
  {:else if list.status === 'failed'}
    <ErrorState
      title="Your memories did not load"
      error={list.error}
      onretry={() => {
        void list.open({ state: shown, kind, stage: null });
        if (drafts.status === 'failed')
          void drafts.open({ state: shown, kind, stage: STAGE_DRAFT });
      }}
    />
  {:else if list.cards.length === 0 && drafts.cards.length === 0}
    <EmptyState
      icon="memories"
      title={EMPTY[shown]?.title ?? 'No memories'}
      description={EMPTY[shown]?.description}
    >
      {#snippet action()}
        <LibraryHomeLink />
      {/snippet}
    </EmptyState>
  {:else if list.cards.length > 0}
    {#snippet cards()}
      <CollectionGrid>
        {#each list.cards as memory (memory.memory_id)}
          <MemoryCard {memory} />
        {/each}
      </CollectionGrid>
      {#if list.nextCursor}
        <InfiniteFooter
          shown={list.cards.length}
          total={list.total}
          capped={list.totalCapped}
          unknown={list.totalUnknown}
          noun="memories"
          loading={list.paging}
          testid="more-memories"
          onmore={() => list.more()}
        />
      {/if}
    {/snippet}
    {#if drafts.cards.length > 0}
      <Section title={STATE_WORDS[shown] ?? shown}>{@render cards()}</Section>
    {:else}
      {@render cards()}
    {/if}
  {/if}
</PageShell>
