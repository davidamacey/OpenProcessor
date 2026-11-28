<script lang="ts">
  /**
   * Memories: today's featured photos, then the memories of one state (suggested, saved or
   * dismissed; the state is in the address). The order and the counts are the server's; a long
   * list pages by the served cursor.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import CollectionGrid from '$components/library/collections/CollectionGrid.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Tabs from '$components/ui/Tabs.svelte';
  import type { FeaturedPhoto } from '$contracts/ts/libraryWire';
  import { getFeatured } from '$lib/api_libraryMemories';
  import { libraryHref } from '$lib/library/libraryUrl';
  import FeaturedStrip from './FeaturedStrip.svelte';
  import MemoryCard from './MemoryCard.svelte';
  import { MemoriesList } from './memoriesList.svelte';
  import { STATE_TABS, STATE_WORDS } from './memoryWords';

  const STATE_KEY = 'state';
  const list = new MemoriesList();
  let featured = $state.raw<FeaturedPhoto[]>([]);
  let featuredFailed = $state<unknown>(null);

  const shown = $derived.by(() => {
    const asked = page.url.searchParams.get(STATE_KEY);
    return (STATE_TABS as readonly (string | null)[]).includes(asked)
      ? asked!
      : STATE_TABS[0];
  });

  $effect(() => {
    void list.open(shown);
    return () => list.close();
  });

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

  function pick(id: string): void {
    const base = libraryHref('/library/memories');
    void goto(
      resolve((id === STATE_TABS[0] ? base : `${base}?${STATE_KEY}=${id}`) as '/'),
      {
        replaceState: true,
      },
    );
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
  />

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
      onselect={pick}
    />
  </div>

  {#if list.status === 'loading'}
    <CollectionGrid loading />
  {:else if list.status === 'failed'}
    <ErrorState
      title="Your memories did not load"
      error={list.error}
      onretry={() => void list.open(shown)}
    />
  {:else if list.cards.length === 0}
    <EmptyState
      icon="memories"
      title={EMPTY[shown]?.title ?? 'No memories'}
      description={EMPTY[shown]?.description}
    >
      {#snippet action()}
        <a class="btn btn-primary" href={resolve(libraryHref('/library') as '/')}>
          Go to Photos
        </a>
      {/snippet}
    </EmptyState>
  {:else}
    <CollectionGrid>
      {#each list.cards as memory (memory.memory_id)}
        <MemoryCard {memory} />
      {/each}
    </CollectionGrid>
    {#if list.nextCursor}
      <div class="mt-4 flex justify-center">
        <Button
          class="touch:min-h-11"
          loading={list.paging}
          onclick={() => void list.more()}
          data-testid="more-memories"
        >
          Show more memories
        </Button>
      </div>
    {/if}
  {/if}
</PageShell>
