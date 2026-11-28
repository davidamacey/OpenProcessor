<script lang="ts">
  /**
   * Albums: every album as a card, Favourites first (it is served as an album that cannot be
   * edited), with the New album button. The counts and the order are the server's.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type { Album } from '$contracts/ts/libraryWire';
  import { listAlbums } from '$lib/api_libraryCollections';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import AlbumDialog from './AlbumDialog.svelte';
  import CollectionCard from './CollectionCard.svelte';
  import CollectionGrid from './CollectionGrid.svelte';

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let albums = $state.raw<Album[]>([]);
  let creating = $state(false);
  // Favourites always exists, so "no albums of your own" is when it is the only card. The
  // empty state then offers the one primary act; the header offers it otherwise.
  const empty = $derived(
    status === 'ready' && albums.every((a) => a.kind === 'favourites'),
  );

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      const all: Album[] = [];
      let cursor: string | null = null;
      do {
        const page = await listAlbums(cursor, signal);
        all.push(...page.albums);
        cursor = page.next_cursor;
      } while (cursor);
      albums = all;
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  $effect(() => {
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  /** Favourites has no id to type in an address: its page is `albums/favourites`. */
  function pageOf(a: Album): string {
    return libraryHref(
      `/library/albums/${a.kind === 'favourites' ? 'favourites' : encodeURIComponent(a.album_id)}`,
    );
  }

  function made(album: Album): void {
    creating = false;
    void goto(resolve(pageOf(album) as '/'));
  }
</script>

<PageShell width="full" data-testid="albums-page">
  <PageHeader
    title="Albums"
    description="Collections you make by hand. Photos stay in the library when they leave an album."
  >
    {#snippet actions()}
      {#if !empty}
        <Button
          variant="primary"
          icon="plus"
          onclick={() => (creating = true)}
          data-testid="new-album"
        >
          New album
        </Button>
      {/if}
    {/snippet}
  </PageHeader>

  {#if status === 'loading'}
    <CollectionGrid loading />
  {:else if status === 'failed'}
    <ErrorState title="Your albums did not load" {error} onretry={() => void load()} />
  {:else}
    {#if albums.length > 0}
      <CollectionGrid>
        {#each albums as a (a.album_id)}
          <CollectionCard
            href={pageOf(a)}
            title={a.title}
            detail={plural(a.member_count, 'photo')}
            coverUrl={a.cover_url}
            icon={a.kind === 'favourites' ? 'favourite' : 'album'}
            testid={a.kind === 'favourites' ? 'favourites-card' : 'album-card'}
          />
        {/each}
      </CollectionGrid>
    {/if}
    {#if empty}
      <div class={albums.length > 0 ? 'mt-6' : ''}>
        <EmptyState
          icon="album"
          title={albums.length > 0 ? 'You have not made an album yet' : 'No albums yet'}
          description="Make an album to gather photos from different days in one place."
        >
          {#snippet action()}
            <Button variant="primary" icon="plus" onclick={() => (creating = true)}>
              New album
            </Button>
          {/snippet}
        </EmptyState>
      </div>
    {/if}
  {/if}
</PageShell>

{#if creating}
  <AlbumDialog onclose={() => (creating = false)} onsaved={made} />
{/if}
