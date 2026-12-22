<script lang="ts">
  /**
   * One album: its photos in the grid, and for a hand-made album Edit and Delete beside the
   * title and, while photos are selected, Remove from album. Favourites is the served album
   * that holds every heart: its page is `albums/favourites`, it reads the favourite photos
   * and cannot be edited or deleted. A newest-first album is the month timeline; "Oldest first"
   * and "The order I set" show the album as served (`AlbumPhotoList`), and the latter also has
   * Arrange (`AlbumArrange`).
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import LibraryHomeLink from '$components/library/LibraryHomeLink.svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type { Album } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { deleteAlbum, getAlbum, listAlbums } from '$lib/api_libraryCollections';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import ShareDialog from '$lib/components/sharing/owner/ShareDialog.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import AlbumArrange from './AlbumArrange.svelte';
  import AlbumDialog from './AlbumDialog.svelte';
  import AlbumPhotoList from './AlbumPhotoList.svelte';
  import {
    MAKE_PRINT_LABEL,
    openPrintCreate,
    printSource,
  } from '$components/library/prints/openPrintCreate';
  import { removeFromAlbumAct } from './collectionActs';
  import type { Act } from '$lib/library/libraryActs';
  import LibraryPhotoList from '$components/library/LibraryPhotoList.svelte';
  import { backTo } from '$lib/projectPaths';

  let { albumId }: { albumId: string } = $props();

  type ListActs = { run: (act: Act) => Promise<void>; busy: boolean };

  const back = backTo('/library/albums');
  const isFavourites = $derived(albumId === 'favourites');
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let album = $state<Album | null>(null);
  let editing = $state(false);
  let deleting = $state(false);
  let sharing = $state(false);
  let arranging = $state(false);
  let busy = $state(false);

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      if (isFavourites) {
        const page = await listAlbums(null, signal);
        const found = page.albums.find((a) => a.kind === 'favourites');
        if (!found) throw new Error('The Favorites album was not served.');
        album = found;
      } else {
        album = await getAlbum(albumId, signal);
      }
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  $effect(() => {
    const ctrl = new AbortController();
    arranging = false;
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  // Favourites is the heart on a photo; an album holds photos by membership.
  const filter = $derived(
    album?.kind === 'favourites'
      ? { ...NO_FILTER, favourite: true }
      : { ...NO_FILTER, album: album?.album_id ?? null },
  );

  async function remove(): Promise<void> {
    if (!album || busy) return;
    busy = true;
    try {
      await deleteAlbum(album.album_id);
      toastStore.success(
        `Album "${album.title}" deleted. Its photos are still in the library.`,
      );
      void goto(resolve(libraryHref('/library/albums') as '/'));
    } catch (e) {
      toastStore.error(apiErrorText(e));
      deleting = false;
    } finally {
      busy = false;
    }
  }
</script>

{#if status === 'loading'}
  <PageShell width="full" data-testid="album-loading">
    <PageHeader title="Album" {back} />
    <PhotoGridSkeleton />
  </PageShell>
{:else if status === 'failed' || !album}
  <PageShell width="full">
    <PageHeader title={isFavourites ? 'Favorites' : 'Album'} {back} />
    <ErrorState
      title={isFavourites ? 'Your favorites did not load' : 'This album did not load'}
      {error}
      onretry={() => void load()}
    />
  </PageShell>
{:else if arranging}
  <AlbumArrange
    {album}
    {back}
    onalbum={(next) => (album = next)}
    ondone={() => (arranging = false)}
  />
{:else}
  {@const current = album}
  {#snippet actions()}
    {#if current.member_count > 0}
      <Button
        icon="prints"
        onclick={() =>
          openPrintCreate(printSource({ album_id: current.album_id }), current.title)}
        data-testid="album-print"
      >
        {MAKE_PRINT_LABEL}
      </Button>
    {/if}
    {#if current.kind === 'manual'}
      {#if current.member_count > 0}
        <Button icon="share" onclick={() => (sharing = true)} data-testid="share-album">
          Share
        </Button>
      {/if}
      {#if current.sort === 'position' && current.member_count > 1}
        <Button onclick={() => (arranging = true)} data-testid="arrange-album">
          Arrange
        </Button>
      {/if}
      <Button icon="pencil" onclick={() => (editing = true)} data-testid="edit-album">
        Edit album
      </Button>
      <Button icon="trash" onclick={() => (deleting = true)} data-testid="delete-album">
        Delete album
      </Button>
    {/if}
  {/snippet}
  {#snippet empty()}
    <EmptyState
      icon={current.kind === 'favourites' ? 'favourite' : 'album'}
      title={current.kind === 'favourites' ? 'No favorites yet' : 'This album is empty'}
      description={current.kind === 'favourites'
        ? 'Press the heart on a photo, or select photos and choose Favorite, and they appear here.'
        : 'Select photos in Photos and add them to this album.'}
    >
      {#snippet action()}
        <LibraryHomeLink
          label={current.kind === 'favourites'
            ? 'Back to the library'
            : 'Choose photos to add'}
        />
      {/snippet}
    </EmptyState>
  {/snippet}
  {#snippet selectionActs({ run, busy: running }: ListActs)}
    {#if current.kind === 'manual'}
      <Button
        icon="image-minus"
        disabled={running}
        onclick={() => void run(removeFromAlbumAct(current.album_id))}
        data-testid="remove-from-album"
      >
        Remove from album
      </Button>
    {/if}
  {/snippet}
  <!-- The timeline is newest first; any other order is the album's own list. -->
  {#if current.sort === 'position' || current.sort === 'taken_asc'}
    {#key current.sort}
      <AlbumPhotoList album={current} {back} {filter} {actions} {empty} {selectionActs} />
    {/key}
  {:else}
    <LibraryPhotoList
      title={current.title}
      {back}
      help={current.kind === 'favourites'
        ? 'Every photo you marked with the heart.'
        : (current.description ?? undefined)}
      {filter}
      failedTitle={current.kind === 'favourites'
        ? 'Your favorites did not load'
        : 'The photos of this album did not load'}
      {actions}
      {empty}
      {selectionActs}
    />
  {/if}

  {#if editing}
    <AlbumDialog
      album={current}
      onclose={() => (editing = false)}
      onsaved={(saved) => {
        album = saved;
        editing = false;
        toastStore.success('Album saved');
      }}
    />
  {/if}
  {#if sharing}
    <ShareDialog
      albumId={current.album_id}
      albumTitle={current.title}
      onclose={() => (sharing = false)}
    />
  {/if}
  {#if deleting}
    <ConfirmDialog
      title="Delete this album?"
      confirmLabel="Delete album"
      danger
      {busy}
      onconfirm={() => void remove()}
      oncancel={() => (deleting = false)}
    >
      <p class="text-body text-fg-1">
        "{current.title}" is removed. Its {plural(current.member_count, 'photo')} stay in the
        library.
      </p>
    </ConfirmDialog>
  {/if}
{/if}
