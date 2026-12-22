<script lang="ts">
  /**
   * An album in "The order I set", being arranged: its photos in that order, a page at a time, and
   * on each the two buttons that move it one place. The tiles are a grid of squares, not the
   * justified rows: a narrow portrait tile there would cut the buttons off. A move is written against the album's revision
   * and shown once the server has taken it; a refused one says why and reads the album and its
   * photos again, because the order on screen may no longer be the album's.
   */
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import MoveButtons from '$components/ui/MoveButtons.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import TileSizeSlider from '$components/ui/TileSizeSlider.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
  import type { Album, PhotoTile } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getAlbum, getAlbumPhotos, reorderAlbum } from '$lib/api_libraryCollections';
  import { placeholderUrl } from '$lib/library/placeholder';
  import { pictureSet } from '$lib/library/thumbnailSet';
  import { scaledPx } from '$lib/library/tileLadder';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import { TILE_GAP } from '$lib/library/timelineLayout';
  import { createPager } from '$lib/pager.svelte';
  import { gridPack } from '$lib/virtual/pack';
  import { moveStep } from '$lib/sharing/recipient';
  import { toastStore } from '$stores/toast.svelte';
  import { untrack } from 'svelte';

  interface Props {
    album: Album;
    back: { label: string; href: string };
    /** The album as the server answered it after a move or a fresh read. */
    onalbum: (album: Album) => void;
    ondone: () => void;
  }
  let { album, back, onalbum, ondone }: Props = $props();

  const albumId = untrack(() => album.album_id);
  const pager = createPager<PhotoTile>({
    fetchPage: async (cursor) => {
      const page = await getAlbumPhotos(albumId, cursor);
      return { ...page, items: page.photos };
    },
    keyOf: (p) => p.image_id,
  });
  void pager.loadFirst();

  // A tile is never narrower than the two touch-sized buttons over it and their margins.
  const BUTTONS_PX = 104;
  const side = $derived(
    Math.max(BUTTONS_PX, scaledPx(160, tileSizeStore.rung('timeline'))),
  );
  const pack = $derived(gridPack<PhotoTile>({ min: side, gap: TILE_GAP }));

  // One move at a time: the next is written against the revision this one answers with.
  let moving = false;

  async function move(index: number, step: -1 | 1): Promise<void> {
    if (moving) return;
    const next = moveStep(
      pager.items.map((p) => p.image_id),
      index,
      step,
    );
    if (!next) return;
    moving = true;
    try {
      onalbum(
        await reorderAlbum(albumId, { ...next, expected_revision: album.revision }),
      );
      const rest = pager.items.filter((_, i) => i !== index);
      rest.splice(index + step, 0, pager.items[index]!);
      pager.items = rest;
    } catch (e) {
      toastStore.error(apiErrorText(e));
      await reread();
    } finally {
      moving = false;
    }
  }

  async function reread(): Promise<void> {
    try {
      onalbum(await getAlbum(albumId));
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
    await pager.loadFirst();
  }
</script>

<PageShell width="full">
  <PageHeader
    title={album.title}
    {back}
    description="Move photos into the order you want. People you share this album with see them in it."
  >
    {#snippet actions()}
      <TileSizeSlider family="timeline" />
      <Button variant="primary" icon="check" onclick={ondone} data-testid="arrange-done">
        Done
      </Button>
    {/snippet}
  </PageHeader>

  {#if pager.error && pager.items.length === 0}
    <ErrorState
      title="The photos of this album did not load"
      message={pager.error}
      onretry={() => void pager.loadFirst()}
    />
  {:else if !pager.loaded}
    <PhotoGridSkeleton />
  {:else}
    <VirtualList
      items={pager.items}
      itemKey={(p) => p.image_id}
      {pack}
      columnGap={TILE_GAP}
      rowGap={TILE_GAP}
      label="Photos of {album.title} in order"
      total={pager.total}
      capped={pager.totalCapped}
      unknown={pager.totalUnknown}
      busy={pager.loadingMore}
    >
      {#snippet item(photo, index)}
        {@const picture = pictureSet(
          photo.thumbnail_url,
          photo.aspect,
          side * Math.max(1, photo.aspect),
        )}
        {@const placeholder = placeholderUrl(photo.thumbhash)}
        <div
          class="relative aspect-square overflow-hidden rounded-chip bg-surface-2 bg-cover bg-center"
          style:background-image={placeholder ? `url(${placeholder})` : undefined}
          data-testid="arrange-tile"
          data-image-id={photo.image_id}
        >
          {#if photo.analysis_words === null}
            <img
              src={picture.src}
              srcset={picture.srcset}
              sizes={picture.sizes}
              alt={photo.alt}
              loading="lazy"
              decoding="async"
              draggable="false"
              class="size-full object-cover"
            />
          {:else}
            <span
              class="absolute inset-0 flex flex-col items-center justify-center gap-1 px-1 pt-1 pb-7 text-fg-2"
              role="img"
              aria-label="{photo.alt}. {photo.analysis_words}"
            >
              <Icon name="video" size={28} class="shrink-0" />
              <span class="line-clamp-3 text-center text-meta">
                {photo.analysis_words}
              </span>
            </span>
          {/if}
          <RedactLayer
            boxes={photo.redact}
            pending={photo.redact_pending}
            aspect={photo.aspect}
          />
          {#if photo.media_kind === 'video'}
            <span
              class="absolute right-1 bottom-1 flex items-center gap-1 rounded-chip bg-black/60 px-1.5 py-0.5 text-caption text-white tabular-nums"
            >
              <Icon name="play" size={12} />
              {#if photo.duration_words}{photo.duration_words}{/if}
            </span>
          {/if}
          <MoveButtons
            first={index === 0}
            last={index === pager.items.length - 1}
            onmove={(step) => void move(index, step)}
          />
        </div>
      {/snippet}
    </VirtualList>
    {#if pager.hasMore}
      <InfiniteFooter
        shown={pager.items.length}
        total={pager.total}
        capped={pager.totalCapped}
        unknown={pager.totalUnknown}
        noun="photos"
        loading={pager.loadingMore}
        error={pager.error}
        testid="show-more"
        onmore={() => pager.loadMore()}
      />
    {/if}
  {/if}
</PageShell>
