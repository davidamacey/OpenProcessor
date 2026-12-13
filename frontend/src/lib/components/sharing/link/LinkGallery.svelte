<script lang="ts">
  /**
   * The open link: its title and served sentence, the photos in a justified grid, the viewer, "Download all"
   * and, when the link allows it, adding photos. Nothing else of the app is reachable from here.
   * The photos page by page with the server's cursor; counts, tiles' addresses and every sentence
   * are served.
   */
  import { onDestroy, onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import TileSizeBar from '$components/ui/TileSizeBar.svelte';
  import type { LinkView, SharedPhoto } from '$contracts/ts/libraryWire';
  import { getLinkPhotos, getLinkView } from '$lib/api_sharing';
  import { formatDay } from '$lib/format/date';
  import { formatDuration } from '$lib/format/duration';
  import { pluralTotal } from '$lib/format/count';
  import { layoutPhotos, rowHeightFor } from '$lib/library/timelineLayout';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import SharedPicture from '../SharedPicture.svelte';
  import GuestUpload from './GuestUpload.svelte';
  import LinkViewer from './LinkViewer.svelte';
  import ZipButton from './ZipButton.svelte';

  interface Props {
    linkId: string;
    view: LinkView;
  }
  let { linkId, view: first }: Props = $props();

  // The visit's first read; `refresh` replaces it after an upload.
  // svelte-ignore state_referenced_locally
  let view = $state.raw<LinkView>(first);
  let photos = $state.raw<SharedPhoto[]>([]);
  let cursor = $state<string | null>(null);
  let total = $state({ n: 0, capped: false, unknown: false });
  let loading = $state(true);
  let failure = $state.raw<unknown>(null);
  let opened = $state<number | null>(null);
  let adding = $state(false);
  let width = $state(0);
  let controller: AbortController | null = null;

  const geometry = $derived(
    width > 0 && photos.length > 0
      ? layoutPhotos(
          photos.map((p) => p.width / Math.max(1, p.height)),
          width,
          tileSizeStore.px('timeline', rowHeightFor(width)),
        )
      : { height: 0, boxes: [] },
  );

  async function load(more: boolean): Promise<void> {
    controller?.abort();
    controller = new AbortController();
    const signal = controller.signal;
    loading = true;
    failure = null;
    try {
      const page = await getLinkPhotos(linkId, more ? cursor : null, signal);
      photos = more ? [...photos, ...page.photos] : page.photos;
      cursor = page.next_cursor;
      total = { n: page.total, capped: page.total_capped, unknown: page.total_unknown };
    } catch (e) {
      if (!signal.aborted) failure = e;
    } finally {
      if (!signal.aborted) loading = false;
    }
  }

  /** After an upload: the link's counts and limits, and the photos, again. */
  async function refresh(): Promise<void> {
    try {
      view = await getLinkView(linkId);
    } catch {
      // The photos below say what is wrong.
    }
    await load(false);
  }

  // Stepping near the end of what is loaded reads the next page, so "next" does not stop early.
  function step(i: number): void {
    opened = i;
    if (cursor && !loading && i >= photos.length - 3) void load(true);
  }

  function label(photo: SharedPhoto, i: number): string {
    const noun = photo.media_kind === 'video' ? 'Video' : 'Photo';
    return photo.taken ? `${noun} taken ${formatDay(photo.taken)}` : `${noun} ${i + 1}`;
  }

  onMount(() => void load(false));
  onDestroy(() => controller?.abort());
</script>

<main class="mx-auto w-full max-w-6xl px-4 py-6" data-testid="link-gallery">
  <PageHeader title={view.title ?? 'Shared photos'} description={view.sentence}>
    {#snippet meta()}
      <span class="text-meta tabular-nums text-fg-2" data-testid="link-count">
        {pluralTotal(total.n || view.n_photos, total.capped, 'photo')}
      </span>
    {/snippet}
  </PageHeader>

  {#if (view.can_zip && view.allow_download) || view.allow_upload}
    <div class="mb-4 flex flex-wrap items-start gap-3" data-testid="link-toolbar">
      {#if view.can_zip && view.allow_download}
        <ZipButton {linkId} />
      {/if}
      {#if view.allow_upload}
        <Button
          icon="upload"
          aria-expanded={adding}
          onclick={() => (adding = !adding)}
          data-testid="link-add"
        >
          Add photos
        </Button>
      {/if}
    </div>
  {/if}

  {#if adding && view.allow_upload}
    <div class="mb-4">
      <GuestUpload {linkId} {view} ondone={() => void refresh()} />
    </div>
  {/if}

  {#if failure}
    <ErrorState error={failure} onretry={() => void load(photos.length > 0)} />
  {:else if loading && photos.length === 0}
    <Skeleton block class="h-64" />
  {:else if photos.length === 0}
    <EmptyState
      icon="no-photo"
      title="No photos to show yet"
      description={view.allow_upload
        ? 'Photos added to this link appear here once they are ready.'
        : 'Photos appear here once the person who shared this link adds them.'}
    />
  {:else}
    <TileSizeBar family="timeline" persist={false} />
    <div
      class="relative"
      style:height="{geometry.height}px"
      bind:clientWidth={width}
      data-testid="link-grid"
    >
      {#each photos as photo, i (photo.image_id)}
        {@const box = geometry.boxes[i]}
        {#if box}
          <button
            type="button"
            class="absolute overflow-hidden rounded-chip bg-surface-2"
            style:top="{box.top}px"
            style:left="{box.left}px"
            style:width="{box.width}px"
            style:height="{box.height}px"
            aria-label={label(photo, i)}
            title={label(photo, i)}
            onclick={() => (opened = i)}
            data-testid="link-photo"
            data-image-id={photo.image_id}
          >
            <SharedPicture
              class="size-full object-cover"
              src={photo.thumbnail_url}
              pending={photo.picture_pending}
              loading="lazy"
            />
            {#if photo.media_kind === 'video'}
              <span
                class="pointer-events-none absolute right-1 bottom-1 flex items-center gap-1 rounded-chip bg-black/60 px-1.5 py-0.5 text-caption text-white"
                data-testid="video-badge"
              >
                <Icon name="play" size={12} />
                {#if photo.duration_s !== null}{formatDuration(photo.duration_s)}{/if}
              </span>
            {/if}
          </button>
        {/if}
      {/each}
    </div>
    {#if cursor}
      <InfiniteFooter
        shown={photos.length}
        total={total.n}
        capped={total.capped}
        unknown={total.unknown}
        noun="photos"
        {loading}
        testid="link-more"
        onmore={() => load(true)}
      />
    {/if}
  {/if}
</main>

{#if opened !== null}
  <LinkViewer
    {linkId}
    {photos}
    index={opened}
    onindex={step}
    onclose={() => (opened = null)}
  />
{/if}
