<script lang="ts">
  /**
   * Trash: the photos (videos among them) and the GPS tracks waiting to be erased, one tab each,
   * every row with the days it has left. Select rows to restore them. Empty trash first reads
   * what it would erase (the served counts and, when a trained model still uses copies, the
   * served sentence about it), then asks once.
   */
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import LibraryHomeLink from '$components/library/LibraryHomeLink.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import { tick } from 'svelte';
  import { SvelteSet } from 'svelte/reactivity';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Tabs from '$components/ui/Tabs.svelte';
  import TrashMediaList from './TrashMediaList.svelte';
  import TileSizeBar from '$components/ui/TileSizeBar.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import { gridPack } from '$lib/virtual/pack';
  import type {
    TrashEmptyResponse,
    TrashTile,
    TrashTrackTile,
  } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { apiErrorText } from '$lib/api_errors';
  import { emptyTrash, listTrash, restorePhotos } from '$lib/api_libraryCollections';
  import { moveTracks } from '$lib/api_libraryVideo';
  import { undoLibraryOperation } from '$lib/api_library';
  import { plural } from '$lib/format/plural';
  import { formatTotal, pluralTotal } from '$lib/format/count';
  import { placeholderUrl } from '$lib/library/placeholder';
  import { toastStore } from '$stores/toast.svelte';

  /** Tiles at least this wide, as many to a row as the pane holds. */
  const TRASH_PACK = $derived(
    gridPack<TrashTile>({ min: tileSizeStore.px('collections', 150), gap: 8 }),
  );

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  /** The last page read failed; shown at the foot of the list with a Retry. */
  let moreError = $state<unknown>(null);
  let kind = $state<'photo' | 'track'>('photo');
  let photos = $state.raw<TrashTile[]>([]);
  let media = $state.raw<TrashTrackTile[]>([]);
  /** The tab counts: photos from the last photo page, tracks from every page. */
  let nPhotos = $state(0);
  let nPhotosCapped = $state(false);
  let nPhotosUnknown = $state(false);
  let nTracks = $state(0);
  let total = $state(0);
  let totalCapped = $state(false);
  let totalUnknown = $state(false);
  let retentionDays = $state(0);
  let nextCursor = $state<string | null>(null);
  let loadingMore = $state(false);
  const selected = new SvelteSet<string>();
  let busy = $state(false);
  let emptying = $state<TrashEmptyResponse | null>(null);

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    selected.clear();
    try {
      const page = await listTrash(null, signal, kind);
      photos = page.photos;
      media = page.tracks;
      if (kind === 'photo') {
        nPhotos = page.total;
        nPhotosCapped = page.total_capped;
        nPhotosUnknown = page.total_unknown;
      }
      nTracks = page.n_tracks;
      total = page.total;
      totalCapped = page.total_capped;
      totalUnknown = page.total_unknown;
      retentionDays = page.retention_days;
      nextCursor = page.next_cursor;
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  $effect(() => {
    void kind;
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  async function more(): Promise<void> {
    if (!nextCursor || loadingMore) return;
    loadingMore = true;
    moreError = null;
    try {
      const page = await listTrash(nextCursor, undefined, kind);
      photos = [...photos, ...page.photos];
      media = [...media, ...page.tracks];
      nextCursor = page.next_cursor;
    } catch (e) {
      moreError = e;
    } finally {
      loadingMore = false;
    }
  }

  function toggle(id: string): void {
    if (!selected.delete(id)) selected.add(id);
  }

  const NOUN = { photo: 'photo', track: 'GPS track' } as const;
  const PLURAL_NOUN = { photo: 'photos', track: 'GPS tracks' } as const;

  async function restoreSelected(): Promise<{ n: number; opId: string | null }> {
    if (kind === 'photo') {
      const res = await restorePhotos({
        selection: { image_ids: [...selected], filter: null, buckets: null },
        dry_run: false,
      });
      return { n: res.n_photos, opId: res.op_id };
    }
    const res = await moveTracks([...selected], false);
    return { n: res.n_changed, opId: res.op_id };
  }

  async function restore(): Promise<void> {
    if (busy || selected.size === 0) return;
    busy = true;
    try {
      const res = await restoreSelected();
      toastStore.push({
        kind: 'success',
        text: `${plural(res.n, NOUN[kind])} restored`,
        ttl_ms: 8000,
        ...(res.opId
          ? {
              action: {
                label: 'Undo',
                run: () => void undo(res.opId!),
              },
            }
          : {}),
      });
      await load();
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }

  async function undo(opId: string): Promise<void> {
    try {
      await undoLibraryOperation(opId);
      toastStore.success('Undone');
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
    await load();
  }

  /** The kinds a trash holds, as one phrase: `3 photos, 1 video and 2 GPS tracks`. A video waits
   *  in the photo tab, but the served counts keep it apart from `n_photos`. */
  function itemsText(c: TrashEmptyResponse): string {
    const parts = [
      c.n_photos > 0 ? plural(c.n_photos, 'photo') : '',
      c.n_videos > 0 ? plural(c.n_videos, 'video') : '',
      c.n_tracks > 0 ? plural(c.n_tracks, 'GPS track') : '',
    ].filter(Boolean);
    return parts.length > 1
      ? `${parts.slice(0, -1).join(', ')} and ${parts.at(-1)}`
      : (parts[0] ?? 'nothing');
  }

  /** Something waits in some tab, so emptying the trash still means something on an empty one. */
  const waiting = $derived(nPhotos + nTracks > 0);
  const shown = $derived(kind === 'photo' ? photos.length : media.length);
  const tabs = $derived([
    {
      id: 'photo',
      label: 'Photos',
      icon: 'library' as const,
      count: formatTotal(nPhotos, nPhotosCapped, nPhotosUnknown),
    },
    { id: 'track', label: 'Tracks', icon: 'track' as const, count: nTracks },
  ]);

  function selectAll(): void {
    if (kind === 'photo') photos.forEach((p) => selected.add(p.image_id));
    else media.forEach((m) => selected.add(m.track_id));
  }

  /** What emptying would erase, read before anything is asked. */
  async function askEmpty(): Promise<void> {
    if (busy) return;
    busy = true;
    try {
      emptying = await emptyTrash({ dry_run: true, confirm_count: null });
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }

  /** The act button is disabled while the dialog's counts load, so the dialog has nothing to
   *  hand focus back to: Empty trash takes it. */
  async function closeEmpty(): Promise<void> {
    emptying = null;
    await tick();
    document.querySelector<HTMLElement>('[data-testid="empty-trash"]')?.focus();
  }

  async function confirmEmpty(): Promise<void> {
    if (!emptying || busy) return;
    busy = true;
    try {
      const res = await emptyTrash({
        dry_run: false,
        confirm_count: emptying.n_photos + emptying.n_videos + emptying.n_tracks,
      });
      toastStore.success(`Erasing ${itemsText(res)} from the trash`);
      emptying = null;
      await load();
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }
</script>

<PageShell width="full" data-testid="trash-page">
  <PageHeader
    title="Trash"
    describing={status === 'loading'}
    describingLines={2}
    description={status === 'ready' && waiting
      ? `${shown > 0 ? `${pluralTotal(total, totalCapped, NOUN[kind])}. ` : ''}Everything in the trash is erased ${plural(retentionDays, 'day')} after it was trashed.`
      : undefined}
  >
    {#snippet actions()}
      {#if selected.size > 0}
        <span
          class="text-body text-fg-1 tabular-nums"
          aria-live="polite"
          data-testid="trash-count"
        >
          {plural(selected.size, NOUN[kind])} selected
        </span>
        <Button
          variant="primary"
          icon="rotate-ccw"
          loading={busy}
          onclick={() => void restore()}
          data-testid="restore"
        >
          Restore
        </Button>
        <Button
          variant="ghost"
          icon="x"
          aria-label="Clear the selection"
          title="Clear the selection"
          onclick={() => selected.clear()}
        />
      {:else if status === 'ready' && waiting}
        {#if shown > 0}
          <Button
            icon="circle-check"
            title="Select every row shown"
            data-testid="trash-select-all"
            onclick={selectAll}
          >
            Select all
          </Button>
        {/if}
        <Button
          variant="danger"
          icon="trash"
          loading={busy}
          onclick={() => void askEmpty()}
          data-testid="empty-trash"
        >
          Empty trash
        </Button>
      {:else if status === 'loading'}
        <span
          class="h-8 w-28 animate-pulse rounded-control bg-surface-2 touch:h-11"
          aria-hidden="true"
          data-testid="action-skeleton"
        ></span>
        <span
          class="h-8 w-28 animate-pulse rounded-control bg-surface-2 touch:h-11"
          aria-hidden="true"
          data-testid="action-skeleton"
        ></span>
      {/if}
    {/snippet}
  </PageHeader>

  <Tabs
    items={tabs}
    value={kind}
    label="What is in the trash"
    onselect={(id) => (kind = id as 'photo' | 'track')}
  />

  {#if status === 'loading'}
    <div data-testid="trash-loading">
      <div class="mb-3 text-meta" aria-hidden="true">
        <p>
          <span
            class="inline-block h-3 w-96 max-w-full animate-pulse rounded-chip bg-surface-2"
          ></span>
        </p>
        <p class="md:hidden">
          <span
            class="inline-block h-3 w-64 max-w-full animate-pulse rounded-chip bg-surface-2"
          ></span>
        </p>
      </div>
      {#if kind === 'photo'}
        <TileSizeBar family="collections" reserve />
        <PhotoGridSkeleton sections={1} headings={false} layout="squares" />
      {:else}
        <ul
          class="flex flex-col gap-2"
          aria-hidden="true"
          data-testid="trash-rows-skeleton"
        >
          {#each [0, 1, 2] as n (n)}
            <li class="h-14 animate-pulse rounded-card bg-surface-2"></li>
          {/each}
        </ul>
      {/if}
    </div>
  {:else if status === 'failed'}
    <ErrorState title="Your trash did not load" {error} onretry={() => void load()} />
  {:else if shown === 0}
    <EmptyState
      icon="trash"
      title="No {PLURAL_NOUN[kind]} in the trash"
      description="Photos, videos and GPS tracks you trash wait here before they are erased, so you can still get them back."
    >
      {#snippet action()}
        <LibraryHomeLink />
      {/snippet}
    </EmptyState>
  {:else}
    <p class="mb-3 text-meta text-fg-2" data-testid="trash-help">
      Select {NOUN[kind]}s to restore them, or empty the trash to erase everything now.
    </p>
    {#if kind !== 'photo'}
      <TrashMediaList
        rows={media}
        {selected}
        ontoggle={toggle}
        {total}
        capped={totalCapped}
        unknown={totalUnknown}
        busy={loadingMore}
      />
    {:else}
      <TileSizeBar family="collections" />
      <VirtualList
        items={photos}
        itemKey={(p) => p.image_id}
        pack={TRASH_PACK}
        columnGap={8}
        rowGap={8}
        label="Photos in the trash"
        {total}
        capped={totalCapped}
        unknown={totalUnknown}
        busy={loadingMore}
        testid="trash-grid"
      >
        {#snippet item(p)}
          {@const on = selected.has(p.image_id)}
          <button
            type="button"
            class="group relative block w-full overflow-hidden rounded-card bg-surface-2 bg-cover bg-center text-left"
            style:background-image={placeholderUrl(p.thumbhash)
              ? `url(${placeholderUrl(p.thumbhash)})`
              : undefined}
            aria-pressed={on}
            aria-label="{p.alt}, {plural(p.days_left, 'day')} left"
            data-testid="trash-photo"
            data-image-id={p.image_id}
            onclick={() => toggle(p.image_id)}
          >
            <span
              class="relative block aspect-square w-full {on
                ? 'scale-90 rounded-control'
                : ''}"
            >
              <img
                src={resolveApiUrl(p.thumbnail_url)}
                alt=""
                loading="lazy"
                class="size-full object-cover"
              />
              <RedactLayer
                boxes={p.redact}
                pending={p.redact_pending}
                aspect={p.aspect}
              />
            </span>
            <span
              class="absolute top-2 left-2 text-fg-1 {on
                ? 'text-accent-text'
                : 'opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100'}"
              aria-hidden="true"
            >
              <Icon name={on ? 'circle-check' : 'circle'} size={20} />
            </span>
            <span
              class="block bg-surface-1 px-2 py-1 text-meta text-fg-2 tabular-nums"
              data-testid="days-left"
            >
              {plural(p.days_left, 'day')} left
            </span>
          </button>
        {/snippet}
      </VirtualList>
    {/if}
    {#if nextCursor}
      <InfiniteFooter
        shown={kind === 'photo' ? photos.length : media.length}
        {total}
        capped={totalCapped}
        unknown={totalUnknown}
        noun={PLURAL_NOUN[kind]}
        loading={loadingMore}
        error={moreError}
        testid="load-more"
        onmore={() => more()}
      />
    {/if}
  {/if}
</PageShell>

{#if emptying}
  {@const counts = emptying}
  <ConfirmDialog
    title="Empty the trash?"
    confirmLabel="Empty trash"
    danger
    {busy}
    focusConfirm={false}
    onconfirm={() => void confirmEmpty()}
    oncancel={() => void closeEmpty()}
  >
    <div class="flex flex-col gap-2 text-body text-fg-1" data-testid="empty-dialog">
      <p>
        This erases {itemsText(counts)} for good{counts.n_photos > 0
          ? `, with ${plural(counts.n_items, 'detected object')} and ${plural(counts.n_faces, 'face')} found in the photos`
          : ''}{counts.n_track_points > 0
          ? `, and ${plural(counts.n_track_points, 'recorded position')} of the tracks`
          : ''}. It cannot be undone.
      </p>
      {#if counts.kept_for_models.n_photos > 0}
        <p class="text-fg-2" data-testid="kept-for-models">
          {counts.kept_for_models.sentence}
        </p>
      {/if}
    </div>
  </ConfirmDialog>
{/if}
