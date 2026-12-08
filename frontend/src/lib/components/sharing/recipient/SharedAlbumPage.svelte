<script lang="ts">
  /**
   * One album shared with the signed-in person: its photos in the album's order with who added
   * each, the viewer, the activity, and the acts the served flags allow: add photos
   * (`can_add`), remove (`can_remove` on a photo), arrange and edit (`can_edit`), comment
   * (`can_comment`) and leave (`can_leave`). Nothing here works out a permission; a control
   * whose flag is false is not drawn.
   */
  import { onDestroy } from 'svelte';
  import { MediaQuery } from 'svelte/reactivity';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Drawer from '$components/ui/Drawer.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import TileSizeSlider from '$components/ui/TileSizeSlider.svelte';
  import type { JobRefWire, SharedAlbum, SharedPhoto } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    getSharedAlbum,
    getSharedPhoto,
    getSharedPhotos,
    leaveSharedAlbum,
    editSharedAlbum,
    orderSharedAlbum,
    removeSharedPhotos,
  } from '$lib/api_sharing';
  import { pluralTotal } from '$lib/format/count';
  import { plural } from '$lib/format/plural';
  import { ActivityFeed } from '$lib/sharing/activityFeed.svelte';
  import { moveStep, sentenceCase } from '$lib/sharing/recipient';
  import { toastStore } from '$stores/toast.svelte';
  import ActivityPanel from './ActivityPanel.svelte';
  import AlbumEditDialog from './AlbumEditDialog.svelte';
  import CopyProgress from './CopyProgress.svelte';
  import ContributeDialog, { type Contributed } from './ContributeDialog.svelte';
  import SharedGrid from './SharedGrid.svelte';
  import SharedTile from './SharedTile.svelte';
  import SharedViewer from './SharedViewer.svelte';
  import { backTo } from '$lib/projectPaths';

  interface Props {
    shareId: string;
  }
  let { shareId }: Props = $props();

  let album = $state.raw<SharedAlbum | null>(null);
  let photos = $state.raw<SharedPhoto[]>([]);
  let cursor = $state<string | null>(null);
  let total = $state({ total: 0, capped: false, unknown: false });
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let failure = $state<unknown>(null);
  let attempt = $state(0);
  let loadingMore = $state(false);
  /** The last page read failed; shown at the foot of the list with a Retry. */
  let moreError = $state<unknown>(null);

  let mode = $state<'view' | 'select' | 'arrange'>('view');
  let chosen = $state.raw<string[]>([]);
  let viewing = $state<number | null>(null);
  let panelOpen = $state(false);
  let contributing = $state(false);
  let editing = $state(false);
  let confirm = $state<{ act: 'remove'; ids: string[] } | { act: 'leave' } | null>(null);
  let busy = $state(false);
  let copying = $state.raw<JobRefWire | null>(null);
  let addButton = $state<HTMLElement | null>(null);

  const wide =
    typeof matchMedia === 'function' ? new MediaQuery('min-width: 64rem') : null;
  const desktop = $derived(wide?.current ?? false);

  let feed = $state.raw<ActivityFeed | null>(null);
  function ensureFeed(): ActivityFeed {
    if (!feed) {
      feed = new ActivityFeed(shareId);
      void feed.load();
    }
    return feed;
  }

  let controller: AbortController | null = null;
  $effect(() => {
    void attempt;
    controller?.abort();
    const mine = (controller = new AbortController());
    status = 'loading';
    Promise.all([
      getSharedAlbum(shareId, mine.signal),
      getSharedPhotos(shareId, null, mine.signal),
    ]).then(
      ([a, p]) => {
        if (mine.signal.aborted) return;
        album = a;
        photos = p.photos;
        cursor = p.next_cursor;
        total = { total: p.total, capped: p.total_capped, unknown: p.total_unknown };
        status = 'ready';
      },
      (e: unknown) => {
        if (mine.signal.aborted) return;
        failure = e;
        status = 'failed';
      },
    );
  });
  onDestroy(() => controller?.abort());

  async function more(): Promise<void> {
    if (!cursor || loadingMore) return;
    loadingMore = true;
    moreError = null;
    try {
      const got = await getSharedPhotos(shareId, cursor);
      photos = [...photos, ...got.photos];
      cursor = got.next_cursor;
    } catch (e) {
      moreError = e;
    } finally {
      loadingMore = false;
    }
  }

  function setMode(next: 'select' | 'arrange'): void {
    mode = mode === next ? 'view' : next;
    chosen = [];
  }

  function toggle(id: string): void {
    chosen = chosen.includes(id) ? chosen.filter((c) => c !== id) : [...chosen, id];
  }

  async function runRemove(ids: string[]): Promise<void> {
    busy = true;
    try {
      album = await removeSharedPhotos(shareId, { image_ids: ids });
      photos = photos.filter((p) => !ids.includes(p.image_id));
      chosen = [];
      viewing = null;
      mode = 'view';
      confirm = null;
      toastStore.success(`${plural(ids.length, 'photo')} removed from this album`);
      if (feed) void feed.load();
    } catch (e) {
      confirm = null;
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }

  async function runLeave(): Promise<void> {
    busy = true;
    try {
      await leaveSharedAlbum(shareId);
      await goto(resolve('/shared'));
    } catch (e) {
      confirm = null;
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }

  async function move(index: number, step: -1 | 1): Promise<void> {
    const next = moveStep(
      photos.map((p) => p.image_id),
      index,
      step,
    );
    if (!next || !album) return;
    try {
      album = await orderSharedAlbum(shareId, {
        ...next,
        expected_revision: album.revision,
      });
      const moved = photos[index]!;
      const rest = photos.filter((p) => p.image_id !== moved.image_id);
      const at = next.after_image_id
        ? rest.findIndex((p) => p.image_id === next.after_image_id) + 1
        : 0;
      photos = [...rest.slice(0, at), moved, ...rest.slice(at)];
    } catch (e) {
      toastStore.error(apiErrorText(e));
      attempt++;
    }
  }

  async function useAsCover(imageId: string): Promise<void> {
    if (!album) return;
    try {
      album = await editSharedAlbum(shareId, {
        title: null,
        description: null,
        cover_image_id: imageId,
        expected_revision: album.revision,
      });
      toastStore.success('Cover changed');
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
  }

  function contributed(what: Contributed): void {
    if (what.kind === 'copy') copying = what.job;
    else {
      toastStore.success(`${plural(what.count, 'photo')} sent to this album`);
      attempt++;
    }
  }

  function closeContribute(): void {
    contributing = false;
    queueMicrotask(() => addButton?.focus());
  }

  const canRemoveSome = $derived(photos.some((p) => p.can_remove));
</script>

<PageShell width="full">
  {#if status === 'loading'}
    <PageHeader title="Shared album" titleLoading back={backTo('/shared')} />
    <Skeleton lines={6} />
  {:else if status === 'failed' || !album}
    <PageHeader title="Shared album" back={backTo('/shared')} />
    <ErrorState
      title="This album did not load"
      error={failure}
      onretry={() => attempt++}
    />
  {:else}
    <PageHeader
      title={album.title}
      description={album.description ?? undefined}
      back={backTo('/shared')}
    >
      {#snippet meta()}
        <Chip title="The person who shares this album">
          Shared by {album!.owner_name}
        </Chip>
        <Chip tone="info">{sentenceCase(album!.role)}</Chip>
      {/snippet}
      {#snippet actions()}
        <div class="flex flex-wrap items-center gap-2" data-testid="album-acts">
          {#if album!.can_add}
            <span bind:this={addButton} class="contents">
              <Button
                variant="primary"
                icon="plus"
                onclick={() => (contributing = true)}
                data-testid="add-photos"
              >
                Add photos
              </Button>
            </span>
          {/if}
          <Button
            icon="message-circle"
            aria-pressed={panelOpen}
            onclick={() => {
              ensureFeed();
              panelOpen = !panelOpen;
            }}
            data-testid="open-activity"
          >
            Activity
          </Button>
          {#if canRemoveSome}
            <Button
              aria-pressed={mode === 'select'}
              onclick={() => setMode('select')}
              data-testid="select-photos"
            >
              Select
            </Button>
          {/if}
          {#if album!.can_edit}
            <Button
              aria-pressed={mode === 'arrange'}
              onclick={() => setMode('arrange')}
              data-testid="arrange-photos"
            >
              Arrange
            </Button>
            <Button
              icon="pencil"
              onclick={() => (editing = true)}
              data-testid="edit-album"
            >
              Edit details
            </Button>
          {/if}
          {#if album!.can_leave}
            <Button
              variant="ghost"
              onclick={() => (confirm = { act: 'leave' })}
              data-testid="leave-album"
            >
              Leave album
            </Button>
          {/if}
        </div>
      {/snippet}
    </PageHeader>

    {#if copying}
      <CopyProgress
        {shareId}
        job={copying}
        onrefresh={() => {
          copying = null;
          attempt++;
        }}
        ondismiss={() => (copying = null)}
      />
    {/if}

    {#if mode === 'select'}
      <div
        class="mb-3 flex flex-wrap items-center gap-2 rounded-card border border-line bg-surface-1 px-3 py-2"
        data-testid="select-bar"
      >
        <span class="text-body text-fg-1 tabular-nums" aria-live="polite">
          {plural(chosen.length, 'photo')} selected
        </span>
        <Button
          size="sm"
          variant="danger"
          icon="trash"
          disabled={chosen.length === 0}
          onclick={() => (confirm = { act: 'remove', ids: chosen })}
          data-testid="remove-selected"
        >
          Remove from album
        </Button>
        <Button size="sm" variant="ghost" onclick={() => setMode('select')}>
          Cancel
        </Button>
      </div>
    {/if}

    <div class={panelOpen && desktop ? 'grid grid-cols-[minmax(0,1fr)_22rem] gap-4' : ''}>
      <div class="min-w-0">
        {#if photos.length === 0}
          <EmptyState
            icon="album"
            title="No photos in this album yet"
            description={album.can_add
              ? 'Add photos from your library or this device.'
              : undefined}
          />
        {:else}
          <div class="mb-2 flex items-center justify-between gap-3">
            <p class="text-meta text-fg-2 tabular-nums" data-testid="album-shown">
              {pluralTotal(total.total, total.capped, 'photo')}
            </p>
            <TileSizeSlider family="timeline" />
          </div>
          <SharedGrid {photos} label="Photos of {album.title}">
            {#snippet tile(photo, box, i)}
              <SharedTile
                {photo}
                {box}
                {mode}
                selected={chosen.includes(photo.image_id)}
                first={i === 0}
                last={i === photos.length - 1}
                onopen={() => {
                  ensureFeed();
                  viewing = i;
                }}
                ontoggle={() => toggle(photo.image_id)}
                onmove={(step) => void move(i, step)}
              />
            {/snippet}
          </SharedGrid>
          {#if cursor}
            <InfiniteFooter
              shown={photos.length}
              total={total.total}
              capped={total.capped}
              unknown={total.unknown}
              noun="photos"
              loading={loadingMore}
              error={moreError}
              testid="show-more"
              onmore={() => more()}
            />
          {/if}
        {/if}
      </div>
      {#if panelOpen && desktop && feed}
        <aside
          class="sticky top-4 h-fit max-h-[calc(100vh-2rem)] overflow-y-auto rounded-card border border-line bg-surface-1 p-4"
          aria-label="Activity"
          data-testid="activity-side"
        >
          <h2 class="mb-3 text-title font-semibold text-fg-1">Activity</h2>
          <ActivityPanel {feed} canComment={album.can_comment} />
        </aside>
      {/if}
    </div>

    {#if panelOpen && !desktop && feed}
      <Drawer
        label="Activity"
        side="right"
        widthClass="w-full"
        onclose={() => (panelOpen = false)}
      >
        <div class="p-4">
          <ActivityPanel {feed} canComment={album.can_comment} />
        </div>
      </Drawer>
    {/if}

    {#if viewing !== null}
      <SharedViewer
        {photos}
        index={viewing}
        load={(imageId, signal) => getSharedPhoto(shareId, imageId, signal)}
        onclose={() => (viewing = null)}
        onindex={(i) => (viewing = i)}
        onremove={(p) => (confirm = { act: 'remove', ids: [p.image_id] })}
      >
        {#snippet side(detail)}
          {#if album!.can_edit}
            <Button
              size="sm"
              onclick={() => void useAsCover(detail.image_id)}
              data-testid="use-cover"
            >
              Use as album cover
            </Button>
          {/if}
          {#if detail.can_comment && feed}
            <ActivityPanel
              {feed}
              imageId={detail.image_id}
              canComment={detail.can_comment}
            />
          {/if}
        {/snippet}
      </SharedViewer>
    {/if}

    {#if contributing}
      <ContributeDialog {shareId} onclose={closeContribute} ondone={contributed} />
    {/if}
    {#if editing}
      <AlbumEditDialog
        {album}
        onclose={() => (editing = false)}
        onsaved={(next) => (album = next)}
      />
    {/if}
    {#if confirm?.act === 'remove'}
      <ConfirmDialog
        title="Remove from this album?"
        confirmLabel="Remove {plural(confirm.ids.length, 'photo')}"
        danger
        {busy}
        onconfirm={() => void runRemove((confirm as { ids: string[] }).ids)}
        oncancel={() => (confirm = null)}
      >
        <p class="text-body text-fg-1">
          {plural(confirm.ids.length, 'photo')} leave this album for everyone it is shared with.
        </p>
      </ConfirmDialog>
    {:else if confirm?.act === 'leave'}
      <ConfirmDialog
        title="Leave this album?"
        confirmLabel="Leave album"
        danger
        {busy}
        onconfirm={() => void runLeave()}
        oncancel={() => (confirm = null)}
      >
        <p class="text-body text-fg-1">
          "{album.title}" no longer appears in your shared albums until it is shared with
          you again.
        </p>
      </ConfirmDialog>
    {/if}
  {/if}
</PageShell>
