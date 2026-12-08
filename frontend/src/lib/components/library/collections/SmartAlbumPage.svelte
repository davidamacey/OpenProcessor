<script lang="ts">
  /**
   * One smart album: the photos its rule matches now, with Edit rule and Delete beside the
   * title. `new` as the id opens the rule builder for a new one; Edit rule opens it on the
   * saved one (`?edit`). Deleting asks once: a smart album has no undo (its photos are
   * untouched). A calendar album has no rule to edit: it shows the entry it follows, how many
   * photos the person added and took out, a mode picker, and "Take out of album" on a selection.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type { RuleFieldSpec, SmartAlbum } from '$contracts/ts/libraryWire';
  import CalendarAlbumAddPhotos from './CalendarAlbumAddPhotos.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import Popover from '$components/ui/Popover.svelte';
  import {
    ALBUM_KIND_LABELS,
    ALBUM_MODE_LABELS,
    formatSpan,
    wordsOf,
  } from '$components/library/calendar/calendarLabels';
  import {
    deleteSmartAlbum,
    getRuleSchema,
    getSmartAlbum,
    removeFromSmartAlbum,
    setSmartAlbumMode,
  } from '$lib/api_libraryCollections';
  import type { Act } from '$lib/library/libraryActs';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { searchHref } from '$lib/library/searchUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import LibraryPhotoList from '$components/library/LibraryPhotoList.svelte';
  import { ruleSummary } from './ruleSummary';
  import SmartAlbumEditor from './SmartAlbumEditor.svelte';
  import { backTo } from '$lib/projectPaths';

  let { smartAlbumId }: { smartAlbumId: string } = $props();

  const isNew = $derived(smartAlbumId === 'new');
  const listHref = libraryHref('/library/smart-albums');
  const back = backTo('/library/smart-albums');

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let album = $state<SmartAlbum | null>(null);
  let deleting = $state(false);
  let busy = $state(false);
  let addingPhotos = $state(false);
  let photosVersion = $state(0);
  const editing = $derived(
    isNew || (page.url.searchParams.has('edit') && album?.kind !== 'calendar_album'),
  );
  /** The schema's field labels, which put the rule into words; without them the codes show. */
  let fields = $state<RuleFieldSpec[]>([]);

  async function load(signal?: AbortSignal): Promise<void> {
    if (isNew) {
      status = 'ready';
      return;
    }
    status = 'loading';
    try {
      album = await getSmartAlbum(smartAlbumId, signal);
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  // A saved search is not a set of photos the library can list: its words or example photo run
  // again in Search, so the page hands it over. Edit rule (`?edit`) still opens its editor.
  const opensInSearch = $derived(
    !isNew &&
      !editing &&
      album?.kind === 'saved_search' &&
      album.smart_album_id === smartAlbumId,
  );
  $effect(() => {
    if (opensInSearch && album) {
      void goto(
        resolve(
          searchHref({
            q: '',
            filter: { ...NO_FILTER, smart_album: album.smart_album_id },
          }) as '/',
        ),
        { replaceState: true },
      );
    }
  });

  $effect(() => {
    const ctrl = new AbortController();
    void load(ctrl.signal);
    if (!isNew) {
      getRuleSchema(ctrl.signal).then(
        (schema) => (fields = schema.fields),
        // The words are a help: without the labels the rule shows by its field codes.
        () => undefined,
      );
    }
    return () => ctrl.abort();
  });

  const pageOf = (id: string): string =>
    libraryHref(`/library/smart-albums/${encodeURIComponent(id)}`);

  function saved(next: SmartAlbum): void {
    album = next;
    toastStore.success(`Smart album "${next.title}" saved`);
    void goto(resolve(pageOf(next.smart_album_id) as '/'));
  }

  async function setMode(mode: string, undo = true): Promise<void> {
    if (!album || busy || album.mode === mode) return;
    busy = true;
    const before = album.mode;
    try {
      album = await setSmartAlbumMode(album.smart_album_id, mode);
      toastStore.push({
        kind: 'success',
        text: modeWord(mode),
        ttl_ms: 8000,
        action: undo
          ? { label: 'Undo', run: () => void setMode(before, false) }
          : undefined,
      });
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }

  /** Takes the selected single photos out; the route takes photo ids only, so a selection of
   *  whole months is refused rather than guessed at. */
  function takeOut(albumId: string): Act {
    return {
      write: async (selection) => {
        if (!selection.image_ids) {
          throw new Error('Select single photos to take them out of this album.');
        }
        const done = await removeFromSmartAlbum(albumId, selection.image_ids);
        album = done.album;
        return {
          dry_run: false,
          n_photos: done.n_photos,
          changes: {},
          op_id: done.op_id,
          job_id: null,
        };
      },
      done: (photos) => `${photos} taken out of the album`,
    };
  }

  /** The photos were chosen and added; Undo takes exactly these out again. */
  function photosAdded(imageIds: string[], next: SmartAlbum): void {
    album = next;
    addingPhotos = false;
    photosVersion++;
    toastStore.push({
      kind: 'success',
      text: `${plural(imageIds.length, 'photo')} added to the album`,
      ttl_ms: 8000,
      action: {
        label: 'Undo',
        run: () =>
          void removeFromSmartAlbum(next.smart_album_id, imageIds).then(
            (done) => {
              album = done.album;
              photosVersion++;
              toastStore.success(`${plural(imageIds.length, 'photo')} taken out again`);
            },
            (e: unknown) => toastStore.error(apiErrorText(e)),
          ),
      },
    });
  }

  const modeWord = (mode: string): string => ALBUM_MODE_LABELS[mode]?.label ?? mode;

  const followed = (a: SmartAlbum): string =>
    a.calendar_event
      ? `Follows "${a.calendar_event.summary}", ${formatSpan(a.calendar_event.start, a.calendar_event.end)}`
      : 'Its entry is gone; the album keeps its photos';

  const counts = (a: SmartAlbum): string =>
    `${plural(a.n_added, 'photo')} added by you, ${plural(a.n_removed, 'photo')} taken out`;

  async function remove(): Promise<void> {
    if (!album || busy) return;
    busy = true;
    try {
      await deleteSmartAlbum(album.smart_album_id);
      toastStore.success(
        `Smart album "${album.title}" deleted. Your photos are untouched.`,
      );
      void goto(resolve(listHref as '/'));
    } catch (e) {
      toastStore.error(apiErrorText(e));
      deleting = false;
    } finally {
      busy = false;
    }
  }
</script>

{#if status === 'loading' || opensInSearch}
  <PageShell width="full">
    <PageHeader title="Smart album" {back} />
    <div data-testid="smart-album-loading"><PhotoGridSkeleton /></div>
  </PageShell>
{:else if status === 'failed' || (!isNew && !album)}
  <PageShell width="full">
    <PageHeader title="Smart album" {back} />
    <ErrorState
      title="This smart album did not load"
      {error}
      onretry={() => void load()}
    />
  </PageShell>
{:else if editing}
  <PageShell width="full">
    <PageHeader
      title={isNew ? 'New smart album' : `Edit ${album?.title ?? 'smart album'}`}
      {back}
    />
    {#key smartAlbumId}
      <SmartAlbumEditor
        presetId={isNew ? page.url.searchParams.get('preset') : null}
        smartAlbum={album ?? undefined}
        oncancel={() =>
          void goto(resolve((isNew ? listHref : pageOf(smartAlbumId)) as '/'))}
        onsaved={saved}
      />
    {/key}
  </PageShell>
{:else if album}
  {@const current = album}
  {#key photosVersion}
    <LibraryPhotoList
      title={current.title}
      {back}
      help={current.kind === 'calendar_album'
        ? `${followed(current)} · ${counts(current)}`
        : `${wordsOf(ALBUM_KIND_LABELS, current.kind)}. ${ruleSummary(current.rule, fields)}`}
      filter={{ ...NO_FILTER, smart_album: current.smart_album_id }}
      failedTitle="The photos of this smart album did not load"
    >
      {#snippet actions()}
        {#if current.kind === 'calendar_album'}
          <Popover label="Album mode" panelClass="w-80 p-3">
            {#snippet trigger({ open, attrs })}
              <button
                type="button"
                class="btn touch:min-h-11"
                data-testid="album-mode-toggle"
                {...attrs}
              >
                Album mode: {modeWord(current.mode)}
                <Icon name={open ? 'chevron-up' : 'chevron-down'} size={14} />
              </button>
            {/snippet}
            <div role="radiogroup" aria-label="Album mode" class="flex flex-col gap-2">
              {#each Object.entries(ALBUM_MODE_LABELS) as [mode, words] (mode)}
                <label class="flex items-start gap-2 text-body text-fg-1 touch:min-h-11">
                  <input
                    type="radio"
                    class="mt-1"
                    name="album-mode"
                    value={mode}
                    checked={current.mode === mode}
                    disabled={busy}
                    onchange={() => void setMode(mode)}
                    data-testid="album-mode-{mode}"
                  />
                  <span>
                    <span class="block">{words.label}</span>
                    <span class="block text-meta text-fg-3">{words.help}</span>
                  </span>
                </label>
              {/each}
            </div>
          </Popover>
          <Button
            icon="plus"
            onclick={() => (addingPhotos = true)}
            data-testid="add-to-album"
          >
            Add photos
          </Button>
        {:else}
          <a
            class="btn btn-primary"
            href={resolve(`${pageOf(current.smart_album_id)}?edit` as '/')}
            data-testid="edit-rule"
          >
            <Icon name="pencil" size={16} />Edit rule
          </a>
        {/if}
        <Button
          icon="trash"
          onclick={() => (deleting = true)}
          data-testid="delete-smart-album"
        >
          Delete smart album
        </Button>
      {/snippet}
      {#snippet empty()}
        <EmptyState
          icon="smart-album"
          title={current.kind === 'calendar_album'
            ? 'No photos in this album yet'
            : 'No photo matches this rule'}
          description={current.kind === 'calendar_album'
            ? 'The album fills itself with photos taken during the entry as they arrive.'
            : `${ruleSummary(current.rule, fields)}. The album fills itself as photos that match arrive.`}
        >
          {#snippet action()}
            {#if current.kind !== 'calendar_album'}
              <a
                class="btn touch:min-h-11"
                href={resolve(`${pageOf(current.smart_album_id)}?edit` as '/')}
                data-testid="empty-edit-rule"
              >
                <Icon name="pencil" size={16} />Edit rule
              </a>
            {/if}
          {/snippet}
        </EmptyState>
      {/snippet}
      {#snippet selectionActs({ run, busy: running })}
        {#if current.kind === 'calendar_album'}
          <Button
            icon="image-minus"
            disabled={running}
            onclick={() => void run(takeOut(current.smart_album_id))}
            data-testid="take-out-of-album"
          >
            Take out of album
          </Button>
        {/if}
      {/snippet}
    </LibraryPhotoList>
  {/key}
  {#if addingPhotos}
    <CalendarAlbumAddPhotos
      smartAlbumId={current.smart_album_id}
      onclose={() => (addingPhotos = false)}
      onadded={photosAdded}
    />
  {/if}
  {#if deleting}
    <ConfirmDialog
      title="Delete this smart album?"
      confirmLabel="Delete smart album"
      danger
      {busy}
      onconfirm={() => void remove()}
      oncancel={() => (deleting = false)}
    >
      <p class="text-body text-fg-1">
        "{current.title}" is removed and cannot be brought back. Your photos are not
        touched.
      </p>
    </ConfirmDialog>
  {/if}
{/if}
