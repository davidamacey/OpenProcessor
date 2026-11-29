<script lang="ts">
  /**
   * One smart album: the photos its rule matches now, with Edit rule and Delete beside the
   * title. `new` as the id opens the rule builder for a new one; Edit rule opens it on the
   * saved one (`?edit`). Deleting asks once: a smart album has no undo (its photos are
   * untouched).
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
  import { apiErrorText } from '$lib/api_errors';
  import {
    deleteSmartAlbum,
    getRuleSchema,
    getSmartAlbum,
  } from '$lib/api_libraryCollections';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import LibraryPhotoList from '$components/library/LibraryPhotoList.svelte';
  import { ruleSummary } from './ruleSummary';
  import SmartAlbumEditor from './SmartAlbumEditor.svelte';

  let { smartAlbumId }: { smartAlbumId: string } = $props();

  const isNew = $derived(smartAlbumId === 'new');
  const editing = $derived(isNew || page.url.searchParams.has('edit'));
  const listHref = libraryHref('/library/smart-albums');

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let album = $state<SmartAlbum | null>(null);
  let deleting = $state(false);
  let busy = $state(false);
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

{#if status === 'loading'}
  <PageShell width="full">
    <PageHeader title="Smart album" />
    <div data-testid="smart-album-loading"><PhotoGridSkeleton /></div>
  </PageShell>
{:else if status === 'failed' || (!isNew && !album)}
  <PageShell width="full">
    <PageHeader title="Smart album" />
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
    />
    {#key smartAlbumId}
      <SmartAlbumEditor
        smartAlbum={album ?? undefined}
        oncancel={() =>
          void goto(resolve((isNew ? listHref : pageOf(smartAlbumId)) as '/'))}
        onsaved={saved}
      />
    {/key}
  </PageShell>
{:else if album}
  {@const current = album}
  <LibraryPhotoList
    title={current.title}
    help={`${current.kind === 'saved_search' ? 'Saved search' : 'Smart album'}. ${ruleSummary(current.rule, fields)}`}
    filter={{ ...NO_FILTER, smart_album: current.smart_album_id }}
    failedTitle="The photos of this smart album did not load"
  >
    {#snippet actions()}
      <a class="btn" href={resolve(listHref as '/')} data-testid="all-smart-albums">
        <Icon name="arrow-left" size={16} />All smart albums
      </a>
      <a
        class="btn btn-primary"
        href={resolve(`${pageOf(current.smart_album_id)}?edit` as '/')}
        data-testid="edit-rule"
      >
        <Icon name="pencil" size={16} />Edit rule
      </a>
      <Button
        variant="danger"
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
        title="No photo matches this rule"
        description="{ruleSummary(
          current.rule,
          fields,
        )}. The album fills itself as photos that match arrive. Use Edit rule above to change what it matches."
      />
    {/snippet}
  </LibraryPhotoList>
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
