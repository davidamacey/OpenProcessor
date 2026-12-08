<script lang="ts">
  /**
   * The bar above the results of an opened saved search: its name, Edit rule (the album's
   * editor) and Delete (asks once; the photos are untouched). Its name comes from the album, so
   * a saved search that cannot be read shows no bar.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { deleteSmartAlbum, getSmartAlbum } from '$lib/api_libraryCollections';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { toastStore } from '$stores/toast.svelte';

  let { smartAlbumId }: { smartAlbumId: string } = $props();

  let title = $state<string | null>(null);
  let deleting = $state(false);
  let busy = $state(false);

  const albumHref = $derived(
    libraryHref(`/library/smart-albums/${encodeURIComponent(smartAlbumId)}`),
  );

  $effect(() => {
    const ctrl = new AbortController();
    title = null;
    getSmartAlbum(smartAlbumId, ctrl.signal).then(
      (a) => (title = a.title),
      () => undefined,
    );
    return () => ctrl.abort();
  });

  async function remove(): Promise<void> {
    if (busy) return;
    busy = true;
    try {
      await deleteSmartAlbum(smartAlbumId);
      toastStore.success(`Saved search "${title}" deleted. Your photos are untouched.`);
      void goto(resolve(libraryHref('/library/smart-albums') as '/'));
    } catch (e) {
      toastStore.error(apiErrorText(e));
      deleting = false;
    } finally {
      busy = false;
    }
  }
</script>

{#if title !== null}
  <div
    class="flex flex-wrap items-center gap-2 px-4 pb-3 md:px-gutter"
    data-testid="saved-search-bar"
  >
    <Icon name="smart-album" size={16} />
    <span class="text-body font-semibold text-fg-1" data-testid="saved-search-title">
      {title}
    </span>
    <span class="text-meta text-fg-3">Saved search</span>
    <a
      class="btn touch:min-h-11"
      href={resolve(`${albumHref}?edit` as '/')}
      data-testid="saved-search-edit"
    >
      <Icon name="pencil" size={16} />Edit rule
    </a>
    <Button
      icon="trash"
      onclick={() => (deleting = true)}
      data-testid="saved-search-delete"
    >
      Delete saved search
    </Button>
  </div>
  {#if deleting}
    <ConfirmDialog
      title="Delete this saved search?"
      confirmLabel="Delete saved search"
      danger
      {busy}
      onconfirm={() => void remove()}
      oncancel={() => (deleting = false)}
    >
      <p class="text-body text-fg-1">
        "{title}" is removed and cannot be brought back. Your photos are not touched.
      </p>
    </ConfirmDialog>
  {/if}
{/if}
