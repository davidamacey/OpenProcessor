<script lang="ts">
  /**
   * Makes an album or edits one: its name, an optional description and the order its photos
   * show in. The server refuses an edit made on a stale revision; its sentence is shown as
   * sent.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { Album, AlbumCreate } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { createAlbum, patchAlbum } from '$lib/api_libraryCollections';

  type AlbumSort = AlbumCreate['sort'];

  interface Props {
    /** The album being edited; left out to make a new one. */
    album?: Album;
    onclose: () => void;
    onsaved: (album: Album) => void;
  }
  let { album, onclose, onsaved }: Props = $props();

  const SORTS: { value: AlbumSort; label: string }[] = [
    { value: 'position', label: 'The order I set' },
    { value: 'taken_desc', label: 'Newest first' },
    { value: 'taken_asc', label: 'Oldest first' },
  ];

  // svelte-ignore state_referenced_locally
  let title = $state(album?.title ?? '');
  // svelte-ignore state_referenced_locally
  let description = $state(album?.description ?? '');
  // svelte-ignore state_referenced_locally
  let sort = $state<AlbumSort>(album?.sort ?? 'position');
  let busy = $state(false);
  let error = $state<string | null>(null);

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (busy || title.trim() === '') return;
    busy = true;
    error = null;
    try {
      const text = description.trim() === '' ? null : description.trim();
      const saved = album
        ? await patchAlbum(album.album_id, {
            title: title.trim(),
            description: text,
            cover_image_id: null,
            sort,
            expected_revision: album.revision,
          })
        : await createAlbum({ title: title.trim(), description: text, sort });
      onsaved(saved);
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<Modal label={album ? 'Edit album' : 'New album'} {onclose} data-testid="album-dialog">
  <h2 class="mb-3 text-title font-semibold text-fg-1">
    {album ? 'Edit album' : 'New album'}
  </h2>
  <form onsubmit={save} class="flex flex-col gap-3">
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Name</span>
      <input
        class="input w-full"
        type="text"
        bind:value={title}
        maxlength="200"
        required
        data-testid="album-title"
      />
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Description</span>
      <input
        class="input w-full"
        type="text"
        bind:value={description}
        data-testid="album-description"
      />
      <span class="mt-1 block text-caption text-fg-3">
        Optional. Shown under the name.
      </span>
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Photo order</span>
      <select class="select w-full" bind:value={sort} data-testid="album-sort">
        {#each SORTS as s (s.value)}
          <option value={s.value}>{s.label}</option>
        {/each}
      </select>
    </label>
    {#if error}
      <p class="text-body text-danger-text" role="alert" data-testid="album-error">
        {error}
      </p>
    {/if}
    <div class="mt-1 flex justify-end gap-2">
      <Button onclick={onclose}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={title.trim() === ''}
        data-testid="album-save"
      >
        {album ? 'Save album' : 'Create album'}
      </Button>
    </div>
  </form>
</Modal>
