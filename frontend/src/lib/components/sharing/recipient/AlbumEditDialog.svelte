<script lang="ts">
  /**
   * An editor changes the album's title and description. Only what changed is sent, with the
   * revision that was read; a stale revision is refused by the server in its own words and the
   * dialog shows it, so nobody's change is overwritten silently.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { SharedAlbum } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { editSharedAlbum } from '$lib/api_sharing';

  interface Props {
    album: SharedAlbum;
    onclose: () => void;
    onsaved: (album: SharedAlbum) => void;
  }
  let { album, onclose, onsaved }: Props = $props();

  /* svelte-ignore state_referenced_locally */
  let title = $state(album.title);
  /* svelte-ignore state_referenced_locally */
  let description = $state(album.description ?? '');
  let busy = $state(false);
  let error = $state<string | null>(null);
  const fieldId = $props.id();
  const titleId = `${fieldId}-title`;
  const descriptionId = `${fieldId}-description`;

  const changed = $derived(
    title.trim() !== album.title || description.trim() !== (album.description ?? ''),
  );

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (!changed || busy || title.trim() === '') return;
    busy = true;
    error = null;
    try {
      onsaved(
        await editSharedAlbum(album.share_id, {
          title: title.trim() !== album.title ? title.trim() : null,
          description:
            description.trim() !== (album.description ?? '') ? description.trim() : null,
          cover_image_id: null,
          expected_revision: album.revision,
        }),
      );
      onclose();
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<Modal
  label="Edit this album"
  onclose={busy ? undefined : onclose}
  data-testid="album-edit"
>
  <form onsubmit={save} class="flex flex-col gap-3">
    <h2 class="text-title font-semibold text-fg-1">Edit this album</h2>
    <div class="flex flex-col gap-1">
      <label class="text-meta font-medium text-fg-2" for={titleId}>Title</label>
      <input
        id={titleId}
        class="input w-full"
        bind:value={title}
        data-testid="album-title"
      />
    </div>
    <div class="flex flex-col gap-1">
      <label class="text-meta font-medium text-fg-2" for={descriptionId}>
        Description
      </label>
      <textarea
        id={descriptionId}
        class="input min-h-20 w-full resize-y"
        rows="3"
        bind:value={description}
        data-testid="album-description"></textarea>
    </div>
    {#if error}
      <p class="text-body text-danger-text" role="alert" data-testid="album-edit-error">
        {error}
      </p>
    {/if}
    <div class="flex justify-end gap-2">
      <Button variant="ghost" disabled={busy} onclick={onclose}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={!changed || title.trim() === ''}
        data-testid="album-save"
      >
        Save changes
      </Button>
    </div>
  </form>
</Modal>
