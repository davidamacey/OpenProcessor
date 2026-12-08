<script lang="ts">
  /**
   * Adds photos to a shared album the person may add to: from their own library (the shared
   * picker, then the server copies them) or from this device (an upload to the share). The
   * server decides what is accepted; its refusals are shown in its words. The dialog is shown
   * only when the album's served `can_add` is true.
   */
  import { onDestroy } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import PhotoPickDialog from '$components/library/PhotoPickDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { JobRefWire } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { copyToSharedAlbum } from '$lib/api_sharing';
  import { formatBytes } from '$lib/format/bytes';
  import { plural } from '$lib/format/plural';
  import { ownLibraryReader } from '$lib/sharing/ownLibrary';
  import { uploadToSharedAlbum } from '$lib/api_sharingRecipient';
  import { projectsStore } from '$stores/projects.svelte';

  export type Contributed =
    { kind: 'copy'; job: JobRefWire } | { kind: 'upload'; count: number };

  interface Props {
    shareId: string;
    onclose: () => void;
    ondone: (what: Contributed) => void;
  }
  let { shareId, onclose, ondone }: Props = $props();

  let mode = $state<'choose' | 'library' | 'device'>('choose');
  let files = $state.raw<File[]>([]);
  let busy = $state(false);
  let error = $state<string | null>(null);
  let input = $state<HTMLInputElement | null>(null);
  const own = projectsStore.defaultProject;
  const ctrl = new AbortController();
  onDestroy(() => ctrl.abort());

  function choose(): void {
    files = [...(input?.files ?? [])];
    error = null;
  }

  async function upload(): Promise<void> {
    if (busy || files.length === 0) return;
    busy = true;
    error = null;
    try {
      const out = await uploadToSharedAlbum(shareId, files, ctrl.signal);
      if (out.accepted > 0) ondone({ kind: 'upload', count: out.accepted });
      if (out.refused.length > 0) {
        error = out.refused.join(' ');
      } else {
        onclose();
      }
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

{#if mode === 'library' && own}
  <PhotoPickDialog
    label="Add photos from your library to this album"
    heading="Add from my library"
    lead="Pick photos from your own library to copy into this album."
    empty="Your library has no photos to add."
    read={ownLibraryReader(own)}
    add={async (ids) => {
      const job = await copyToSharedAlbum(shareId, {
        from_project: own.slug,
        image_ids: ids,
      });
      ondone({ kind: 'copy', job });
      onclose();
    }}
    {onclose}
  />
{:else}
  <Modal
    label="Add photos to this album"
    onclose={busy ? undefined : onclose}
    data-testid="contribute-dialog"
  >
    <h2 class="mb-3 text-title font-semibold text-fg-1">Add photos</h2>
    {#if mode === 'choose'}
      <div class="flex flex-col gap-2">
        <Button
          icon="library"
          disabled={!own}
          disabledReason="You have no library of your own to add from."
          onclick={() => (mode = 'library')}
          data-testid="contribute-library"
        >
          From my library
        </Button>
        <Button
          icon="upload"
          onclick={() => (mode = 'device')}
          data-testid="contribute-device"
        >
          From this device
        </Button>
      </div>
      <div class="mt-4 flex justify-end">
        <Button variant="ghost" onclick={onclose}>Cancel</Button>
      </div>
    {:else}
      <input
        bind:this={input}
        type="file"
        accept="image/*"
        multiple
        class="sr-only"
        tabindex="-1"
        aria-label="Photos to add"
        onchange={choose}
        data-testid="contribute-input"
      />
      <Button icon="plus" onclick={() => input?.click()} data-testid="contribute-choose">
        Choose photos
      </Button>
      {#if files.length > 0}
        <p class="mt-3 text-meta text-fg-2" data-testid="contribute-count">
          {plural(files.length, 'photo')}, {formatBytes(
            files.reduce((n, f) => n + f.size, 0),
          )}
        </p>
        <ul class="mt-1 max-h-40 overflow-y-auto text-body text-fg-1">
          {#each files as file (file.name + file.size + file.lastModified)}
            <li class="truncate" title={file.name}>{file.name}</li>
          {/each}
        </ul>
      {/if}
      {#if error}
        <p
          class="mt-3 text-body text-danger-text"
          role="alert"
          data-testid="contribute-error"
        >
          {error}
        </p>
      {/if}
      <div class="mt-4 flex flex-wrap justify-end gap-2">
        <Button variant="ghost" disabled={busy} onclick={() => (mode = 'choose')}>
          Back
        </Button>
        <Button
          variant="primary"
          icon="upload"
          loading={busy}
          disabled={files.length === 0}
          onclick={() => void upload()}
          data-testid="contribute-upload"
        >
          Upload {files.length > 0 ? plural(files.length, 'photo') : ''}
        </Button>
      </div>
    {/if}
  </Modal>
{/if}
