<script lang="ts">
  /**
   * Adds photos to a shared album the person may add to: from their own library (the shared
   * picker, then the server copies them) or from this device (an upload to the share). Device
   * photos go one per request, so the dialog can say how far it is and Stop; what was not sent
   * stays chosen. The server decides what is accepted; its refusals are shown in its words. The
   * page is told what was added when the dialog closes, because it reads the album again then.
   * The dialog is shown only when the album's served `can_add` is true.
   */
  import { onDestroy } from 'svelte';
  import { SvelteSet } from 'svelte/reactivity';
  import Modal from '$components/Modal.svelte';
  import PhotoPickDialog from '$components/library/PhotoPickDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { JobRefWire } from '$contracts/ts/libraryWire';
  import { ApiError, apiErrorText } from '$lib/api_errors';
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
  /** Photos of the run in progress that have their answer. */
  let progress = $state({ done: 0, total: 0 });
  /** What a run that did not add every photo says, with the served reasons. */
  let result = $state<string | null>(null);
  let error = $state<string | null>(null);
  let input = $state<HTMLInputElement | null>(null);
  const own = projectsStore.defaultProject;
  let ctrl: AbortController | null = null;
  onDestroy(() => ctrl?.abort());
  /** Photos added by this device since the dialog opened, not yet told to the page. */
  let added = 0;

  // A limit, a gone share or a lost sign-in answers every photo after this one the same way.
  const REFUSES_ALL = [401, 403, 404, 413];

  function close(): void {
    if (added > 0) ondone({ kind: 'upload', count: added });
    added = 0;
    onclose();
  }

  function choose(): void {
    files = [...(input?.files ?? [])];
    result = null;
    error = null;
  }

  async function upload(): Promise<void> {
    if (busy || files.length === 0) return;
    busy = true;
    result = null;
    error = null;
    const queue = files;
    const run = (ctrl = new AbortController());
    const reasons = new SvelteSet<string>();
    const unsent: File[] = [];
    let accepted = 0;
    progress = { done: 0, total: queue.length };
    for (const [i, file] of queue.entries()) {
      try {
        const out = await uploadToSharedAlbum(shareId, [file], run.signal);
        accepted += out.accepted;
        for (const reason of out.refused) reasons.add(reason);
      } catch (e) {
        if (run.signal.aborted) {
          unsent.push(...queue.slice(i));
          break;
        }
        reasons.add(apiErrorText(e));
        unsent.push(file);
        if (e instanceof ApiError && REFUSES_ALL.includes(e.status)) {
          unsent.push(...queue.slice(i + 1));
          break;
        }
      }
      progress = { done: i + 1, total: queue.length };
    }
    busy = false;
    added += accepted;
    if (accepted === queue.length) return close();
    files = unsent;
    const rest = unsent.length > 0 ? `, ${unsent.length} not sent` : '';
    const stopped = run.signal.aborted ? 'Stopped. ' : '';
    result = `${stopped}${accepted} of ${queue.length} added${rest}.`;
    error = reasons.size > 0 ? [...reasons].join(' ') : null;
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
      close();
    }}
    onclose={close}
  />
{:else}
  <Modal
    label="Add photos to this album"
    onclose={busy ? undefined : close}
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
        <Button variant="ghost" onclick={close}>Cancel</Button>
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
      <Button
        icon="plus"
        disabled={busy}
        onclick={() => input?.click()}
        data-testid="contribute-choose"
      >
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
      {#if busy}
        <div class="mt-3 space-y-1" aria-live="polite" data-testid="contribute-progress">
          <progress
            class="block h-2 w-full"
            max={progress.total}
            value={progress.done}
            aria-label="Photos sent"
          ></progress>
          <p class="text-meta text-fg-2 tabular-nums">
            {progress.done.toLocaleString()} of {progress.total.toLocaleString()} sent
          </p>
        </div>
      {/if}
      {#if result}
        <p class="mt-3 text-body text-fg-1" role="status" data-testid="contribute-result">
          {result}
        </p>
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
        {#if busy}
          <Button icon="x" onclick={() => ctrl?.abort()} data-testid="contribute-stop">
            Stop
          </Button>
        {/if}
        {#if result}
          <Button variant="ghost" onclick={close}>Close</Button>
        {:else}
          <Button variant="ghost" disabled={busy} onclick={() => (mode = 'choose')}>
            Back
          </Button>
        {/if}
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
