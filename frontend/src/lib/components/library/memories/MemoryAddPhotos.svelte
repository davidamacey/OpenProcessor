<script lang="ts">
  /**
   * Add photos to a memory: the photos of its own period that it does not hold, as the server
   * lists them. A photo the library counts as a utility photo (a receipt, a screenshot) carries
   * the served mark; adding it is still the person's choice. Choosing posts the ids.
   */
  import { onDestroy } from 'svelte';
  import { SvelteSet } from 'svelte/reactivity';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { MemoryCandidate, Memory } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { apiErrorText } from '$lib/api_errors';
  import { addMemoryPhotos, getMemoryCandidates } from '$lib/api_libraryMemories';
  import { plural } from '$lib/format/plural';

  interface Props {
    memoryId: string;
    onclose: () => void;
    /** The photos were added: the ids and the memory as the server now holds it. */
    onadded: (imageIds: string[], memory: Memory) => void;
  }
  let { memoryId, onclose, onadded }: Props = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let candidates = $state.raw<MemoryCandidate[]>([]);
  let adding = $state(false);
  let addError = $state<string | null>(null);
  const chosen = new SvelteSet<string>();
  let ctrl = new AbortController();

  async function load(): Promise<void> {
    ctrl.abort();
    const mine = (ctrl = new AbortController());
    status = 'loading';
    try {
      const read = await getMemoryCandidates(memoryId, mine.signal);
      if (mine.signal.aborted) return;
      candidates = read.candidates;
      status = 'ready';
    } catch (e) {
      if (mine.signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  async function add(): Promise<void> {
    if (adding || chosen.size === 0) return;
    adding = true;
    addError = null;
    const ids = [...chosen];
    try {
      onadded(ids, await addMemoryPhotos(memoryId, ids));
    } catch (e) {
      addError = apiErrorText(e);
    } finally {
      adding = false;
    }
  }

  function toggle(id: string): void {
    if (chosen.has(id)) chosen.delete(id);
    else chosen.add(id);
  }

  void load();
  onDestroy(() => ctrl.abort());
</script>

<Modal
  label="Add photos to this memory"
  onclose={adding ? undefined : onclose}
  data-testid="add-photos-dialog"
  panelClass="max-h-full w-full max-w-3xl overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
>
  <h2 class="mb-1 text-title font-semibold text-fg-1">Add photos</h2>
  <p class="mb-3 text-meta text-fg-2">
    Photos from the days of this memory that it does not hold yet.
  </p>

  {#if status === 'loading'}
    <Skeleton lines={6} />
  {:else if status === 'failed'}
    <ErrorState title="The photos did not load" {error} onretry={() => void load()} />
  {:else if candidates.length === 0}
    <p class="text-body text-fg-2" data-testid="add-photos-empty">
      Every photo from these days is already in this memory.
    </p>
  {:else}
    <ul
      class="grid grid-cols-3 gap-2 sm:grid-cols-4 md:grid-cols-5"
      data-testid="add-photos-grid"
    >
      {#each candidates as c (c.photo.image_id)}
        <li class="relative min-w-0">
          <label class="block cursor-pointer overflow-hidden rounded-card">
            <img
              src={resolveApiUrl(c.photo.thumbnail_url)}
              alt={c.photo.alt}
              loading="lazy"
              class="aspect-square w-full bg-surface-2 object-cover"
            />
            <input
              type="checkbox"
              class="absolute right-1 top-1 size-5"
              checked={chosen.has(c.photo.image_id)}
              onchange={() => toggle(c.photo.image_id)}
              aria-label="Add {c.photo.alt}"
              data-testid="add-photo-check"
              data-image-id={c.photo.image_id}
            />
          </label>
          {#if c.mark}
            <span
              class="pointer-events-none absolute bottom-1 left-1 rounded-chip bg-surface-1"
              data-testid="add-photo-mark"
            >
              <Chip tone="warn">{c.mark}</Chip>
            </span>
          {/if}
        </li>
      {/each}
    </ul>
  {/if}

  {#if addError}
    <p
      class="mt-3 text-body text-danger-text"
      role="alert"
      data-testid="add-photos-error"
    >
      {addError}
    </p>
  {/if}
  <div class="mt-4 flex flex-wrap justify-end gap-2">
    <Button class="max-md:min-h-11" variant="ghost" disabled={adding} onclick={onclose}
      >Cancel</Button
    >
    <Button
      class="max-md:min-h-11"
      variant="primary"
      icon="plus"
      loading={adding}
      disabled={chosen.size === 0}
      title={chosen.size === 0 ? 'Choose photos first' : undefined}
      onclick={() => void add()}
      data-testid="add-photos-submit"
      >{chosen.size === 0 ? 'Add photos' : `Add ${plural(chosen.size, 'photo')}`}</Button
    >
  </div>
</Modal>
