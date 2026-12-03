<script lang="ts">
  /**
   * Choose photos to add to a memory or an album: the candidates the server lists (paged by its
   * cursor), each with the served mark that says why it is not in yet (a utility photo, one the
   * person took out). Choosing is the person's; the caller's `add` posts the ids and throws the
   * served refusal, which the dialog shows.
   */
  import { onDestroy } from 'svelte';
  import { SvelteSet } from 'svelte/reactivity';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { MemoryCandidate } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { apiErrorText } from '$lib/api_errors';
  import { plural } from '$lib/format/plural';

  interface Props {
    /** The dialog's accessible name: "Add photos to this memory". */
    label: string;
    /** One line under the heading. */
    lead: string;
    /** What it says when nothing is left to add. */
    empty: string;
    /** One page of candidates after `cursor` (null: the first); `next_cursor` null ends the list. */
    read: (
      cursor: string | null,
      signal: AbortSignal,
    ) => Promise<{ photos: MemoryCandidate[]; next_cursor: string | null }>;
    /** Adds the chosen photos; throws when the server refuses. */
    add: (imageIds: string[]) => Promise<void>;
    onclose: () => void;
  }
  let { label, lead, empty, read, add: addPhotos, onclose }: Props = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let candidates = $state.raw<MemoryCandidate[]>([]);
  let cursor = $state<string | null>(null);
  let loadingMore = $state(false);
  let adding = $state(false);
  let addError = $state<string | null>(null);
  const chosen = new SvelteSet<string>();
  let ctrl = new AbortController();
  // With nothing to choose there is nothing to add: the dialog only closes.
  const offersAdd = $derived(status === 'ready' && candidates.length > 0);

  async function load(more = false): Promise<void> {
    ctrl.abort();
    const mine = (ctrl = new AbortController());
    if (more) loadingMore = true;
    else status = 'loading';
    try {
      const got = await read(more ? cursor : null, mine.signal);
      if (mine.signal.aborted) return;
      candidates = more ? [...candidates, ...got.photos] : got.photos;
      cursor = got.next_cursor;
      status = 'ready';
    } catch (e) {
      if (mine.signal.aborted) return;
      error = e;
      status = 'failed';
    } finally {
      loadingMore = false;
    }
  }

  async function add(): Promise<void> {
    if (adding || chosen.size === 0) return;
    adding = true;
    addError = null;
    const ids = [...chosen];
    try {
      await addPhotos(ids);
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
  {label}
  onclose={adding ? undefined : onclose}
  data-testid="add-photos-dialog"
  panelClass="max-h-full w-full max-w-3xl overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
>
  <h2 class="mb-1 text-title font-semibold text-fg-1">Add photos</h2>
  <p class="mb-3 text-meta text-fg-2">
    {lead}
  </p>

  {#if status === 'loading'}
    <Skeleton lines={6} />
  {:else if status === 'failed'}
    <ErrorState title="The photos did not load" {error} onretry={() => void load()} />
  {:else if candidates.length === 0}
    <p class="text-body text-fg-2" data-testid="add-photos-empty">
      {empty}
    </p>
  {:else}
    <ul
      class="grid grid-cols-3 gap-2 sm:grid-cols-4 md:grid-cols-5"
      data-testid="add-photos-grid"
    >
      {#each candidates as c (c.image_id)}
        <li class="relative min-w-0">
          <label class="block cursor-pointer overflow-hidden rounded-card">
            <img
              src={resolveApiUrl(c.thumbnail_url)}
              alt={c.alt}
              loading="lazy"
              class="aspect-square w-full bg-surface-2 object-cover"
            />
            <input
              type="checkbox"
              class="absolute right-1 top-1 size-6 touch:size-8"
              checked={chosen.has(c.image_id)}
              onchange={() => toggle(c.image_id)}
              aria-label="Add {c.alt}"
              data-testid="add-photo-check"
              data-image-id={c.image_id}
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
    {#if cursor}
      <div class="mt-3 flex justify-center">
        <Button
          loading={loadingMore}
          onclick={() => void load(true)}
          data-testid="add-photos-more"
        >
          Show more photos
        </Button>
      </div>
    {/if}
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
    <Button class="touch:min-h-11" variant="ghost" disabled={adding} onclick={onclose}>
      {offersAdd ? 'Cancel' : 'Close'}
    </Button>
    {#if offersAdd}
      <Button
        class="touch:min-h-11"
        variant="primary"
        icon="plus"
        loading={adding}
        disabled={chosen.size === 0}
        disabledReason="Choose at least one photo first."
        onclick={() => void add()}
        data-testid="add-photos-submit"
      >
        {chosen.size === 0 ? 'Add photos' : `Add ${plural(chosen.size, 'photo')}`}
      </Button>
    {/if}
  </div>
</Modal>
