<script lang="ts">
  /**
   * Add the selected photos to an album: pick one of your albums (the list is the library's own, paged by the
   * served cursor and filtered by the server as you type) or make a new one by its name. The photos are added at
   * the end of the album, a photo already in it is left alone, and the toast offers Undo. Favorites is not
   * offered: it is not an album you fill by hand.
   */
  import { onMount } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PagedCombobox from '$components/ui/PagedCombobox.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { LibrarySelection } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { addToAlbum, createAlbum, listAlbums } from '$lib/api_libraryCollections';
  import { plural } from '$lib/format/plural';
  import { runAct } from '$lib/library/libraryActs';

  interface Props {
    /** The selection, as the grid holds it: single photos and chosen months. */
    parts: LibrarySelection[];
    onclose: () => void;
  }
  let { parts, onclose }: Props = $props();

  interface Choice {
    id: string;
    text: string;
    title: string;
  }
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let choices = $state.raw<Choice[]>([]);
  let cursor = $state<string | null>(null);
  let paging = $state(false);
  let pageError = $state<unknown>(null);
  let words = $state('');
  let chosen = $state<string | null>(null);
  let making = $state(false);
  let newName = $state('');
  let busy = $state(false);
  let refused = $state<string | null>(null);
  let ctrl = new AbortController();

  const asChoice = (a: {
    album_id: string;
    title: string;
    member_count: number;
  }): Choice => ({
    id: a.album_id,
    title: a.title,
    text: `${a.title} (${plural(a.member_count, 'photo')})`,
  });

  async function read(after: string | null): Promise<void> {
    const mine = ctrl;
    const page = await listAlbums(after, mine.signal, words);
    if (mine.signal.aborted) return;
    const manual = page.albums.filter((a) => a.kind === 'manual').map(asChoice);
    choices = after ? [...choices, ...manual] : manual;
    cursor = page.next_cursor;
  }

  async function load(): Promise<void> {
    status = 'loading';
    try {
      await read(null);
      if (ctrl.signal.aborted) return;
      status = 'ready';
      if (choices.length === 0 && words === '') making = true;
    } catch (e) {
      if (ctrl.signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  async function search(typed: string): Promise<void> {
    ctrl.abort();
    ctrl = new AbortController();
    const mine = ctrl;
    words = typed;
    paging = true;
    pageError = null;
    try {
      await read(null);
    } catch (e) {
      if (!mine.signal.aborted) pageError = e;
    } finally {
      if (!mine.signal.aborted) paging = false;
    }
  }

  async function more(): Promise<void> {
    if (cursor === null || paging) return;
    paging = true;
    pageError = null;
    try {
      await read(cursor);
    } catch (e) {
      if (!ctrl.signal.aborted) pageError = e;
    } finally {
      paging = false;
    }
  }

  onMount(() => {
    void load();
    return () => ctrl.abort();
  });

  const ready = $derived(making ? newName.trim() !== '' : chosen !== null);

  async function add(): Promise<void> {
    if (busy || !ready) return;
    busy = true;
    refused = null;
    try {
      let target = choices.find((c) => c.id === chosen) ?? null;
      if (making) {
        const made = await createAlbum({
          title: newName.trim(),
          description: null,
          sort: 'position',
        });
        // Kept as the choice, so a failed add that is tried again adds to this album and makes no second one.
        target = asChoice(made);
        choices = [target, ...choices];
        chosen = target.id;
        making = false;
      }
      if (target === null) return;
      const album = target;
      const ok = await runAct(
        {
          write: (selection) => addToAlbum(album.id, { selection, dry_run: false }),
          done: (n) => `${n} added to ${album.title}`,
        },
        parts,
        () => {},
      );
      if (ok) onclose();
    } catch (e) {
      refused = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<Modal
  label="Add to album"
  onclose={busy ? undefined : onclose}
  panelClass="max-h-[90vh] w-full max-w-md overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
  data-testid="add-to-album-dialog"
>
  <h2 class="text-title font-semibold text-fg-1">Add to album</h2>
  <p class="mt-1 mb-4 text-meta text-fg-2">
    The photos you chose go to the end of the album. Your library is not changed.
  </p>

  {#if status === 'loading'}
    <Skeleton lines={2} />
  {:else if status === 'failed'}
    <ErrorState title="Your albums did not load" {error} onretry={() => void load()} />
  {:else}
    <div class="flex flex-col gap-3">
      {#if making}
        <label class="block text-body">
          <span class="mb-1 block text-meta text-fg-2">Name of the new album</span>
          <input
            class="input w-full touch:min-h-11"
            type="text"
            maxlength="200"
            autocomplete="off"
            bind:value={newName}
            data-testid="add-album-new-name"
            onkeydown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                void add();
              }
            }}
          />
        </label>
        {#if choices.length > 0}
          <div>
            <Button
              size="sm"
              variant="ghost"
              data-testid="add-album-existing"
              onclick={() => (making = false)}
            >
              Choose an album I have
            </Button>
          </div>
        {/if}
      {:else}
        <PagedCombobox
          label="Album"
          options={choices}
          value={chosen}
          noneLabel="Choose an album"
          noun="albums"
          hasMore={cursor !== null}
          loading={paging}
          error={pageError}
          onmore={more}
          onquery={(typed) => void search(typed)}
          onchange={(id) => (chosen = id)}
          testid="add-album-choice"
        />
        <div>
          <Button
            size="sm"
            variant="ghost"
            icon="plus"
            data-testid="add-album-new"
            onclick={() => (making = true)}
          >
            New album
          </Button>
        </div>
      {/if}
      {#if refused}
        <p class="text-meta text-danger-text" role="alert" data-testid="add-album-error">
          {refused}
        </p>
      {/if}
    </div>
    <div class="mt-4 flex justify-end gap-2">
      <Button class="touch:min-h-11" disabled={busy} onclick={onclose}>Cancel</Button>
      <Button
        class="touch:min-h-11"
        variant="primary"
        loading={busy}
        disabled={!ready}
        title={ready
          ? undefined
          : making
            ? 'Name the new album first'
            : 'Choose an album first'}
        data-testid="add-album-apply"
        onclick={() => void add()}
      >
        {making ? 'Make album and add' : 'Add to album'}
      </Button>
    </div>
  {/if}
</Modal>
