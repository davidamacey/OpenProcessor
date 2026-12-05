<script lang="ts">
  /**
   * Where a new document's photos come from when the person has not chosen yet: one of their
   * memories, one of their albums, or a stretch of dates. The lists are the library's own, paged
   * by the served cursor as the picker scrolls and filtered by the server as the person types
   * (`q`); the document is made from what the server finds for the choice.
   */
  import { untrack } from 'svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PagedCombobox from '$components/ui/PagedCombobox.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { listAlbums } from '$lib/api_libraryCollections';
  import { listMemories } from '$lib/api_libraryMemories';
  import { formatDayRange } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import type { PrintCreateForm, SourceMode } from './printCreateForm.svelte';

  interface Props {
    form: PrintCreateForm;
  }
  let { form }: Props = $props();

  interface Choice {
    id: string;
    text: string;
  }
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let choices = $state.raw<Choice[]>([]);
  let cursor = $state<string | null>(null);
  let paging = $state(false);
  let pageError = $state<unknown>(null);
  let ctrl = new AbortController();
  /** The words the list is filtered by now. */
  let words = $state('');

  async function read(mode: SourceMode, after: string | null): Promise<void> {
    const typed = words;
    const mine = ctrl;
    if (mode === 'album') {
      const page = await listAlbums(after, mine.signal, typed);
      if (mine.signal.aborted) return;
      choices = [
        ...(after ? choices : []),
        ...page.albums.map((a) => ({
          id: a.album_id,
          text: `${a.title} (${plural(a.member_count, 'photo')})`,
        })),
      ];
      cursor = page.next_cursor;
    } else {
      const page = await listMemories(
        {
          state: null,
          kind: null,
          stage: null,
          cursor: after,
          mark_seen: false,
          q: typed,
        },
        mine.signal,
      );
      if (mine.signal.aborted) return;
      choices = [
        ...(after ? choices : []),
        ...page.memories.map((m) => ({
          id: m.memory_id,
          text: `${m.title}, ${formatDayRange(m.period_start, m.period_end)} (${plural(m.photo_count, 'photo')})`,
        })),
      ];
      cursor = page.next_cursor;
    }
  }

  async function load(mode: SourceMode): Promise<void> {
    ctrl.abort();
    ctrl = new AbortController();
    const mine = ctrl;
    if (mode === 'range') {
      status = 'ready';
      return;
    }
    status = 'loading';
    words = '';
    choices = [];
    cursor = null;
    pageError = null;
    try {
      await read(mode, null);
      if (!mine.signal.aborted) status = 'ready';
    } catch (e) {
      if (mine.signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  /** The person typed: read the first page of what matches, keeping the box where it is. */
  async function search(typed: string): Promise<void> {
    if (form.sourceMode === 'range') return;
    ctrl.abort();
    ctrl = new AbortController();
    const mine = ctrl;
    words = typed;
    cursor = null;
    pageError = null;
    paging = true;
    try {
      await read(form.sourceMode, null);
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
      await read(form.sourceMode, cursor);
    } catch (e) {
      if (!ctrl.signal.aborted) pageError = e;
    } finally {
      paging = false;
    }
  }

  $effect(() => {
    const mode = form.sourceMode;
    untrack(() => void load(mode));
    return () => ctrl.abort();
  });

  const chosen = $derived(form.sourceMode === 'album' ? form.albumId : form.memoryId);
  function choose(value: string | null): void {
    if (form.sourceMode === 'album') form.albumId = value;
    else form.memoryId = value;
  }
</script>

<div class="flex flex-col gap-2" data-testid="print-source">
  <Segmented
    label="Make it from"
    showLabel
    value={form.sourceMode}
    options={[
      { value: 'memory', label: 'A memory' },
      { value: 'album', label: 'An album' },
      { value: 'range', label: 'A range of dates' },
    ]}
    onchange={(value) => (form.sourceMode = value as SourceMode)}
  />

  {#if form.sourceMode === 'range'}
    <div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">First day</span>
        <input
          class="input w-full touch:min-h-11"
          type="date"
          bind:value={form.rangeStart}
          data-testid="print-range-start"
        />
      </label>
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Last day</span>
        <input
          class="input w-full touch:min-h-11"
          type="date"
          bind:value={form.rangeEnd}
          data-testid="print-range-end"
        />
      </label>
    </div>
    <p class="text-caption text-fg-3">
      The best photos taken between these days are chosen for you.
    </p>
  {:else if status === 'loading'}
    <Skeleton lines={2} />
  {:else if status === 'failed'}
    <ErrorState
      title={form.sourceMode === 'album'
        ? 'Your albums did not load'
        : 'Your memories did not load'}
      {error}
      onretry={() => void load(form.sourceMode)}
    />
  {:else if choices.length === 0 && words === ''}
    <p class="text-body text-fg-2" data-testid="print-source-empty">
      {form.sourceMode === 'album'
        ? 'You have no albums yet. Make one from Albums, or choose another source.'
        : 'You have no memories yet. Choose another source.'}
    </p>
  {:else}
    <PagedCombobox
      label={form.sourceMode === 'album' ? 'Album' : 'Memory'}
      options={choices}
      value={chosen}
      noneLabel={form.sourceMode === 'album' ? 'Choose an album' : 'Choose a memory'}
      noun={form.sourceMode === 'album' ? 'albums' : 'memories'}
      hasMore={cursor !== null}
      loading={paging}
      error={pageError}
      onmore={more}
      onquery={(typed) => void search(typed)}
      onchange={choose}
      testid="print-source-choice"
    />
  {/if}
</div>
