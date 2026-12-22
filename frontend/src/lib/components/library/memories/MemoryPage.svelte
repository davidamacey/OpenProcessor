<script lang="ts">
  /**
   * One memory: its slideshow plays beside what it holds; Edit slideshow opens the editor in
   * place of the chapters and the preview plays the draft. Save, Dismiss and Restore change the
   * memory's state with an Undo; Make video opens the render dialog. A memory still collecting
   * photos can be finished now; a saved one that has new photos is refreshed on request, as a
   * job. Make video is off, with the served sentence, where slideshow videos are not installed.
   * The person's note, the facts, why it was made and what it is about, the reason it is shown
   * today, titles, times and order are the server's.
   */
  import { untrack } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    Memory,
    MemoryPhoto,
    MemoryTimeline,
    MusicTrack,
    TimelineDocument,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    addMemoryPhotos,
    finishMemory,
    getMemory,
    getTimeline,
    listMemoryRenders,
    listMusic,
    patchMemory,
    refreshMemory,
    removeMemoryPhotos,
  } from '$lib/api_libraryMemories';
  import { plural } from '$lib/format/plural';
  import { followJob } from '$lib/jobs/followJob';
  import { capabilitiesStore } from '$stores/capabilities.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import NoteBox from '$components/library/notes/NoteBox.svelte';
  import MemoryAddPhotos from './MemoryAddPhotos.svelte';
  import MemoryChapters from './MemoryChapters.svelte';
  import MemoryEditor from './MemoryEditor.svelte';
  import MemoryFacts from './MemoryFacts.svelte';
  import MemoryPlayer from './MemoryPlayer.svelte';
  import TitleSuggestion from './TitleSuggestion.svelte';
  import {
    MAKE_PRINT_LABEL,
    openPrintCreate,
    printSource,
  } from '$components/library/prints/openPrintCreate';
  import RenderDialog from './RenderDialog.svelte';
  import { memoryLine } from './memoryText';
  import {
    ACT_HELP,
    STAGE_DRAFT,
    STAGE_WORDS,
    STATE_HELP,
    STATE_WORDS,
  } from './memoryWords';
  import { backTo } from '$lib/projectPaths';

  interface Props {
    memoryId: string;
  }
  let { memoryId }: Props = $props();

  const UNDO_TTL_MS = 8000;
  let status = $state<'loading' | 'failed' | 'ready'>('loading');
  let error = $state<unknown>(null);
  let memory = $state.raw<Memory | null>(null);
  let served = $state.raw<MemoryTimeline | null>(null);
  let draft = $state.raw<TimelineDocument | null>(null);
  let tracks = $state.raw<MusicTrack[] | null>(null);
  let tracksError = $state<unknown>(null);
  let editing = $state(false);
  let rendering = $state(false);
  let filmMade = $state(false);
  let changing = $state(false);
  let finishing = $state(false);
  let refreshing = $state(false);
  let addingPhotos = $state(false);
  let ctrl = new AbortController();
  const renderOff = $derived(capabilitiesStore.whyOff('slideshow_render'));
  void capabilitiesStore.ensure();

  const photos = $derived(
    new Map<string, MemoryPhoto>(
      (memory?.chapters ?? []).flatMap((c) => c.photos).map((p) => [p.image_id, p]),
    ),
  );
  const aspects = $derived(new Map([...photos].map(([id, p]) => [id, p.aspect])));
  const alts = $derived(new Map([...photos].map(([id, p]) => [id, p.alt])));
  const dirty = $derived(
    served !== null &&
      draft !== null &&
      JSON.stringify(draft) !== JSON.stringify(served.timeline),
  );
  const musicLabel = $derived.by(() => {
    const id = draft?.music?.track_id;
    if (!id) return null;
    const track = tracks?.find((t) => t.track_id === id);
    return track ? `${track.title}, ${track.artist}` : 'chosen track';
  });

  async function loadTracks(signal?: AbortSignal): Promise<void> {
    tracksError = null;
    try {
      tracks = (await listMusic(signal)).tracks;
    } catch (e) {
      if (!signal?.aborted) tracksError = e;
    }
  }

  /** Whether the server holds a finished video. A failed read leaves Make video, whose dialog
   *  reads the videos again and says why it could not. */
  async function loadFilm(id: string, signal: AbortSignal): Promise<void> {
    try {
      const { renders } = await listMemoryRenders(id, signal);
      if (!signal.aborted) filmMade = renders.some((r) => r.status === 'done');
    } catch {
      if (!signal.aborted) filmMade = false;
    }
  }

  function closeRender(): void {
    rendering = false;
    void loadFilm(memoryId, ctrl.signal);
  }

  /** Reads the memory and its slideshow. `quiet` keeps the page and the editor as they are
   *  (a refresh, a photo added or taken out) instead of starting again from the skeleton. */
  async function load(id: string, quiet = false): Promise<void> {
    ctrl.abort();
    const mine = (ctrl = new AbortController());
    if (!quiet) {
      status = 'loading';
      editing = false;
      filmMade = false;
    }
    try {
      const [m, t] = await Promise.all([
        getMemory(id, mine.signal),
        getTimeline(id, mine.signal),
      ]);
      if (mine.signal.aborted) return;
      memory = m;
      served = t;
      draft = t.timeline;
      status = 'ready';
      void loadTracks(mine.signal);
      void loadFilm(id, mine.signal);
    } catch (e) {
      if (mine.signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  $effect(() => {
    const id = memoryId;
    untrack(() => void load(id));
    return () => ctrl.abort();
  });

  /** Moves the memory to `next`; an Undo puts the state back against the new revision. */
  async function change(next: string, said: string): Promise<void> {
    const before = memory;
    if (!before || changing) return;
    changing = true;
    try {
      const done = await patchMemory(before.memory_id, {
        title: null,
        subtitle: null,
        state: next,
        note: null,
        expected_revision: before.revision,
      });
      memory = done;
      toastStore.push({
        kind: 'success',
        text: said,
        ttl_ms: UNDO_TTL_MS,
        action: { label: 'Undo', run: () => void undo(before.state, done) },
      });
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      changing = false;
    }
  }

  async function undo(previous: string, from: Memory): Promise<void> {
    try {
      memory = await patchMemory(from.memory_id, {
        title: null,
        subtitle: null,
        state: previous,
        note: null,
        expected_revision: memory?.revision ?? from.revision,
      });
      toastStore.success('Undone');
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
  }

  async function finish(): Promise<void> {
    if (!memory || finishing) return;
    finishing = true;
    try {
      memory = await finishMemory(memory.memory_id);
      toastStore.success(`"${memory.title}" finished`);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      finishing = false;
    }
  }

  /** Starts the job that takes the new photos in and keeps the button busy until it ends. */
  async function refresh(): Promise<void> {
    if (!memory || refreshing) return;
    const id = memory.memory_id;
    refreshing = true;
    try {
      const job = await refreshMemory(id);
      const ended = await followJob(job.id, { signal: ctrl.signal });
      if (ended.status !== 'completed')
        throw new Error(ended.error_message ?? 'The refresh did not finish');
      await load(id, true);
      toastStore.success(`"${memory?.title ?? ''}" refreshed`);
    } catch (e) {
      if ((e as Error)?.name !== 'AbortError') toastStore.error(apiErrorText(e));
    } finally {
      refreshing = false;
    }
  }

  async function saveNote(text: string): Promise<boolean> {
    const before = memory;
    if (!before) return false;
    memory = await patchMemory(before.memory_id, {
      title: null,
      subtitle: null,
      state: null,
      note: text,
      expected_revision: before.revision,
    });
    return true;
  }

  /** Photos were added or taken out: read the slideshow again and offer the opposite call. */
  async function reshaped(said: string, opposite: () => Promise<unknown>): Promise<void> {
    await load(memoryId, true);
    toastStore.push({
      kind: 'success',
      text: said,
      ttl_ms: UNDO_TTL_MS,
      action: {
        label: 'Undo',
        run: () =>
          void opposite()
            .then(() => load(memoryId, true))
            .then(() => toastStore.success('Undone'))
            .catch((e: unknown) => toastStore.error(apiErrorText(e))),
      },
    });
  }

  async function removePhoto(imageId: string): Promise<void> {
    try {
      await removeMemoryPhotos(memoryId, [imageId]);
      await reshaped('1 photo taken out of the memory', () =>
        addMemoryPhotos(memoryId, [imageId]),
      );
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
  }

  function photosAdded(ids: string[]): void {
    addingPhotos = false;
    void reshaped(`${plural(ids.length, 'photo')} added to the memory`, () =>
      removeMemoryPhotos(memoryId, ids),
    );
  }

  function onsaved(t: MemoryTimeline): void {
    served = t;
    draft = t.timeline;
    toastStore.success('Slideshow saved');
  }
</script>

<PageShell width="full" data-testid="memory-page">
  <PageHeader
    title={memory?.title ?? 'Memory'}
    back={backTo('/library/memories')}
    titleLoading={status === 'loading'}
    description={memory ? memoryLine(memory) : undefined}
    describing={status === 'loading'}
  >
    {#snippet meta()}
      {#if memory}
        <Chip
          tone={memory.state === 'saved' ? 'success' : 'neutral'}
          title={STATE_HELP[memory.state]}
        >
          {STATE_WORDS[memory.state] ?? memory.state}
        </Chip>
        {#if memory.stage === STAGE_DRAFT}
          <Chip tone="info">{STAGE_WORDS[STAGE_DRAFT]}</Chip>
        {/if}
      {/if}
    {/snippet}
    {#snippet actions()}
      {#if memory && status === 'ready'}
        {#if memory.stage === STAGE_DRAFT}
          <Button
            class="touch:min-h-11"
            icon="circle-check"
            title={ACT_HELP.finish}
            loading={finishing}
            onclick={() => void finish()}
            data-testid="memory-finish"
          >
            Finish now
          </Button>
        {/if}
        {#if memory.n_new_photos > 0 && memory.state === 'saved'}
          <Button
            class="touch:min-h-11"
            icon="refresh-cw"
            loading={refreshing}
            onclick={() => void refresh()}
            data-testid="memory-refresh"
          >
            Refresh with {plural(memory.n_new_photos, 'new photo')}
          </Button>
        {/if}
        {#if memory.state === 'suggested'}
          <Button
            class="touch:min-h-11"
            icon="check"
            loading={changing}
            onclick={() => void change('saved', `"${memory!.title}" saved`)}
            title={ACT_HELP.save}
            data-testid="memory-save"
          >
            Keep this memory
          </Button>
        {/if}
        {#if memory.state === 'dismissed'}
          <Button
            class="touch:min-h-11"
            icon="rotate-ccw"
            loading={changing}
            onclick={() => void change('suggested', `"${memory!.title}" restored`)}
            data-testid="memory-restore"
          >
            Restore
          </Button>
        {:else}
          <Button
            class="touch:min-h-11"
            variant="ghost"
            icon="x"
            loading={changing}
            onclick={() => void change('dismissed', `"${memory!.title}" dismissed`)}
            title={memory.state === 'saved' ? ACT_HELP.dismissSaved : ACT_HELP.dismiss}
            data-testid="memory-dismiss"
          >
            Dismiss
          </Button>
        {/if}
        <Button
          class="touch:min-h-11"
          icon="pencil"
          onclick={() => (editing = !editing)}
          aria-pressed={editing}
          data-testid="memory-edit"
        >
          {editing ? 'Done editing' : 'Edit slideshow'}
        </Button>
        <Button
          class="touch:min-h-11"
          variant={editing ? 'secondary' : 'primary'}
          icon="video"
          disabled={dirty || (renderOff !== null && !filmMade)}
          title={(filmMade ? null : renderOff) ??
            (dirty ? 'Save the slideshow first' : undefined)}
          onclick={() => (rendering = true)}
          data-testid="memory-render"
        >
          {filmMade ? 'Watch video' : 'Make video'}
        </Button>
        <Button
          class="touch:min-h-11"
          icon="prints"
          onclick={() =>
            openPrintCreate(printSource({ memory_id: memory!.memory_id }), memory!.title)}
          data-testid="memory-print"
        >
          {MAKE_PRINT_LABEL}
        </Button>
      {/if}
    {/snippet}
  </PageHeader>

  {#if renderOff && status === 'ready'}
    <p class="mb-3 text-meta text-fg-2" data-testid="memory-render-off">{renderOff}</p>
  {/if}

  {#if memory && status === 'ready'}
    <div class="mb-3 empty:hidden">
      <TitleSuggestion {memory} onmemory={(m) => (memory = m)} />
    </div>
  {/if}

  {#if memory?.surfaced && status === 'ready'}
    <p class="mb-3 text-meta text-fg-2" data-testid="memory-surfaced">
      {memory.surfaced.label}: {memory.surfaced.value}
    </p>
  {/if}

  {#if status === 'loading'}
    <div
      class="grid gap-4 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]"
      data-testid="memory-loading"
    >
      <Skeleton block class="aspect-video" />
      <Skeleton lines={8} />
    </div>
  {:else if status === 'failed'}
    <ErrorState
      title="This memory did not load"
      {error}
      onretry={() => void load(memoryId)}
    />
  {:else if memory && served && draft}
    <!-- The editor's rows need about 400 px (a number, a thumbnail, a caption and three buttons),
         which the narrower column has only from xl up; until then the editor sits under the preview. -->
    <div
      class="grid items-start gap-6 {editing
        ? 'xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]'
        : 'md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]'}"
    >
      <div class={editing ? 'xl:sticky xl:top-16' : 'md:sticky md:top-16'}>
        <MemoryPlayer
          timeline={draft}
          previewUrls={served.preview_urls}
          {aspects}
          {alts}
          covers={photos}
          {musicLabel}
          onchoosemusic={() => (editing = true)}
        />
      </div>
      {#if editing}
        <MemoryEditor
          {memory}
          {served}
          {draft}
          {tracks}
          {tracksError}
          {photos}
          ondraft={(d) => (draft = d)}
          onmemory={(m) => (memory = m)}
          {onsaved}
          onretrytracks={() => void loadTracks()}
          onaddphotos={() => (addingPhotos = true)}
          onremovephoto={(imageId) => void removePhoto(imageId)}
          locked={dirty}
        />
      {:else}
        <div class="flex flex-col gap-2">
          <MemoryFacts facts={memory.facts} />
          <NoteBox
            value={memory.note ?? ''}
            label="Your note"
            help="Only you see this. It is found when you search for its words."
            onsave={saveNote}
          />
          <MemoryChapters {memory} />
        </div>
      {/if}
    </div>
  {/if}
</PageShell>

{#if addingPhotos && memory}
  <MemoryAddPhotos
    memoryId={memory.memory_id}
    onclose={() => (addingPhotos = false)}
    onadded={photosAdded}
  />
{/if}

{#if rendering && memory && draft}
  <RenderDialog
    memoryId={memory.memory_id}
    title={memory.title}
    preset={draft.preset}
    onclose={closeRender}
  />
{/if}
