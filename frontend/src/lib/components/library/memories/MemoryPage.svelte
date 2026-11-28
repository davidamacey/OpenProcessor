<script lang="ts">
  /**
   * One memory: its slideshow plays beside what it holds; Edit slideshow opens the editor in
   * place of the chapters and the preview plays the draft. Save, Dismiss and Restore change the
   * memory's state with an Undo; Make video opens the render dialog. Times, order and titles are
   * the server's.
   */
  import { untrack } from 'svelte';
  import { resolve } from '$app/paths';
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
    getMemory,
    getTimeline,
    listMusic,
    patchMemory,
  } from '$lib/api_libraryMemories';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { toastStore } from '$stores/toast.svelte';
  import MemoryChapters from './MemoryChapters.svelte';
  import MemoryEditor from './MemoryEditor.svelte';
  import MemoryPlayer from './MemoryPlayer.svelte';
  import RenderDialog from './RenderDialog.svelte';
  import { memoryLine } from './memoryText';
  import { ACT_HELP, STATE_HELP, STATE_WORDS } from './memoryWords';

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
  let changing = $state(false);
  let ctrl = new AbortController();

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

  async function load(id: string): Promise<void> {
    ctrl.abort();
    const mine = (ctrl = new AbortController());
    status = 'loading';
    editing = false;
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
        expected_revision: memory?.revision ?? from.revision,
      });
      toastStore.success('Undone');
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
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
      {/if}
    {/snippet}
    {#snippet actions()}
      <a
        class="btn touch:min-h-11"
        href={resolve(libraryHref('/library/memories') as '/')}
      >
        All memories
      </a>
      {#if memory && status === 'ready'}
        {#if memory.state === 'suggested'}
          <Button
            class="touch:min-h-11"
            icon="check"
            loading={changing}
            onclick={() => void change('saved', `"${memory!.title}" saved`)}
            title={ACT_HELP.save}
            data-testid="memory-save"
          >
            Save memory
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
            title={ACT_HELP.dismiss}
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
          disabled={dirty}
          title={dirty ? 'Save the slideshow first' : undefined}
          onclick={() => (rendering = true)}
          data-testid="memory-render"
        >
          Make video
        </Button>
      {/if}
    {/snippet}
  </PageHeader>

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
    <div class="grid items-start gap-6 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <div class="md:sticky md:top-16">
        <MemoryPlayer
          timeline={draft}
          previewUrls={served.preview_urls}
          {aspects}
          {alts}
          {musicLabel}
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
        />
      {:else}
        <MemoryChapters {memory} />
      {/if}
    </div>
  {/if}
</PageShell>

{#if rendering && memory && draft}
  <RenderDialog
    memoryId={memory.memory_id}
    title={memory.title}
    preset={draft.preset}
    onclose={() => (rendering = false)}
  />
{/if}
