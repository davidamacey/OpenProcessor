<script lang="ts">
  /**
   * Edits a memory: its title, the order of its photos and its music. Order and music change a
   * draft of the timeline that the preview plays at once; Save writes it against the revision on
   * screen and the page shows the timeline the server answers with. Title edits are their own
   * save.
   */
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    Memory,
    MemoryPhoto,
    MemoryTimeline,
    MusicTrack,
    TimelineDocument,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getSuggestedMusic, putTimeline } from '$lib/api_libraryMemories';
  import { libraryHref } from '$lib/library/libraryUrl';
  import MemoryTitleForm from './MemoryTitleForm.svelte';
  import MusicPicker from './MusicPicker.svelte';
  import ShotOrder from './ShotOrder.svelte';
  import { moveShot, withTrack } from './timelineEdits';

  interface Props {
    memory: Memory;
    /** The timeline as the server holds it. */
    served: MemoryTimeline;
    /** The edit in progress; the preview plays it. */
    draft: TimelineDocument;
    /** The library's tracks; null while they are read or when they could not be. */
    tracks: MusicTrack[] | null;
    tracksError: unknown;
    photos: ReadonlyMap<string, MemoryPhoto>;
    ondraft: (doc: TimelineDocument) => void;
    onmemory: (memory: Memory) => void;
    onsaved: (timeline: MemoryTimeline) => void;
    onretrytracks: () => void;
    /** Opens the dialog that adds photos to the memory. */
    onaddphotos: () => void;
    onremovephoto: (imageId: string) => void;
    /** The slideshow has unsaved changes: photos cannot be added or taken out until it is saved. */
    locked: boolean;
  }
  let {
    memory,
    served,
    draft,
    tracks,
    tracksError,
    photos,
    ondraft,
    onmemory,
    onsaved,
    onretrytracks,
    onaddphotos,
    onremovephoto,
    locked,
  }: Props = $props();

  let suggestedId = $state<string | null>(null);
  let busy = $state(false);
  let error = $state<string | null>(null);

  const lockedWhy = 'Save or discard the slideshow changes first';
  const dirty = $derived(JSON.stringify(draft) !== JSON.stringify(served.timeline));

  $effect(() => {
    const ctrl = new AbortController();
    getSuggestedMusic(memory.memory_id, ctrl.signal)
      .then((s) => (suggestedId = s.track?.track_id ?? null))
      .catch(() => {
        if (!ctrl.signal.aborted) suggestedId = null;
      });
    return () => ctrl.abort();
  });

  async function save(): Promise<void> {
    if (busy || !dirty) return;
    busy = true;
    error = null;
    try {
      onsaved(
        await putTimeline(memory.memory_id, {
          timeline: draft,
          expected_revision: served.revision,
        }),
      );
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<div class="flex flex-col gap-2" data-testid="memory-editor">
  <Section title="Title and subtitle">
    <MemoryTitleForm {memory} onsaved={onmemory} />
  </Section>

  <Section
    title="Photo order"
    description="The photos play in this order. Each keeps its time slot."
  >
    {#snippet actions()}
      <Button
        size="sm"
        icon="plus"
        class="touch:min-h-11"
        disabled={locked}
        title={locked ? lockedWhy : undefined}
        onclick={onaddphotos}
        data-testid="memory-add-photos"
      >
        Add photos
      </Button>
    {/snippet}
    <ShotOrder
      timeline={draft}
      {photos}
      onmove={(from, to) => ondraft(moveShot(draft, from, to))}
      onremove={onremovephoto}
      lockedReason={locked ? lockedWhy : null}
    />
  </Section>

  <Section title="Music">
    {#if tracksError}
      <ErrorState
        title="The music did not load"
        error={tracksError}
        onretry={onretrytracks}
      />
    {:else if tracks === null}
      <Skeleton lines={4} />
    {:else if tracks.length === 0}
      <p class="text-body text-fg-2" data-testid="music-empty">
        There is no music in the library yet. Add a track on the
        <a class="underline" href={resolve(libraryHref('/library/music') as '/')}>
          Music page
        </a>.
      </p>
    {:else}
      <MusicPicker
        {tracks}
        {suggestedId}
        value={draft.music?.track_id ?? null}
        onchange={(id) => ondraft(withTrack(draft, id))}
      />
    {/if}
  </Section>

  {#if error}
    <p class="text-body text-danger-text" role="alert" data-testid="slideshow-error">
      {error}
    </p>
  {/if}
  <div
    class="sticky bottom-0 z-10 flex flex-wrap items-center gap-2 rounded-card border border-line bg-surface-1/95 px-4 py-3 backdrop-blur"
    data-testid="slideshow-bar"
  >
    <span class="grow text-meta text-fg-2" role="status" data-testid="slideshow-status">
      {dirty
        ? 'The photo order or the music changed. Save writes both.'
        : 'No changes to the photo order or the music.'}
    </span>
    <Button
      class="touch:min-h-11"
      variant="ghost"
      disabled={!dirty || busy}
      onclick={() => ondraft(served.timeline)}
      data-testid="slideshow-discard"
    >
      Discard changes
    </Button>
    <Button
      class="touch:min-h-11"
      variant="primary"
      loading={busy}
      disabled={!dirty}
      disabledReason="Change the photo order or the music first."
      onclick={() => void save()}
      data-testid="slideshow-save"
    >
      Save slideshow
    </Button>
  </div>
</div>
