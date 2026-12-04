<script lang="ts">
  /**
   * The music of the library: every track with its mood, length, licence and whether its beats
   * have been found, Add a track, and Delete after asking once. The order and the facts are the
   * server's; the starter tracks and a person's own are in one list.
   */
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { MusicTrack } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { deleteMusic, listMusic } from '$lib/api_libraryMemories';
  import { formatDuration } from '$lib/format/duration';
  import { toastStore } from '$stores/toast.svelte';
  import { moodWord } from './memoryWords';
  import MusicUploadDialog from './MusicUploadDialog.svelte';
  import TrackPreview from './TrackPreview.svelte';

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let tracks = $state.raw<MusicTrack[]>([]);
  let adding = $state(false);
  let deleting = $state<MusicTrack | null>(null);
  let busy = $state(false);

  const COLUMNS: Column<MusicTrack>[] = [
    {
      id: 'title',
      label: 'Track',
      value: (t) => t.title.toLowerCase(),
      full: (t) => t.title,
    },
    {
      id: 'artist',
      label: 'Artist',
      value: (t) => t.artist.toLowerCase(),
      full: (t) => t.artist,
    },
    { id: 'mood', label: 'Mood', value: (t) => t.mood ?? '' },
    { id: 'length', label: 'Length', value: (t) => t.duration_s, numeric: true },
    { id: 'licence', label: 'Licence', value: (t) => t.licence.toLowerCase() },
    { id: 'beats', label: 'Beats', value: (t) => t.bpm ?? 0, numeric: true },
    { id: 'actions', label: 'Actions', acts: true },
  ];

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      tracks = (await listMusic(signal)).tracks;
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  $effect(() => {
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  async function remove(): Promise<void> {
    const track = deleting;
    if (!track || busy) return;
    busy = true;
    try {
      await deleteMusic(track.track_id);
      tracks = tracks.filter((t) => t.track_id !== track.track_id);
      toastStore.success(`"${track.title}" deleted`);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
      deleting = null;
    }
  }
</script>

<PageShell width="full" data-testid="music-page">
  <PageHeader
    title="Music"
    description="Tracks your memories can use. Each memory suggests the track whose mood fits it."
  >
    {#snippet actions()}
      {#if status === 'ready' && tracks.length > 0}
        <Button
          class="touch:min-h-11"
          variant="primary"
          icon="plus"
          onclick={() => (adding = true)}
          data-testid="add-track"
        >
          Add a track
        </Button>
      {/if}
    {/snippet}
  </PageHeader>

  {#if status === 'loading'}
    <div data-testid="music-loading"><Skeleton lines={6} /></div>
  {:else if status === 'failed'}
    <ErrorState title="The music did not load" {error} onretry={() => void load()} />
  {:else if tracks.length === 0}
    <EmptyState
      icon="music"
      title="No music yet"
      description="Add a track you have the right to use. Memories suggest the one whose mood fits."
    >
      {#snippet action()}
        <Button
          class="touch:min-h-11"
          variant="primary"
          icon="plus"
          onclick={() => (adding = true)}
          data-testid="add-track"
        >
          Add a track
        </Button>
      {/snippet}
    </EmptyState>
  {:else}
    <DataTable
      label="Music tracks"
      columns={COLUMNS}
      rows={tracks}
      rowKey={(t) => t.track_id}
      initialSort={{ column: 'title', dir: 'asc' }}
    >
      {#snippet cell(t, col)}
        {#if col.id === 'title'}
          <span class="text-fg-1" data-testid="track-title">{t.title}</span>
        {:else if col.id === 'artist'}
          {t.artist}
        {:else if col.id === 'mood'}
          {moodWord(t.mood)}
        {:else if col.id === 'length'}
          {formatDuration(t.duration_s)}
        {:else if col.id === 'licence'}
          {t.licence}
        {:else if col.id === 'beats'}
          {t.analysed && t.bpm !== null ? `${Math.round(t.bpm)} BPM` : 'Not analysed yet'}
        {:else}
          <div class="flex items-center gap-6" data-testid="track-acts">
            <TrackPreview trackId={t.track_id} title={t.title} />
            <Button
              size="sm"
              variant="ghost"
              icon="trash"
              aria-label="Delete {t.title}"
              title="Delete {t.title}"
              class="touch:min-h-11 touch:min-w-11"
              onclick={() => (deleting = t)}
              data-testid="delete-track"
            />
          </div>
        {/if}
      {/snippet}
    </DataTable>
  {/if}
</PageShell>

{#if adding}
  <MusicUploadDialog
    onclose={() => (adding = false)}
    onadded={(track) => {
      adding = false;
      tracks = [...tracks, track];
      toastStore.success(`"${track.title}" added`);
    }}
  />
{/if}
{#if deleting}
  <ConfirmDialog
    title="Delete this track?"
    confirmLabel="Delete track"
    danger
    {busy}
    onconfirm={() => void remove()}
    oncancel={() => (deleting = null)}
  >
    <p class="text-body text-fg-1">
      "{deleting.title}" is removed from the library. Memories that used it play without
      music until you choose another track.
    </p>
  </ConfirmDialog>
{/if}
