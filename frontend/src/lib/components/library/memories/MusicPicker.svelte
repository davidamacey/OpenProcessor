<script lang="ts">
  /**
   * The tracks of the library as one choice for a memory: no music, or one track. The track the
   * server would pick comes first and says so.
   */
  import type { MusicTrack } from '$contracts/ts/libraryWire';
  import { formatDuration } from '$lib/format/duration';
  import { moodWord } from './memoryWords';
  import TrackPreview from './TrackPreview.svelte';

  interface Props {
    tracks: MusicTrack[];
    /** The server's pick for this memory, or null. */
    suggestedId: string | null;
    /** The chosen track, or null for no music. */
    value: string | null;
    onchange: (trackId: string | null) => void;
  }
  let { tracks, suggestedId, value, onchange }: Props = $props();

  const ordered = $derived([
    ...tracks.filter((t) => t.track_id === suggestedId),
    ...tracks.filter((t) => t.track_id !== suggestedId),
  ]);
  const name = $props.id();
</script>

<fieldset class="flex flex-col gap-1" data-testid="music-picker">
  <legend class="sr-only">Music</legend>
  <label
    class="flex min-h-9 items-center gap-2 rounded-control px-2 hover:bg-surface-2 touch:min-h-11"
  >
    <input
      type="radio"
      {name}
      checked={value === null}
      onchange={() => onchange(null)}
      data-testid="music-none"
    />
    <span class="text-body text-fg-1">No music</span>
  </label>
  {#each ordered as t (t.track_id)}
    <div class="flex items-center gap-1">
      <label
        class="flex min-h-9 min-w-0 flex-1 items-center gap-2 rounded-control px-2 hover:bg-surface-2 touch:min-h-11"
      >
        <input
          type="radio"
          {name}
          checked={value === t.track_id}
          onchange={() => onchange(t.track_id)}
          data-testid="music-choice"
          data-track-id={t.track_id}
        />
        <span class="min-w-0 flex-1">
          <span class="block truncate text-body text-fg-1" title="{t.title}, {t.artist}">
            {t.title}, {t.artist}
          </span>
          <span class="block text-meta text-fg-2 tabular-nums">
            {t.mood ? moodWord(t.mood) : 'No mood'}, {formatDuration(
              t.duration_s,
            )}{t.track_id === suggestedId ? ', suggested for this memory' : ''}
          </span>
        </span>
      </label>
      <TrackPreview trackId={t.track_id} title={t.title} />
    </div>
  {/each}
</fieldset>
