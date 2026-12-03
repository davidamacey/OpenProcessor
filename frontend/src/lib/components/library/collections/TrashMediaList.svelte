<script lang="ts">
  /**
   * The GPS tracks in the trash, one row each with the days it has left. A row is selected to be
   * restored; nothing here opens a trashed track (its page answers 404 until it is restored). A
   * video is a library item: it waits in the photo trash.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { TrashTrackTile } from '$contracts/ts/libraryWire';
  import { plural } from '$lib/format/plural';
  import { formatUtc } from '$lib/library/trackTime';

  interface Props {
    rows: TrashTrackTile[];
    selected: ReadonlySet<string>;
    ontoggle: (id: string) => void;
  }
  let { rows, selected, ontoggle }: Props = $props();

  const detail = (r: TrashTrackTile): string => {
    const when = r.start_utc ? formatUtc(Date.parse(r.start_utc)) : 'No recorded time';
    return `${when}, ${plural(r.n_points, 'point')}`;
  };
</script>

<ul class="flex flex-col gap-2" data-testid="trash-media-list">
  {#each rows as r (r.track_id)}
    {@const on = selected.has(r.track_id)}
    <li>
      <button
        type="button"
        class="flex w-full items-center gap-3 rounded-card border border-line bg-surface-1 px-3 py-2 text-left hover:bg-surface-2 touch:min-h-11 {on
          ? 'border-accent'
          : ''}"
        aria-pressed={on}
        data-testid="trash-media-row"
        data-media-id={r.track_id}
        onclick={() => ontoggle(r.track_id)}
      >
        <span class={on ? 'text-accent-text' : 'text-fg-2'} aria-hidden="true">
          <Icon name={on ? 'circle-check' : 'circle'} size={20} />
        </span>
        <Icon name="track" size={18} />
        <span class="min-w-0 flex-1">
          <span class="block truncate text-body text-fg-1">{r.file_name}</span>
          <span class="block text-meta break-words text-fg-2">{detail(r)}</span>
        </span>
        <span class="shrink-0 text-meta text-fg-2 tabular-nums" data-testid="days-left">
          {plural(r.days_left, 'day')} left
        </span>
      </button>
    </li>
  {/each}
</ul>
