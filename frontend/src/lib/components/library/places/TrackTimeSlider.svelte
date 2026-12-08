<script lang="ts">
  /**
   * The time slider of a track: drag from the start to the end of the track and the marker on
   * the map follows, always on a point the server gave. A native range input, so the arrow
   * keys, Home, End and Page keys all work; its spoken value is the time it is on.
   */
  import { SLIDER_STEPS, formatUtc } from '$lib/library/trackTime';

  interface Props {
    from: number;
    to: number;
    /** 0 to `SLIDER_STEPS`: how far along the track. */
    value: number;
    /** The time the slider is on, in milliseconds. */
    at: number;
    disabled?: boolean;
    onchange: (value: number) => void;
  }
  let { from, to, value, at, disabled = false, onchange }: Props = $props();
</script>

<div class="flex flex-col gap-1" data-testid="track-slider">
  <label for="track-time" class="text-body font-medium text-fg-1">
    Time on the track
  </label>
  <input
    id="track-time"
    type="range"
    class="h-6 w-full cursor-pointer accent-accent touch:h-11"
    min="0"
    max={SLIDER_STEPS}
    step="1"
    {value}
    {disabled}
    aria-describedby="track-time-help"
    aria-valuetext={formatUtc(at)}
    oninput={(e) => onchange(Number(e.currentTarget.value))}
  />
  <div class="flex justify-between gap-2 text-meta text-fg-2 tabular-nums">
    <span>{formatUtc(from)}</span>
    <span>{formatUtc(to)}</span>
  </div>
  <p id="track-time-help" class="text-meta text-fg-3">
    Drag to move along the track. Times are in UTC.
  </p>
</div>
