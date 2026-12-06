<script lang="ts">
  /**
   * The served time and reason of the moment a video was found at, laid over the foot of its tile
   * (the first word is the clock, `0:42`). Every grid that shows the still of a moment wears it.
   */
  import type { VideoMoment } from '$contracts/ts/libraryWire';

  interface Props {
    moment: VideoMoment;
  }
  let { moment }: Props = $props();
</script>

<span
  class="pointer-events-none absolute inset-x-1 bottom-7 truncate rounded-chip bg-black/60 px-1.5 py-0.5 text-meta text-white"
  data-testid="tile-moment"
>
  <span class="tabular-nums">{moment.time_words}</span>
  {moment.why_words}
</span>
