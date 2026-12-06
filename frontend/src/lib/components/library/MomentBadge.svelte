<script lang="ts">
  /**
   * The served time and reason of the moment a video was found at, laid over the foot of its tile
   * (the first word is the clock, `0:42`; the reason follows when the tile is wide). Every grid that shows the still of a moment wears it.
   */
  import type { VideoMoment } from '$contracts/ts/libraryWire';

  interface Props {
    moment: VideoMoment;
  }
  let { moment }: Props = $props();
</script>

<!-- The clock always shows. The reason shows only when the tile is wide enough to hold it on one line
     (the tile is the container, 18rem), over two lines at most: a narrow tile would cut it, and the tile's name and title say it. -->
<span
  class="pointer-events-none absolute bottom-7 left-1 max-w-[calc(100%-0.5rem)] line-clamp-2 rounded-chip bg-black/60 px-1.5 py-0.5 text-meta text-white"
  data-testid="tile-moment"
>
  <span class="tabular-nums">{moment.time_words}</span>
  <span class="hidden @[18rem]:inline" data-testid="tile-moment-why">
    {moment.why_words}
  </span>
</span>
