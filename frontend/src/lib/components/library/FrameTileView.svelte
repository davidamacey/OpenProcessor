<script lang="ts">
  /**
   * The still of a video's moment: its storyboard tile, shown by placing the served sheet behind a
   * window the size of one tile. It covers its box the way `object-cover` does, so a grid tile, a
   * memory photo and a moment row all show it without the server cutting a picture. The caller sets the
   * position (`relative` or `absolute`): a position class here would fight the caller's in the stylesheet.
   */
  import type { FrameTile } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { frameTileStyle } from '$lib/library/frameTile';

  interface Props {
    frame: FrameTile;
    class?: string;
  }
  let { frame, class: extra = '' }: Props = $props();
</script>

<span
  class="pointer-events-none block overflow-hidden {extra}"
  aria-hidden="true"
  data-testid="frame-tile"
>
  <span
    class="absolute top-1/2 left-1/2 block min-h-full min-w-full -translate-x-1/2 -translate-y-1/2 bg-no-repeat"
    style={frameTileStyle(frame, resolveApiUrl(frame.sheet_url))}
  ></span>
</span>
