<!--
  The video-time row for `CropMetaPanel`'s main <dl>: an item that is a still copied from a
  video carries the still's time in that video (`origin_t_s`, as served); any other item has no
  row.
-->
<script lang="ts">
  import { formatClock } from '$components/library/video/VideoRouteMap.svelte';
  import type { Crop } from '$lib/types';

  let { crop }: { crop: Crop } = $props();
</script>

{#if crop.origin_t_s != null}
  <dt class="text-fg-3">Video time</dt>
  <dd class="text-fg-1 tabular-nums" data-testid="video-still-time">
    {formatClock(crop.origin_t_s)}
  </dd>
{/if}
