<script lang="ts">
  /**
   * One sighting of a plate: its picture, the time it was seen (a video also says when in the
   * video), what was read and how sure the readers are (the server's words), and a pin when the
   * sighting has a position. The served blur and cover are drawn over the picture. The whole row is a link that opens the photo, or the video at the
   * second the vehicle came into view.
   */
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
  import { formatClock } from '$components/library/video/VideoRouteMap.svelte';
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { VehicleSighting } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { formatInstant } from '$lib/format/date';
  import { needsCheck } from '$lib/library/plateView';
  import { readingWords } from '$lib/library/vehiclesView';
  import { plateTextWords as words } from '$lib/plateText/wordsStore.svelte';

  interface Props {
    sighting: VehicleSighting;
    /** The app path the row opens. */
    href: string;
  }
  let { sighting, href }: Props = $props();
  onMount(() => void words.ensure());

  const isVideo = $derived(sighting.kind === 'video');
  const [x1, y1, x2, y2] = $derived(sighting.box);
  const reading = $derived(readingWords(sighting.reading, words));
  /** Where in the video the vehicle is in view; nothing for a photo. */
  const inVideo = $derived(
    isVideo && sighting.video_t_s !== null
      ? sighting.video_end_s !== null
        ? `${formatClock(sighting.video_t_s)} to ${formatClock(sighting.video_end_s)}`
        : formatClock(sighting.video_t_s)
      : '',
  );
</script>

<a
  href={resolve(href as '/')}
  class="flex items-center gap-3 rounded-card border border-line bg-surface-1 p-2 hover:bg-surface-2 touch:min-h-11"
  data-testid="vehicle-sighting"
  data-sighting-id={sighting.sighting_id}
  data-kind={sighting.kind}
>
  <span
    class="relative flex h-16 w-24 shrink-0 items-center justify-center overflow-hidden rounded-chip bg-surface-2"
  >
    <span class="relative inline-block max-h-full max-w-full">
      <img
        src={resolveApiUrl(sighting.thumbnail_url)}
        alt=""
        class="block max-h-16 max-w-24 object-contain"
        loading="lazy"
      />
      <span
        class="absolute rounded-chip border-2 {needsCheck(sighting.reading)
          ? 'border-warn'
          : 'border-success'}"
        style:left="{x1 * 100}%"
        style:top="{y1 * 100}%"
        style:width="{(x2 - x1) * 100}%"
        style:height="{(y2 - y1) * 100}%"
        data-testid="sighting-plate-box"
      ></span>
      <RedactLayer boxes={sighting.redact} pending={sighting.redact_pending} />
    </span>
    {#if isVideo}
      <span
        class="absolute right-1 bottom-1 inline-flex items-center rounded-full bg-surface-3 p-1 text-fg-1"
      >
        <Icon name="video" size={12} />
      </span>
    {/if}
  </span>
  <span class="flex min-w-0 flex-col gap-0.5">
    <span class="text-body font-medium text-fg-1 tabular-nums">
      {sighting.seen_at ? formatInstant(sighting.seen_at) : 'Time not known'}
    </span>
    <span class="text-meta text-fg-2">
      {isVideo ? 'Video' : 'Photo'}{inVideo ? ` · in view ${inVideo}` : ''}
    </span>
    <span class="flex flex-wrap items-center gap-x-2 text-meta text-fg-2">
      <code class="text-fg-1">{sighting.reading.text}</code>
      {#if reading}<span>{reading}</span>{/if}
      {#if sighting.place}
        <span class="inline-flex items-center gap-1" data-testid="sighting-place">
          <Icon name="location" size={12} />
          Position recorded
        </span>
      {/if}
    </span>
  </span>
</a>
