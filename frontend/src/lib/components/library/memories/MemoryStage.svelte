<script lang="ts">
  /**
   * The picture of the slideshow preview at one moment: the layers the frame model names, in the
   * shape of the render preset. A photo is panned and zoomed through its served rectangles (one CSS
   * transform per frame, https://developer.mozilla.org/docs/Web/CSS/transform), or shown whole on a
   * blurred fill when a rectangle has another shape than the output (the render does the same). A
   * shot that shares its frame is drawn in a cell next to its neighbours; the chapter's title stands
   * over the first shot of a chapter. Which motion, cell, slide or title a shot has is the server's;
   * nothing is chosen here. The served blur and cover of each photo are drawn in the photo's own
   * rectangle (through the same transform as the picture), and a photo the server did not describe,
   * or whose boxes are pending, is covered whole. A playing clip has the served spans of its video drawn
   * over it at its own time, and is covered whole until the frame asked for is on screen. With reduced motion the pictures hold still and every change between
   * shots is a crossfade (https://developer.mozilla.org/docs/Web/CSS/@media/prefers-reduced-motion).
   */
  import '@videojs/html/media/hlsjs-video';
  import { resolveApiUrl } from '$lib/api';
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import { releasesMedia } from '$lib/library/mediaRelease';
  import { PictureLoad } from '$lib/library/pictureLoad.svelte';
  import type {
    MemoryPhoto,
    RedactSpan,
    TimelineDocument,
  } from '$contracts/ts/libraryWire';
  import { cropTransform, isWholePhoto, type Frame } from './timelineFrames';
  import type { ClipElement } from './clipPlayback';
  import { presetFacts } from './memoryWords';

  interface Props {
    timeline: TimelineDocument;
    frame: Frame;
    /** A served preview picture per photo. */
    previewUrls: Record<string, string>;
    /** Width over height of each photo of the memory. */
    aspects: ReadonlyMap<string, number>;
    alts: ReadonlyMap<string, string>;
    /** The blur and cover served for each photo of the memory. */
    covers: ReadonlyMap<string, Pick<MemoryPhoto, 'redact' | 'redact_pending'>>;
    reduced?: boolean;
    /** The file a clip shot plays now, or null (the still shows). The player drives the element. */
    clipSrc?: string | null;
    /** What the clip is: a plain file, or the prepared HLS stream. */
    clipMedia?: 'video' | 'hls';
    video?: ClipElement | undefined;
    /** The served blur and cover spans of the playing clip's video, and its aspect. */
    clipSpans?: readonly RedactSpan[];
    clipAspect?: number;
    /** The video's time the frame on screen is at; unset until the clip shows the frame asked for, and
     *  the whole clip is then covered. */
    clipTime?: number;
    onclipready?: () => void;
    /** The clip finished a seek: the frame on screen is the one asked for. */
    onclipseeked?: () => void;
    /** The clip could not be played (the player then tries the next way, or shows the still). */
    onclipfailed?: () => void;
  }
  let {
    timeline,
    frame,
    previewUrls,
    aspects,
    alts,
    covers,
    reduced = false,
    clipSrc = null,
    clipMedia = 'video',
    video = $bindable(),
    clipSpans = [],
    clipAspect,
    clipTime,
    onclipready,
    onclipseeked,
    onclipfailed,
  }: Props = $props();

  // One failure state for the stage: a picture that did not load says why, Retry reloads them.
  const picture = new PictureLoad();
  const failed = (e: Event) =>
    void picture.failed((e.currentTarget as HTMLImageElement).src);

  /** Hands the clip element to the player while it is on the stage. */
  function holdsClip(el: HTMLElement) {
    video = el as unknown as ClipElement;
    return {
      destroy() {
        if (video === (el as unknown)) video = undefined;
      },
    };
  }

  const preset = $derived(presetFacts(timeline.preset));
  const outputAspect = $derived(preset ? preset.width / preset.height : 16 / 9);

  /** The picture of shot `index` and how it is shown in a frame (or cell) of `frameAspect`. */
  function shotView(index: number, progress: number, frameAspect: number) {
    const item = timeline.items[index]!;
    const aspect = aspects.get(item.image_id) ?? null;
    const cover = covers.get(item.image_id);
    return {
      boxes: cover?.redact ?? [],
      // A photo nobody described to this stage is covered whole.
      pending: cover?.redact_pending ?? true,
      aspect,
      item,
      src: previewUrls[item.image_id] ? resolveApiUrl(previewUrls[item.image_id]!) : null,
      alt: alts.get(item.image_id) ?? '',
      whole: isWholePhoto(item.motion, frameAspect, aspect),
      transform: cropTransform(item.motion, reduced ? 0 : progress),
    };
  }
</script>

{#snippet shotPicture(index: number, progress: number, frameAspect: number)}
  {@const v = shotView(index, progress, frameAspect)}
  {#if v.src}
    {#if v.whole}
      <img
        src={v.src}
        alt=""
        aria-hidden="true"
        class="absolute inset-0 size-full scale-125 object-cover blur-2xl"
        onerror={failed}
      />
      <img
        src={v.src}
        alt={v.alt}
        class="absolute inset-0 size-full object-contain"
        data-fit="whole"
        data-motion={v.item.motion.kind}
        onerror={failed}
      />
      <RedactLayer
        boxes={v.boxes}
        pending={v.pending || v.aspect === null}
        aspect={v.aspect ?? undefined}
        fit="contain"
      />
    {:else}
      <img
        src={v.src}
        alt={v.alt}
        class="absolute top-0 left-0 size-full max-w-none origin-top-left object-fill"
        style:transform={v.transform}
        data-fit="crop"
        data-motion={v.item.motion.kind}
        onerror={failed}
      />
      <div
        class="pointer-events-none absolute top-0 left-0 size-full max-w-none origin-top-left"
        style:transform={v.transform}
      >
        <RedactLayer boxes={v.boxes} pending={v.pending} />
      </div>
    {/if}
  {/if}
  {#if v.item.caption}
    <p
      class="absolute inset-x-0 bottom-0 bg-surface-0/80 px-3 py-1.5 text-body text-fg-1"
      data-testid="stage-caption"
    >
      {v.item.caption}
    </p>
  {/if}
{/snippet}

<!-- The frame is as tall as the viewport leaves room for and no wider than that allows in this
     shape, so a portrait preset fills a portrait frame. -->
<div
  class="relative w-full overflow-hidden rounded-card bg-surface-1"
  style:aspect-ratio={outputAspect}
  style:max-width={`max(16rem, calc((100dvh - 16rem) * ${outputAspect}))`}
  role="img"
  aria-label="Slideshow preview"
  data-testid="memory-stage"
>
  {#key picture.attempt}
    {#each frame.layers as layer, n (n)}
      <div
        class="absolute inset-0"
        style:opacity={layer.opacity}
        style:transform={'offset' in layer && layer.offset !== 0
          ? `translateX(${layer.offset}%)`
          : undefined}
        data-layer={layer.kind}
      >
        {#if layer.kind === 'title'}
          <div
            class="flex size-full flex-col items-center justify-center gap-1 bg-surface-2 px-6 text-center"
          >
            <p class="text-h1 font-semibold text-fg-1" data-testid="stage-title">
              {layer.card.title}
            </p>
            {#if layer.card.subtitle}
              <p class="text-body text-fg-2">{layer.card.subtitle}</p>
            {/if}
          </div>
        {:else if layer.kind === 'end'}
          <div
            class="flex size-full flex-col items-center justify-center gap-1 bg-surface-2 px-6 text-center"
          >
            {#each layer.card.lines as line, i (i)}
              <p class="text-body text-fg-1">{line}</p>
            {/each}
          </div>
        {:else if layer.kind === 'split'}
          <div class="flex size-full gap-1">
            {#each layer.indexes as index (index)}
              <div
                class="relative h-full min-w-0 flex-1 overflow-hidden"
                data-testid="stage-cell"
              >
                {@render shotPicture(
                  index,
                  layer.progress,
                  outputAspect / layer.indexes.length,
                )}
              </div>
            {/each}
          </div>
        {:else}
          {@render shotPicture(layer.index, layer.progress, outputAspect)}
        {/if}
      </div>
    {/each}
  {/key}
  {#if frame.chapterCard}
    <div
      class="pointer-events-none absolute inset-0 flex items-center justify-center bg-surface-0/50 px-6 text-center"
      style:opacity={frame.chapterCard.opacity}
      data-testid="stage-chapter-card"
    >
      <p class="text-h1 font-semibold text-fg-1">{frame.chapterCard.title}</p>
    </div>
  {/if}
  {#if clipSrc}
    <!-- The element is the player's: it sets the time, the sound and play and pause. -->
    {#if clipMedia === 'hls'}
      <hlsjs-video
        use:holdsClip
        use:releasesMedia
        src={clipSrc}
        class="absolute inset-0 size-full bg-black object-contain"
        stream-type="on-demand"
        playsinline
        preload="auto"
        muted
        aria-hidden="true"
        onloadedmetadata={onclipready}
        onseeked={onclipseeked}
        onerror={onclipfailed}
        data-testid="stage-clip"
      ></hlsjs-video>
    {:else}
      <video
        use:holdsClip
        use:releasesMedia
        src={clipSrc}
        class="absolute inset-0 size-full bg-black object-contain"
        playsinline
        preload="auto"
        muted
        aria-hidden="true"
        onloadedmetadata={onclipready}
        onseeked={onclipseeked}
        onerror={onclipfailed}
        data-testid="stage-clip"
      ></video>
    {/if}
    <RedactLayer
      spans={clipSpans}
      time={clipTime}
      pending={clipTime === undefined}
      aspect={clipAspect}
      fit="contain"
    />
  {/if}
  {#if picture.failure}
    <div
      class="absolute inset-0 z-10 flex items-center justify-center overflow-auto bg-surface-1/80 p-4"
      data-testid="stage-picture-failed"
    >
      <div class="w-full max-w-md">
        <ErrorState
          title="A photo could not be shown"
          message={picture.failure.message}
          onretry={() => picture.retry()}
        />
      </div>
    </div>
  {/if}
</div>
