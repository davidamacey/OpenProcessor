<script lang="ts">
  /**
   * The picture of the slideshow preview at one moment: the layers the frame model names, in the
   * shape of the render preset. A photo is panned and zoomed through its served rectangles, or
   * shown whole on a blurred fill when a rectangle has another shape than the output (the render
   * does the same). With reduced motion the picture holds still and a dissolve is a cut.
   */
  import { resolveApiUrl } from '$lib/api';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import { PictureLoad } from '$lib/library/pictureLoad.svelte';
  import type { TimelineDocument } from '$contracts/ts/libraryWire';
  import { cropPlacement, isWholePhoto, type Frame } from './timelineFrames';
  import { presetFacts } from './memoryWords';

  interface Props {
    timeline: TimelineDocument;
    frame: Frame;
    /** A served preview picture per photo. */
    previewUrls: Record<string, string>;
    /** Width over height of each photo of the memory. */
    aspects: ReadonlyMap<string, number>;
    alts: ReadonlyMap<string, string>;
    reduced?: boolean;
    /** The file a clip shot plays now, or null (the still shows). The player drives the element. */
    clipSrc?: string | null;
    video?: HTMLVideoElement | undefined;
    onclipready?: () => void;
  }
  let {
    timeline,
    frame,
    previewUrls,
    aspects,
    alts,
    reduced = false,
    clipSrc = null,
    video = $bindable(),
    onclipready,
  }: Props = $props();

  // One failure state for the stage: a picture that did not load says why, Retry reloads them.
  const picture = new PictureLoad();
  const failed = (e: Event) =>
    void picture.failed((e.currentTarget as HTMLImageElement).src);

  const preset = $derived(presetFacts(timeline.preset));
  const outputAspect = $derived(preset ? preset.width / preset.height : 16 / 9);
  const layers = $derived(
    reduced ? frame.layers.slice(-1).map((l) => ({ ...l, opacity: 1 })) : frame.layers,
  );

  function shotView(index: number, progress: number) {
    const item = timeline.items[index]!;
    const aspect = aspects.get(item.image_id) ?? null;
    return {
      item,
      src: previewUrls[item.image_id] ? resolveApiUrl(previewUrls[item.image_id]!) : null,
      alt: alts.get(item.image_id) ?? '',
      whole: isWholePhoto(item.motion, outputAspect, aspect),
      place: cropPlacement(item.motion, reduced ? 0 : progress),
    };
  }
</script>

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
    {#each layers as layer, n (n)}
      <div class="absolute inset-0" style:opacity={layer.opacity} data-layer={layer.kind}>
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
        {:else}
          {@const v = shotView(layer.index, layer.progress)}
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
                onerror={failed}
              />
            {:else}
              <img
                src={v.src}
                alt={v.alt}
                class="absolute max-w-none"
                style:left="{v.place.left}%"
                style:top="{v.place.top}%"
                style:width="{v.place.width}%"
                style:height="{v.place.height}%"
                data-fit="crop"
                onerror={failed}
              />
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
        {/if}
      </div>
    {/each}
  {/key}
  {#if clipSrc}
    <!-- The element is the player's: it sets the time, the sound and play and pause. -->
    <video
      bind:this={video}
      src={clipSrc}
      class="absolute inset-0 size-full bg-black object-contain"
      playsinline
      preload="auto"
      muted
      aria-hidden="true"
      onloadedmetadata={onclipready}
      data-testid="stage-clip"
    ></video>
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
