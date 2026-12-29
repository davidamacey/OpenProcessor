<script lang="ts">
  import type { Crop } from '$lib/types';
  import { getThumbUrl } from '$lib/api_cropRead';
  import SourceImageOverlay from '$components/SourceImageOverlay.svelte';
  import type { OverlayShape } from '$lib/configTest/overlayShapes';
  import { skeletonShapes } from '$lib/pose/skeleton';
  import type { CropMetaLoader } from '$lib/cropMeta/cropMetaLoader.svelte';
  import { formatInstant } from '$lib/format/date';

  let {
    crop,
    loader,
    onopencrop,
    showImage = true,
  }: {
    crop: Crop;
    loader: CropMetaLoader;
    /** Opens a sibling item in the host; absent, siblings are plain thumbnails. */
    onopencrop?: (crop: Crop) => void;
    /** False beside a host that already draws the source image. */
    showImage?: boolean;
  } = $props();

  const imageMeta = $derived(loader.imageMeta);
  const siblings = $derived(loader.siblings);
  const imageError = $derived(loader.imageError);
  const imageLoading = $derived(loader.imageLoading);
  const contextRes = $derived(loader.contextRes);

  // Served outlines, already image-normalised, drawn as served: the mask of a
  // prompted object and the four corners of a rotated box (a corner may lie
  // outside the photo). Only a crop read singly carries them; a list-served
  // one is null.
  function outline(
    key: string,
    label: string,
    points: number[][] | null | undefined,
  ): OverlayShape[] {
    if (points == null || points.length < 3) return [];
    return [
      {
        key,
        kind: 'polygon',
        dimmed: false,
        label,
        title: label,
        points: points
          .filter((p) => p.length >= 2)
          .map((p) => [p[0]!, p[1]!] as [number, number]),
      },
    ];
  }

  const outlineShapes = $derived<OverlayShape[]>([
    ...outline('mask', 'mask', crop.mask_polygon),
    ...outline('obb', 'rotated box', crop.obb_corners),
  ]);
</script>

<div class="mt-4 border-t border-line pt-3">
  <div class="mb-1.5 text-meta text-fg-2 font-semibold">Source image</div>
  {#if imageLoading}
    <p class="text-caption text-fg-3">Loading…</p>
  {:else if imageError}
    <p class="text-caption text-danger-text">Source image unavailable: {imageError}</p>
  {:else if imageMeta}
    {#if contextRes && showImage}
      <div class="mb-2 h-40 w-full overflow-hidden rounded bg-surface-0">
        <SourceImageOverlay
          imageId={contextRes.image.image_id}
          selectedCropId={crop.id}
          context={contextRes}
          extraShapes={[...outlineShapes, ...skeletonShapes(crop.keypoints)]}
        />
      </div>
    {/if}
    {#if siblings && siblings.length > 0}
      <div class="mt-2 text-meta text-fg-2 font-semibold">
        Siblings ({siblings.length})
      </div>
      <div class="mt-1 flex flex-wrap gap-1.5">
        {#each siblings as sib (sib.id)}
          {#snippet thumb()}
            <img
              src={getThumbUrl(sib.thumbnail_url, 64)}
              alt="sibling crop"
              class="h-12 w-12 rounded border border-line bg-surface-1 object-contain"
            />
          {/snippet}
          {#if onopencrop}
            <button
              type="button"
              data-testid="sibling-crop"
              title={sib.class_name ?? sib.id}
              aria-label="Open sibling {sib.class_name ?? sib.id}"
              class="rounded hover:ring-2 hover:ring-fg-3"
              onclick={() => onopencrop(sib)}
            >
              {@render thumb()}
            </button>
          {:else}
            <span title={sib.class_name ?? sib.id}>{@render thumb()}</span>
          {/if}
        {/each}
      </div>
    {/if}
  {/if}
</div>

<div class="mt-4 border-t border-line pt-3 text-caption text-fg-3">
  {#if crop.updated_at}
    <div>
      <span class="text-fg-3">updated:</span>
      <span class="tabular-nums" title={crop.updated_at}>
        {formatInstant(crop.updated_at)}
      </span>
    </div>
  {/if}
  <div>
    <span class="text-fg-3">id:</span>
    <code>{crop.id}</code>
  </div>
</div>
