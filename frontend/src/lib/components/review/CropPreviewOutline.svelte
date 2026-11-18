<!--
  The item's box drawn over its context preview. The server sends the preview plain and says
  where the box sits in it (`GET /crops/{id}/preview_box`); this draws that rectangle in the
  highlight colour. The picture is shown with `object-contain`, so the drawing uses the same
  viewBox and `meet` rule to land on the same pixels.
-->
<script lang="ts">
  import { getPreviewBox, type CropPreviewMode } from '$lib/api_cropRead';

  interface Props {
    cropId: string;
    mode: CropPreviewMode;
    /** Changes when the item's box moves, so the outline is read again. */
    boxKey: string;
    naturalWidth: number;
    naturalHeight: number;
  }

  let { cropId, mode, boxKey, naturalWidth, naturalHeight }: Props = $props();

  let box = $state<[number, number, number, number] | null>(null);

  $effect(() => {
    void boxKey;
    box = null;
    if (mode !== 'context') return;
    const controller = new AbortController();
    getPreviewBox(cropId, mode, controller.signal)
      .then((b) => (box = b))
      .catch(() => (box = null));
    return () => controller.abort();
  });

  const ready = $derived(box !== null && naturalWidth > 0 && naturalHeight > 0);
</script>

{#if ready && box}
  <svg
    class="pointer-events-none absolute inset-0 h-full w-full"
    viewBox="0 0 {naturalWidth} {naturalHeight}"
    preserveAspectRatio="xMidYMid meet"
    aria-hidden="true"
    data-testid="crop-preview-outline"
  >
    <rect
      x={box[0] * naturalWidth}
      y={box[1] * naturalHeight}
      width={(box[2] - box[0]) * naturalWidth}
      height={(box[3] - box[1]) * naturalHeight}
      class="fill-none stroke-hl"
      stroke-width="3"
      vector-effect="non-scaling-stroke"
    />
  </svg>
{/if}
