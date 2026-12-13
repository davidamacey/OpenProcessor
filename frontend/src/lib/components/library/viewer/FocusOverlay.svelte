<script lang="ts">
  /**
   * Where the photo is sharp: the served grid drawn on one canvas over the photo, soft cells in the
   * danger colour and sharp cells in the success colour (both read from the design tokens), then the
   * boxes the cause was judged on with their served labels. It sits in the stage's overlay slot, so
   * the rectangle it is given already follows every zoom and pan; it draws what the server sent and
   * decides nothing.
   */
  import type { FocusMap } from '$contracts/ts/libraryWire';
  import {
    cellRect,
    parseRgb,
    rampColour,
    regionRect,
    type Rgb,
  } from '$lib/library/focusOverlay';
  import type { NormBox } from '$lib/library/zoomPan';

  interface Props {
    map: FocusMap;
    /** The photo's rectangle on screen, in CSS pixels. */
    width: number;
    height: number;
  }
  let { map, width, height }: Props = $props();

  const ALPHA = 0.4;
  let canvas = $state<HTMLCanvasElement>();

  function token(name: string, fallback: Rgb): Rgb {
    if (!canvas) return fallback;
    return parseRgb(getComputedStyle(canvas).getPropertyValue(name)) ?? fallback;
  }

  $effect(() => {
    if (!canvas || width <= 0 || height <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const soft = token('--color-danger', { r: 255, g: 69, b: 58 });
    const sharp = token('--color-success', { r: 48, g: 209, b: 88 });
    ctx.globalAlpha = ALPHA;
    map.cells.forEach((byte, i) => {
      const { r, g, b } = rampColour(byte, soft, sharp);
      const cell = cellRect(i, map.cols, map.rows, width, height);
      ctx.fillStyle = `rgb(${r} ${g} ${b})`;
      ctx.fillRect(cell.x, cell.y, cell.width, cell.height);
    });
    ctx.globalAlpha = 1;
    ctx.lineWidth = 2;
    ctx.strokeStyle = `rgb(${sharp.r} ${sharp.g} ${sharp.b})`;
    for (const region of map.regions) {
      const box = regionRect(region.box as unknown as NormBox, width, height);
      ctx.strokeRect(box.x, box.y, box.width, box.height);
    }
  });
</script>

<div class="pointer-events-none absolute inset-0" data-testid="focus-overlay">
  <canvas bind:this={canvas} class="absolute inset-0 size-full" aria-hidden="true"
  ></canvas>
  {#each map.regions as region, i (i)}
    {@const box = regionRect(region.box as unknown as NormBox, width, height)}
    <span
      class="absolute max-w-40 truncate rounded-chip bg-surface-3 px-1.5 py-0.5 text-caption text-fg-1"
      style:left="{box.x}px"
      style:top="{box.y + box.height + 2}px"
      data-testid="focus-region-label"
    >
      {region.label}
    </span>
  {/each}
</div>
