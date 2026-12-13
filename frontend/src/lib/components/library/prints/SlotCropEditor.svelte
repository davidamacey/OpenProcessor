<script lang="ts">
  /**
   * Moves and zooms the crop of one photo in its box. The whole photo is shown with the crop
   * marked on it; a drag (pointer events, so a finger works and the page does not scroll under
   * it) or the arrow keys move it, the plus and minus keys or the buttons change its size, and
   * Save sends it as a rectangle. The crop keeps the shape of the box; whether the server accepts
   * it (a cut face, a shape off by too much) is its answer, shown as sent.
   */
  import { onDestroy } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import type { PrintSlot } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { moveCrop, photoAspectOf, roundCrop, zoomCrop, type Crop } from './cropMath';

  interface Props {
    slot: PrintSlot;
    /** Sends the crop; resolves with the server's sentence when it refuses, or null when it took it. */
    save: (crop: Crop) => Promise<string | null>;
    onclose: () => void;
  }
  let { slot, save, onclose }: Props = $props();

  const STEP = 0.02;
  const BIG_STEP = 0.1;
  const ZOOM = 1.1;

  const boxAspect = $derived(
    (slot.box_mm[2]! - slot.box_mm[0]!) / (slot.box_mm[3]! - slot.box_mm[1]!),
  );
  // A photo fitted whole has no crop to read its shape from: its own picture says it.
  let naturalAspect = $state<number | null>(null);
  const photoAspect = $derived(
    slot.fit === 'whole' ? naturalAspect : photoAspectOf(slot.crop, boxAspect),
  );

  // svelte-ignore state_referenced_locally
  let crop = $state<Crop>([...slot.crop] as Crop);
  // svelte-ignore state_referenced_locally
  let start = $state<Crop>([...slot.crop] as Crop);
  let busy = $state(false);
  let error = $state<string | null>(null);
  let drag: { x: number; y: number; from: Crop; width: number; height: number } | null =
    null;
  let ctrl = new AbortController();

  const changed = $derived(crop.some((v, i) => v !== start[i]));

  /** The largest crop of the box's shape that fits the photo, centred. */
  function wholeCrop(aspect: number): Crop {
    if (boxAspect <= aspect) {
      const w = boxAspect / aspect;
      return [(1 - w) / 2, 0, (1 + w) / 2, 1];
    }
    const h = aspect / boxAspect;
    return [0, (1 - h) / 2, 1, (1 + h) / 2];
  }

  function loaded(e: Event): void {
    const img = e.currentTarget as HTMLImageElement;
    if (slot.fit !== 'whole' || img.naturalHeight === 0) return;
    naturalAspect = img.naturalWidth / img.naturalHeight;
    crop = start = wholeCrop(naturalAspect);
  }

  function key(e: KeyboardEvent): void {
    if (photoAspect === null) return;
    const step = e.shiftKey ? BIG_STEP : STEP;
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, -step],
      ArrowDown: [0, step],
    };
    const move = moves[e.key];
    if (move) crop = moveCrop(crop, move[0], move[1]);
    else if (e.key === '+' || e.key === '=') crop = zoomCrop(crop, ZOOM);
    else if (e.key === '-') crop = zoomCrop(crop, 1 / ZOOM);
    else return;
    e.preventDefault();
  }

  function down(e: PointerEvent & { currentTarget: HTMLElement }): void {
    if (photoAspect === null) return;
    const box = e.currentTarget.getBoundingClientRect();
    if (box.width === 0 || box.height === 0) return;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    drag = {
      x: e.clientX,
      y: e.clientY,
      from: crop,
      width: box.width,
      height: box.height,
    };
  }
  function moved(e: PointerEvent): void {
    if (!drag) return;
    crop = moveCrop(
      drag.from,
      (e.clientX - drag.x) / drag.width,
      (e.clientY - drag.y) / drag.height,
    );
  }
  function up(): void {
    drag = null;
  }

  async function send(): Promise<void> {
    if (busy || !changed) return;
    ctrl.abort();
    const mine = (ctrl = new AbortController());
    busy = true;
    error = null;
    try {
      const refused = await save(roundCrop(crop));
      if (mine.signal.aborted) return;
      if (refused === null) onclose();
      else error = refused;
    } finally {
      if (!mine.signal.aborted) busy = false;
    }
  }

  const pct = (v: number): string => `${Number((v * 100).toFixed(4))}%`;
  onDestroy(() => ctrl.abort());
</script>

<Modal
  label="Adjust the crop of this photo"
  onclose={busy ? undefined : onclose}
  data-testid="crop-dialog"
  panelClass="max-h-full w-full max-w-2xl overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
>
  <h2 class="mb-1 text-title font-semibold text-fg-1">Adjust the crop</h2>
  <p class="mb-3 text-meta text-fg-2">
    Drag the frame, or use the arrow keys to move it and plus and minus to change its
    size.
  </p>

  <!-- A two-way crop frame has no native role: it is focusable, named and moved by the keyboard. -->
  <!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
  <div
    class="relative mx-auto touch-none select-none overflow-hidden rounded-control bg-surface-2 outline-offset-2"
    style="aspect-ratio:{photoAspect ?? 1.5};width:min(100%, calc(60vh * {photoAspect ??
      1.5}))"
    role="application"
    tabindex="0"
    aria-label="Crop of the photo. Arrow keys move it, plus and minus change its size."
    onkeydown={key}
    onpointerdown={down}
    onpointermove={moved}
    onpointerup={up}
    onpointercancel={up}
    data-testid="crop-frame"
  >
    <img
      src={resolveApiUrl(slot.thumb_url ?? '')}
      alt=""
      class="pointer-events-none size-full object-fill"
      draggable="false"
      onload={loaded}
      data-testid="crop-photo"
    />
    <RedactLayer boxes={slot.redact} pending={slot.redact_pending} />
    <div
      class="pointer-events-none absolute border-2 border-accent shadow-e2"
      style="left:{pct(crop[0])};top:{pct(crop[1])};width:{pct(
        crop[2] - crop[0],
      )};height:{pct(crop[3] - crop[1])}"
      data-testid="crop-rect"
    ></div>
  </div>

  <div class="mt-3 flex items-center justify-center gap-2">
    <Button
      icon="zoom-out"
      aria-label="Zoom out"
      class="touch:min-h-11 touch:min-w-11"
      disabled={busy || photoAspect === null}
      onclick={() => (crop = zoomCrop(crop, 1 / ZOOM))}
      data-testid="crop-zoom-out"
    />
    <Button
      icon="zoom-in"
      aria-label="Zoom in"
      class="touch:min-h-11 touch:min-w-11"
      disabled={busy || photoAspect === null}
      onclick={() => (crop = zoomCrop(crop, ZOOM))}
      data-testid="crop-zoom-in"
    />
  </div>

  {#if error}
    <p class="mt-3 text-body text-danger-text" role="alert" data-testid="crop-error">
      {error}
    </p>
  {/if}
  <div class="mt-4 flex flex-wrap justify-end gap-2">
    <Button class="touch:min-h-11" variant="ghost" disabled={busy} onclick={onclose}>
      Cancel
    </Button>
    <Button
      class="touch:min-h-11"
      variant="primary"
      loading={busy}
      disabled={!changed}
      disabledReason="Move or resize the crop first"
      onclick={() => void send()}
      data-testid="crop-save"
    >
      Save crop
    </Button>
  </div>
</Modal>
