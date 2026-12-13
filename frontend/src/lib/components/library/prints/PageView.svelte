<script lang="ts">
  /**
   * One page drawn from its served geometry: shapes, then photo slots, then texts, each at its
   * millimetres scaled to the view width. A slot shows the photo so that the served crop fills
   * its box (the whole photo placed inside an `overflow: hidden` box: `object-view-box` is not in
   * every browser the app supports), or the whole photo inside it when the server fitted it
   * whole. Boxes that grow into the bleed are clipped at the page edge. With `onselect` each
   * slot is a button. A `decorative` view is a small picture of the page inside a control: its texts are drawn
   * from an attribute, so they are a picture of words and not words the control shows (WCAG 2.2 SC 2.5.3
   * Label in Name: the name of the control has to contain the text it shows).
   */
  import CoveredPicture from '$components/privacy/CoveredPicture.svelte';
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { PrintPage, PrintSlot } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { boxPx, fillImagePx, fontPx, scaleOf } from './pageGeometry';

  interface Props {
    page: PrintPage;
    /** The width of the drawn page, in pixels. */
    width: number;
    selectedSlotId?: string | null;
    onselect?: (slotId: string) => void;
    decorative?: boolean;
  }
  let {
    page,
    width,
    selectedSlotId = null,
    onselect,
    decorative = false,
  }: Props = $props();

  const scale = $derived(scaleOf(width, page.trim_mm));
  const height = $derived(page.trim_mm[1]! * scale);

  const SLOT_CLASS = 'absolute block overflow-hidden bg-surface-2';
  const SELECTED_CLASS = 'outline outline-2 -outline-offset-2 outline-accent';
  const px = (n: number): string => `${n}px`;
  function boxStyle(box: readonly number[]): string {
    const b = boxPx(box, scale);
    return `left:${px(b.left)};top:${px(b.top)};width:${px(b.width)};height:${px(b.height)}`;
  }
  const FONT_CLASS: Record<string, string> = {
    sans: 'font-sans',
    sans_bold: 'font-sans font-bold',
    serif: 'font-serif',
  };
  const ALIGN_CLASS: Record<string, string> = {
    left: 'text-left',
    centre: 'text-center',
    right: 'text-right',
  };
</script>

{#snippet picture(slot: PrintSlot)}
  {#if slot.thumb_url && !slot.stale}
    {#if slot.fit === 'whole'}
      <CoveredPicture
        src={slot.thumb_url}
        boxes={slot.redact}
        pending={slot.redact_pending}
        fit="contain"
        class="size-full bg-fg-1"
      />
    {:else}
      {@const img = fillImagePx(slot.box_mm, slot.crop, scale)}
      <div
        class="pointer-events-none absolute max-w-none"
        style="left:{px(img.left)};top:{px(img.top)};width:{px(img.width)};height:{px(
          img.height,
        )}"
      >
        <img
          src={resolveApiUrl(slot.thumb_url)}
          alt=""
          class="size-full"
          draggable="false"
        />
        <RedactLayer boxes={slot.redact} pending={slot.redact_pending} />
      </div>
    {/if}
  {:else}
    <span class="flex size-full items-center justify-center text-fg-3">
      <Icon name="no-photo" size={Math.max(12, Math.min(28, width / 12))} />
    </span>
  {/if}
{/snippet}

<div
  class="relative shrink-0 overflow-hidden rounded-control bg-fg-1"
  style="width:{px(width)};height:{px(height)}"
  data-testid="page-view"
  data-page-id={page.page_id}
>
  {#each page.shapes as shape, i (i)}
    <div
      class="absolute"
      style="{boxStyle(shape.box_mm)};{shape.fill
        ? `background-color:${shape.fill};`
        : ''}{shape.stroke
        ? `border:${px(Math.max(1, shape.stroke_pt * 0.3528 * scale))} solid ${shape.stroke};`
        : ''}"
      data-testid="page-shape"
    ></div>
  {/each}

  {#each page.slots as slot, n (slot.slot_id)}
    {#if onselect}
      <button
        type="button"
        class="{SLOT_CLASS} {selectedSlotId === slot.slot_id ? SELECTED_CLASS : ''}"
        style={boxStyle(slot.box_mm)}
        aria-label="Photo {n + 1}{slot.stale ? ', no longer available' : ''}"
        aria-pressed={selectedSlotId === slot.slot_id}
        onclick={() => onselect(slot.slot_id)}
        data-testid="page-slot"
        data-slot-id={slot.slot_id}
        data-stale={slot.stale ? 'true' : undefined}
      >
        {@render picture(slot)}
      </button>
    {:else}
      <div
        class={SLOT_CLASS}
        style={boxStyle(slot.box_mm)}
        data-testid="page-slot"
        data-slot-id={slot.slot_id}
        data-stale={slot.stale ? 'true' : undefined}
      >
        {@render picture(slot)}
      </div>
    {/if}
  {/each}

  {#each page.texts as text (text.text_id)}
    <div
      class="absolute overflow-hidden whitespace-pre-wrap leading-tight {FONT_CLASS[
        text.font
      ] ?? 'font-sans'} {ALIGN_CLASS[text.align] ?? 'text-left'} {decorative
        ? 'after:content-[attr(data-picture-text)]'
        : ''}"
      style="{boxStyle(text.box_mm)};color:{text.colour};font-size:{px(
        fontPx(text.size_pt, scale),
      )}"
      data-picture-text={decorative ? text.text : undefined}
      data-testid="page-text"
    >
      {#if !decorative}{text.text}{/if}
    </div>
  {/each}
</div>
