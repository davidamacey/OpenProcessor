import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import type { PrintPage, PrintSlot } from '$contracts/ts/libraryWire';
import PageView from './PageView.svelte';

const slot = (over: Partial<PrintSlot> = {}): PrintSlot => ({
  slot_id: 's1',
  box_mm: [10, 10, 200, 150],
  image_id: 'i1',
  thumb_url: '/t/i1',
  crop: [0, 0, 1, 1],
  fit: 'fill',
  ppi: 300,
  ppi_level: 'ok',
  ppi_words: 'Sharp.',
  locked: false,
  stale: false,
  redact: [],
  redact_pending: false,
  ...over,
});
const page = (over: Partial<PrintPage> = {}): PrintPage => ({
  page_id: 'pg1',
  role: 'photos',
  template_id: 't',
  slots: [slot()],
  texts: [
    {
      text_id: 't1',
      role: 'caption',
      text: 'Alfama at dusk',
      box_mm: [20, 160, 196, 175],
      size_pt: 10,
      min_size_pt: 8,
      font: 'serif',
      align: 'centre',
      colour: '#1f2328',
      editable: true,
      max_chars: 80,
    },
  ],
  shapes: [{ box_mm: [0, 0, 210, 210], fill: '#f0f0f0', stroke: null, stroke_pt: 0 }],
  trim_mm: [210, 210],
  bleed_mm: 3,
  safe_mm: 10,
  gutter_mm: 0,
  side: 'right',
  ...over,
});
const el = (root: HTMLElement, id: string) =>
  root.querySelector<HTMLElement>(`[data-testid="${id}"]`)!;

describe('PageView', () => {
  it.each([
    [420, '20px', '20px', '380px', '280px'],
    [210, '10px', '10px', '190px', '140px'],
  ])(
    'places the slot at its served millimetres for a view %ipx wide',
    (width, left, top, w, h) => {
      const root = mountUi(PageView, { page: page(), width });
      const box = el(root, 'page-slot');
      expect(box.style.left).toBe(left);
      expect(box.style.top).toBe(top);
      expect(box.style.width).toBe(w);
      expect(box.style.height).toBe(h);
      expect(el(root, 'page-view').style.width).toBe(`${width}px`);
      expect(el(root, 'page-view').style.height).toBe(`${width}px`);
    },
  );

  it('draws the served texts and shapes in their served boxes, fonts and colors', () => {
    const root = mountUi(PageView, { page: page(), width: 210 });
    const text = el(root, 'page-text');
    expect(text.textContent).toBe('Alfama at dusk');
    expect(text.style.left).toBe('20px');
    expect(text.style.color).toBe('rgb(31, 35, 40)');
    expect(text.className).toContain('font-serif');
    expect(text.className).toContain('text-center');
    expect(el(root, 'page-shape').style.backgroundColor).toBe('rgb(240, 240, 240)');
  });

  it('draws the texts of a decorative view as a picture: no words for a control around it to show', () => {
    const root = mountUi(PageView, { page: page(), width: 64, decorative: true });
    const text = el(root, 'page-text');
    expect(text.textContent!.trim()).toBe('');
    expect(text.getAttribute('data-picture-text')).toBe('Alfama at dusk');
    expect(text.className).toContain('after:content-[attr(data-picture-text)]');
  });

  it('shows the photo so that the served crop fills the slot', () => {
    const root = mountUi(PageView, {
      page: page({
        slots: [slot({ box_mm: [0, 0, 105, 105], crop: [0.25, 0, 0.75, 1] })],
      }),
      width: 210,
    });
    const img = el(root, 'page-slot').querySelector('img')!.parentElement!;
    expect(img.style.left).toBe('-52.5px');
    expect(img.style.width).toBe('210px');
  });

  it('draws the served blur and cover in the photo rectangle of a filled slot', () => {
    const root = mountUi(PageView, {
      page: page({
        slots: [
          slot({
            box_mm: [0, 0, 105, 105],
            crop: [0.25, 0, 0.75, 1],
            redact: [{ kind: 'face', style: 'blur', box: [0.3, 0.2, 0.5, 0.4] }],
          }),
        ],
      }),
      width: 210,
    });
    const picture = el(root, 'page-slot').querySelector('img')!.parentElement!;
    const drawn = picture.querySelector<HTMLElement>('[data-testid=redact-box]')!;
    expect(drawn.style.left).toBe('30%');
    expect(drawn.dataset.style).toBe('blur');
  });

  it('covers the slot whole while its boxes are pending, in a filled slot and a whole one', () => {
    for (const fit of ['fill', 'whole'] as const) {
      const root = mountUi(PageView, {
        page: page({ slots: [slot({ fit, redact_pending: true })] }),
        width: 210,
      });
      expect(
        el(root, 'page-slot').querySelector('[data-testid=redact-pending]'),
      ).not.toBeNull();
    }
  });

  it('shows a photo that fits whole inside its box', () => {
    const root = mountUi(PageView, {
      page: page({ slots: [slot({ fit: 'whole' })] }),
      width: 210,
    });
    expect(el(root, 'page-slot').querySelector('img')!.className).toContain(
      'object-contain',
    );
  });

  it('shows a stale slot as a placeholder with no picture', () => {
    const root = mountUi(PageView, {
      page: page({
        slots: [slot({ stale: true, image_id: null, thumb_url: null, ppi: null })],
      }),
      width: 210,
    });
    expect(el(root, 'page-slot').querySelector('img')).toBeNull();
    expect(el(root, 'page-slot').dataset.stale).toBe('true');
  });

  it('selects a slot on press and says which one is selected', () => {
    const onselect = vi.fn();
    const root = mountUi(PageView, {
      page: page(),
      width: 210,
      selectedSlotId: 's1',
      onselect,
    });
    const box = el(root, 'page-slot');
    expect(box.getAttribute('aria-pressed')).toBe('true');
    box.click();
    flushSync();
    expect(onselect).toHaveBeenCalledWith('s1');
  });

  it('is not pressable without an onselect (a page in the strip)', () => {
    const root = mountUi(PageView, { page: page(), width: 100 });
    expect(el(root, 'page-slot').tagName).toBe('DIV');
  });
});
