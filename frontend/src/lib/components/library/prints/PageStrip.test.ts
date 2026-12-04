import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import type { PrintPage } from '$contracts/ts/libraryWire';
import PageStrip from './PageStrip.svelte';

const page = (id: string): PrintPage =>
  ({
    page_id: id,
    role: 'photos',
    template_id: 't',
    slots: [],
    texts: [],
    shapes: [],
    trim_mm: [210, 210],
    bleed_mm: 0,
    safe_mm: 0,
    gutter_mm: 0,
    side: 'single',
  }) as PrintPage;
const withText = (id: string, words: string): PrintPage =>
  ({
    ...page(id),
    texts: [
      {
        text_id: `${id}-t`,
        role: 'caption',
        text: words,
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
  }) as PrintPage;
const pages = [page('a'), page('b'), page('c')];
const items = (root: HTMLElement) => [
  ...root.querySelectorAll<HTMLButtonElement>('[data-testid="strip-page"]'),
];

describe('PageStrip', () => {
  it('shows every page as a numbered button, marking the one being edited', () => {
    const root = mountUi(PageStrip, { pages, currentId: 'b', warned: new Set<string>() });
    expect(items(root).map((b) => b.getAttribute('aria-label'))).toEqual([
      'Page 1',
      'Page 2',
      'Page 3',
    ]);
    expect(items(root).map((b) => b.getAttribute('aria-current'))).toEqual([
      null,
      'true',
      null,
    ]);
  });

  it('jumps to a page on press', () => {
    const onselect = vi.fn();
    const root = mountUi(PageStrip, {
      pages,
      currentId: 'a',
      warned: new Set<string>(),
      onselect,
    });
    items(root)[2]!.click();
    flushSync();
    expect(onselect).toHaveBeenCalledWith('c');
  });

  it('marks a page the server warned about and says so to a screen reader', () => {
    const root = mountUi(PageStrip, { pages, currentId: 'a', warned: new Set(['c']) });
    expect(items(root)[2]!.getAttribute('aria-label')).toBe('Page 3, has a warning');
    expect(items(root)[2]!.querySelector('[data-testid="strip-warning"]')).not.toBeNull();
    expect(items(root)[0]!.querySelector('[data-testid="strip-warning"]')).toBeNull();
  });

  it('hands back the new order when a page is dropped somewhere else', () => {
    const onreorder = vi.fn();
    const root = mountUi(PageStrip, {
      pages,
      currentId: 'a',
      warned: new Set<string>(),
      onreorder,
    });
    const zone = root.querySelector('[data-testid="page-strip"]')!;
    zone.dispatchEvent(
      new CustomEvent('finalize', {
        detail: {
          items: [{ id: 'b' }, { id: 'c' }, { id: 'a' }],
          info: { id: 'a', source: 'pointer', trigger: 'droppedIntoZone' },
        },
      }),
    );
    flushSync();
    expect(onreorder).toHaveBeenCalledExactlyOnceWith(['b', 'c', 'a']);
  });

  it('says nothing when a page is dropped where it was', () => {
    const onreorder = vi.fn();
    const root = mountUi(PageStrip, {
      pages,
      currentId: 'a',
      warned: new Set<string>(),
      onreorder,
    });
    root.querySelector('[data-testid="page-strip"]')!.dispatchEvent(
      new CustomEvent('finalize', {
        detail: {
          items: [{ id: 'a' }, { id: 'b' }, { id: 'c' }],
          info: { id: 'a', source: 'pointer', trigger: 'droppedIntoZone' },
        },
      }),
    );
    flushSync();
    expect(onreorder).not.toHaveBeenCalled();
  });

  // WCAG 2.2 SC 2.5.3 Label in Name; axe rule label-content-name-mismatch (which needs a real layout: the live
  // route sweep runs it)
  it('names each page button so that the words it shows are in the name', () => {
    const root = mountUi(PageStrip, {
      pages: [withText('a', 'Alfama at dusk'), page('b'), withText('c', 'Summer 2019')],
      currentId: 'c',
      warned: new Set(['c']),
    });
    const buttons = items(root);
    const shown = buttons.map((b) =>
      b.textContent!.replace(/\s+/g, ' ').trim().toLowerCase(),
    );
    expect(shown).toEqual(['1', '2', '3']);
    for (const [i, b] of buttons.entries()) {
      expect(b.getAttribute('aria-label')!.toLowerCase()).toContain(shown[i]);
    }
  });
});
