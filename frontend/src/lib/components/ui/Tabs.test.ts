import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import Tabs from './Tabs.svelte';

const route = [
  { id: 'audit', label: 'Audit', href: '/p/default/quality/audit' },
  { id: 'history', label: 'History', href: '/p/default/quality/history', count: 4 },
];
const inPage = [
  { id: 'a', label: 'One' },
  { id: 'b', label: 'Two' },
  { id: 'c', label: 'Three', disabled: true },
];

describe('Tabs as route tabs', () => {
  it('are links in a nav, the active one aria-current and underlined in the accent', () => {
    const el = mountUi(Tabs, {
      items: route,
      value: 'history',
      label: 'Quality sections',
    });
    const links = el.querySelectorAll('nav[aria-label="Quality sections"] a');
    expect(links.length).toBe(2);
    expect(links[0]!.getAttribute('href')).toBe('/p/default/quality/audit');
    expect(links[0]!.getAttribute('aria-current')).toBeNull();
    expect(links[1]!.getAttribute('aria-current')).toBe('page');
    expect(links[1]!.className).toContain('border-accent');
    expect(links[1]!.textContent).toContain('4');
  });
});

describe('Tabs in a page', () => {
  it('are a tablist; only the selected tab is a tab stop, and a click selects', () => {
    const onselect = vi.fn();
    const el = mountUi(Tabs, { items: inPage, value: 'a', label: 'Sections', onselect });
    const tabs = el.querySelectorAll<HTMLButtonElement>('[role="tab"]');
    expect(tabs[0]!.getAttribute('aria-selected')).toBe('true');
    expect(tabs[0]!.tabIndex).toBe(0);
    expect(tabs[1]!.tabIndex).toBe(-1);
    tabs[1]!.click();
    expect(onselect).toHaveBeenCalledWith('b');
  });

  it('arrow keys move to the next enabled tab and wrap, skipping a disabled one', () => {
    const onselect = vi.fn();
    const el = mountUi(Tabs, { items: inPage, value: 'b', label: 'Sections', onselect });
    const list = el.querySelector('[role="tablist"]')!;
    list.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }),
    );
    flushSync();
    expect(onselect).toHaveBeenLastCalledWith('a');
    list.dispatchEvent(new KeyboardEvent('keydown', { key: 'End', bubbles: true }));
    expect(onselect).toHaveBeenLastCalledWith('b');
  });

  it('marks the active tab for the strip to scroll into view', () => {
    const el = mountUi(Tabs, { items: inPage, value: 'b', label: 'Sections' });
    const tabs = el.querySelectorAll<HTMLElement>('[role="tab"]');
    expect(tabs[0]!.getAttribute('data-active')).toBeNull();
    expect(tabs[1]!.getAttribute('data-active')).toBe('true');
  });
});

describe('Tabs on a narrow screen', () => {
  const widths = { clientWidth: 100, scrollWidth: 300 };
  const stub = (name: 'clientWidth' | 'scrollWidth') =>
    Object.defineProperty(HTMLElement.prototype, name, {
      configurable: true,
      get: () => widths[name],
    });
  it('show a "more" button when tabs are cut off, for both tab kinds', () => {
    stub('clientWidth');
    stub('scrollWidth');
    try {
      for (const items of [route, inPage]) {
        const el = mountUi(Tabs, { items, value: items[0]!.id, label: 'Sections' });
        flushSync();
        expect(
          el.querySelector('[data-testid="tabs-strip-more-right"]'),
          items === route ? 'route tabs' : 'in-page tabs',
        ).not.toBeNull();
      }
    } finally {
      Reflect.deleteProperty(HTMLElement.prototype, 'clientWidth');
      Reflect.deleteProperty(HTMLElement.prototype, 'scrollWidth');
    }
  });
});

describe('Tabs focus ring', () => {
  it('is drawn inside the tab (the global rule reads --focus-offset) so the strip cannot clip it', () => {
    const route2 = mountUi(Tabs, { items: route, value: 'audit', label: 'Sections' });
    const inPage2 = mountUi(Tabs, { items: inPage, value: 'a', label: 'Sections' });
    const tabs = [
      ...route2.querySelectorAll('nav a'),
      ...inPage2.querySelectorAll('[role="tab"]'),
    ];
    expect(tabs.length).toBeGreaterThan(0);
    for (const tab of tabs) expect(tab.className).toContain('[--focus-offset:-2px]');
  });
});

// jsdom does not reflect the `inert` property as an attribute; a browser does.
const isInert = (el: Element): boolean => {
  for (let n: Element | null = el; n; n = n.parentElement) {
    if ((n as HTMLElement).inert === true || n.hasAttribute('inert')) return true;
  }
  return false;
};

describe('Tabs under 768px that do not fit', () => {
  const widths = { clientWidth: 100, scrollWidth: 300 };
  function fake(narrow: boolean): () => void {
    for (const name of ['clientWidth', 'scrollWidth'] as const) {
      Object.defineProperty(HTMLElement.prototype, name, {
        configurable: true,
        get: () => widths[name],
      });
    }
    const before = window.matchMedia;
    window.matchMedia = ((q: string) => ({
      matches: narrow,
      media: q,
      addEventListener() {},
      removeEventListener() {},
    })) as unknown as typeof window.matchMedia;
    return () => {
      Reflect.deleteProperty(HTMLElement.prototype, 'clientWidth');
      Reflect.deleteProperty(HTMLElement.prototype, 'scrollWidth');
      window.matchMedia = before;
    };
  }

  it('write a count in the select as the tab shows it, beside the label and without brackets', () => {
    const restore = fake(true);
    try {
      const el = mountUi(Tabs, {
        items: [
          { id: 'a', label: 'Photos', count: 8 },
          { id: 'b', label: 'Videos', count: '1,204' },
          { id: 'c', label: 'Tracks' },
        ],
        value: 'a',
        label: 'Sections',
        onselect: vi.fn(),
      });
      flushSync();
      const select = el.querySelector<HTMLSelectElement>('[data-testid="tabs-select"]')!;
      expect([...select.options].map((o) => o.textContent!.trim())).toEqual([
        'Photos 8',
        'Videos 1,204',
        'Tracks',
      ]);
    } finally {
      restore();
    }
  });

  it('become a select that picks a tab, and the strip is inert but still there', () => {
    const restore = fake(true);
    try {
      const onselect = vi.fn();
      const el = mountUi(Tabs, {
        items: inPage,
        value: 'a',
        label: 'Sections',
        onselect,
      });
      flushSync();
      const select = el.querySelector<HTMLSelectElement>('[data-testid="tabs-select"]')!;
      expect(select.getAttribute('aria-label')).toBe('Sections');
      expect(select.value).toBe('a');
      expect([...select.options].map((o) => o.textContent!.trim())).toEqual([
        'One',
        'Two',
        'Three',
      ]);
      expect(select.options[2]!.disabled).toBe(true);
      expect(isInert(el.querySelector('[role="tablist"]')!)).toBe(true);
      select.value = 'b';
      select.dispatchEvent(new Event('change', { bubbles: true }));
      expect(onselect).toHaveBeenCalledWith('b');
    } finally {
      restore();
    }
  });

  it('stay a strip on a wide screen however far they overflow', () => {
    const restore = fake(false);
    try {
      const el = mountUi(Tabs, { items: inPage, value: 'a', label: 'Sections' });
      flushSync();
      expect(el.querySelector('[data-testid="tabs-select"]')).toBeNull();
      expect(isInert(el.querySelector('[role="tablist"]')!)).toBe(false);
    } finally {
      restore();
    }
  });
});
