import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import DataTableHarness from './DataTableHarness.test.svelte';

const names = (el: HTMLElement) =>
  [...el.querySelectorAll('tbody tr td:first-child')].map((c) => c.textContent?.trim());

describe('DataTable edge fade', () => {
  afterEach(() => vi.restoreAllMocks());

  it('shows the fade, with a chevron, while the frame has more to the right', () => {
    vi.spyOn(HTMLElement.prototype, 'scrollWidth', 'get').mockReturnValue(900);
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(400);
    const el = mountUi(DataTableHarness);
    flushSync();
    const fade = el.querySelector('[data-testid="data-table-fade"]');
    expect(fade).not.toBeNull();
    expect(fade!.className).not.toContain('md:hidden');
    expect(fade!.querySelector('svg')).not.toBeNull();
  });
});

describe('DataTable', () => {
  it('is a named region the keyboard can focus to scroll it (axe scrollable-region-focusable)', () => {
    const el = mountUi(DataTableHarness);
    const frame = el.querySelector<HTMLElement>('[data-testid="data-table"]')!;
    expect(frame.getAttribute('role')).toBe('region');
    expect(frame.tabIndex).toBe(0);
    // a name of its own: `section`s that carry the table's name would otherwise collide (axe landmark-unique)
    expect(frame.getAttribute('aria-label')).toBe(
      `${el.querySelector('table')!.getAttribute('aria-label')}, scrollable`,
    );
  });

  it('has a sticky header and renders one row per item through the cell snippet', () => {
    const el = mountUi(DataTableHarness);
    expect(el.querySelector('thead')!.className).toContain('sticky');
    expect(names(el)).toEqual(['cog', 'bolt', 'person']);
  });

  it('a header click sorts ascending, again descending, and marks aria-sort', () => {
    const el = mountUi(DataTableHarness);
    const th = (id: string) =>
      [...el.querySelectorAll('th')].find((h) => h.textContent?.includes(id))!;
    th('Class').querySelector('button')!.click();
    flushSync();
    expect(names(el)).toEqual(['bolt', 'cog', 'person']);
    expect(th('Class').getAttribute('aria-sort')).toBe('ascending');
    th('Class').querySelector('button')!.click();
    flushSync();
    expect(names(el)).toEqual(['person', 'cog', 'bolt']);
    expect(th('Class').getAttribute('aria-sort')).toBe('descending');
  });

  it('every sortable header is a 24px target with a sort cue, the sorted one an arrow', () => {
    const el = mountUi(DataTableHarness);
    const buttons = [...el.querySelectorAll<HTMLButtonElement>('thead th button')];
    expect(buttons.length).toBeGreaterThan(1);
    for (const b of buttons) {
      expect(b.className).toContain('min-h-6');
      expect(b.querySelector('svg')).not.toBeNull();
    }
    const before = buttons[0]!.querySelector('svg')!.innerHTML;
    buttons[0]!.click();
    flushSync();
    const after = el.querySelector('thead th button svg')!.innerHTML;
    expect(after).not.toBe(before);
  });

  it('a numeric column sorts descending first and numerically', () => {
    const el = mountUi(DataTableHarness);
    [...el.querySelectorAll('th')]
      .find((h) => h.textContent?.includes('Items'))!
      .querySelector('button')!
      .click();
    flushSync();
    expect(names(el)).toEqual(['person', 'cog', 'bolt']);
  });

  it('a column without a value is not sortable', () => {
    const el = mountUi(DataTableHarness);
    const plain = [...el.querySelectorAll('th')].find((h) =>
      h.textContent?.includes('Note'),
    )!;
    expect(plain.querySelector('button')).toBeNull();
    expect(plain.hasAttribute('aria-sort')).toBe(false);
  });

  it('numeric columns align their figures: tabular-nums on the header and every cell', () => {
    const el = mountUi(DataTableHarness);
    const th = [...el.querySelectorAll('th')].find((h) =>
      h.textContent?.includes('Items'),
    )!;
    expect(th.className).toContain('tabular-nums');
    expect(th.className).toContain('text-right');
    const cells = el.querySelectorAll('tbody tr td:nth-child(2)');
    expect(cells.length).toBe(3);
    for (const c of cells) {
      expect(c.className).toContain('tabular-nums');
      expect(c.className).toContain('text-right');
    }
    expect(el.querySelector('tbody tr td:nth-child(1)')!.className).not.toContain(
      'tabular-nums',
    );
  });

  it('keeps the first column in view while a narrow screen scrolls sideways', () => {
    const el = mountUi(DataTableHarness);
    for (const c of el.querySelectorAll('thead th:first-child, tbody td:first-child')) {
      expect(c.className, c.textContent ?? '').toContain('@max-4xl:sticky');
      expect(c.className).toContain('@max-4xl:left-0');
    }
    expect(el.querySelector('tbody td:nth-child(2)')!.className).not.toContain('sticky');
  });

  it('a column with full text is cut with an ellipsis and shows the full text as a tooltip', () => {
    const el = mountUi(DataTableHarness);
    const cells = [...el.querySelectorAll<HTMLElement>('tbody td:nth-child(4)')];
    expect(cells.length).toBe(3);
    for (const c of cells) expect(c.className).toContain('truncate');
    expect(cells[0]!.title).toBe('The full name of cog');
    expect(el.querySelector('tbody td:nth-child(1)')!.hasAttribute('title')).toBe(false);
  });

  it('a table with an acts column stacks in a narrow container: blocks, labelled cells, nothing pinned', () => {
    const el = mountUi(DataTableHarness, { withActs: true });
    expect(el.querySelector('table')!.className).toContain('@max-4xl:block');
    expect(el.querySelector('thead')!.className).toContain('@max-4xl:sr-only');
    expect(el.querySelector('[data-testid="data-table"]')!.className).toContain(
      '@max-4xl:max-h-none',
    );
    expect(el.querySelector('tbody tr')!.className).toContain('@max-4xl:block');
    const cells = [...el.querySelectorAll('tbody tr:first-child td')];
    expect(cells.map((c) => c.getAttribute('data-label'))).toEqual([
      'Class',
      'Items',
      'Note',
      'Long',
      null,
    ]);
    expect(cells[0]!.className).toContain('@max-4xl:flex');
    expect(el.querySelector('tbody td:first-child')!.className).not.toContain(
      '@max-4xl:sticky',
    );
  });

  it('a table stacks in a narrow container by default, with no flag', () => {
    const el = mountUi(DataTableHarness, { inherit: true });
    expect(el.querySelector('table')!.className).toContain('@max-4xl:block');
    const cells = [...el.querySelectorAll('tbody tr:first-child td')];
    expect(cells.map((c) => c.getAttribute('data-label'))).toEqual([
      'Class',
      'Items',
      'Note',
      'Long',
    ]);
  });

  it('a table with the stack prop stacks and labels every cell, none left bare', () => {
    const el = mountUi(DataTableHarness, { stack: true });
    expect(
      el.querySelector('[data-testid="data-table"]')!.parentElement!.className,
    ).toContain('@container');
    expect(el.querySelector('table')!.className).toContain('@max-4xl:block');
    const cells = [...el.querySelectorAll('tbody tr:first-child td')];
    expect(cells.map((c) => c.getAttribute('data-label'))).toEqual([
      'Class',
      'Items',
      'Note',
      'Long',
    ]);
  });

  it('a stacked table cuts a full-text cell only where it is a table again, never in a stack', () => {
    const el = mountUi(DataTableHarness, { stack: true });
    const cell = el.querySelector<HTMLElement>('tbody td:nth-child(4)')!;
    expect(cell.className).toContain('@4xl:truncate');
    expect(cell.className.split(/\s+/)).not.toContain('truncate');
  });

  it('stackUntil 7xl keeps a wide table stacked up to a wider container', () => {
    const el = mountUi(DataTableHarness, { stack: true, stackUntil: '7xl' });
    expect(el.querySelector('table')!.className).toContain('@max-7xl:block');
    expect(el.querySelector('table')!.className).not.toContain('@max-4xl:block');
    expect(el.querySelector('tbody td')!.className).toContain('@max-7xl:flex');
    expect(el.querySelector('tbody td:nth-child(4)')!.className).toContain(
      '@7xl:truncate',
    );
  });

  it('a sort header is a finger target on a touch screen', () => {
    const el = mountUi(DataTableHarness);
    for (const b of el.querySelectorAll('thead th button'))
      expect(b.className).toContain('touch:min-h-11');
  });

  it('a table without an acts column keeps the pinned, sideways-scrolling layout', () => {
    const el = mountUi(DataTableHarness);
    expect(el.querySelector('table')!.className).not.toContain('@max-4xl:block');
    expect(el.querySelector('tbody td')!.hasAttribute('data-label')).toBe(false);
  });

  it('the frame and its wrapper may shrink to their column (min-w-0)', () => {
    const el = mountUi(DataTableHarness);
    const frame = el.querySelector('[data-testid="data-table"]')!;
    expect(frame.className).toContain('min-w-0');
    expect(frame.parentElement!.className).toContain('min-w-0');
  });

  it('rowTestId puts a test id on each body row', () => {
    const el = mountUi(DataTableHarness);
    expect(el.querySelector('tbody tr')!.getAttribute('data-testid')).toBe('row-cog');
  });

  describe('when the caller sorts (serverSort)', () => {
    const th = (el: HTMLElement, label: string) =>
      [...el.querySelectorAll('th')].find((h) => h.textContent?.includes(label))!;

    it('a header click asks the caller and leaves the rows in the order given', () => {
      const asked: string[] = [];
      const el = mountUi(DataTableHarness, {
        server: { applied: null, onSort: (id: string) => asked.push(id) },
      });
      th(el, 'Class').querySelector('button')!.click();
      flushSync();
      expect(asked).toEqual(['name']);
      expect(names(el)).toEqual(['cog', 'bolt', 'person']);
    });

    it('aria-sort and the arrow follow the order the caller applied', () => {
      const el = mountUi(DataTableHarness, {
        server: { applied: { column: 'name', dir: 'desc' }, onSort: () => {} },
      });
      expect(th(el, 'Class').getAttribute('aria-sort')).toBe('descending');
      expect(th(el, 'Note').getAttribute('aria-sort')).toBe('none');
      expect(names(el)).toEqual(['cog', 'bolt', 'person']);
    });

    it('only the headers the caller says are sortable are buttons', () => {
      const el = mountUi(DataTableHarness, {
        server: { applied: null, onSort: () => {} },
      });
      expect(th(el, 'Note').querySelector('button')).not.toBeNull();
      expect(th(el, 'Items').querySelector('button')).toBeNull();
      expect(th(el, 'Items').hasAttribute('aria-sort')).toBe(false);
    });
  });
});
