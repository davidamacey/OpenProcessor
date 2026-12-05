import { describe, expect, it, vi } from 'vitest';
import { flushSync, mount, tick, unmount } from 'svelte';
import { laidOut, VIEWPORT } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import { keyboardStore } from '$stores/keyboard.svelte';
import { layoutCache } from '$lib/listCache';
import Harness from './VirtualListHarness.test.svelte';
import type VirtualList from './VirtualList.svelte';

laidOut();

async function settle(): Promise<void> {
  for (let i = 0; i < 5; i++) {
    await tick();
    await Promise.resolve();
    flushSync();
  }
}
/** A mount the test unmounts itself: leaving a screen is what keeps its list for Back. */
function mountAlone(props: Record<string, unknown>) {
  const host = document.createElement('div');
  document.body.appendChild(host);
  const instance = mount(Harness, { target: host, props: props as never });
  flushSync();
  return {
    host,
    unmount: () => {
      unmount(instance);
      host.remove();
    },
  };
}
const cells = (host: HTMLElement) => host.querySelectorAll('[data-testid="cell"]');

describe('VirtualList', () => {
  it('keeps the page to a few rows however long the list is', async () => {
    const host = mountUi(Harness, { count: 5000 });
    await settle();
    const drawn = cells(host).length;
    expect(drawn).toBeGreaterThan(0);
    expect(drawn).toBeLessThan(40);
  });

  it('packs tiles into as many columns as the measured width holds', async () => {
    const host = mountUi(Harness, { count: 5000, grid: true });
    await settle();
    // 800 wide, 190 minimum, 10 gap: 4 columns.
    const row = host.querySelector<HTMLElement>('[style*="grid-template-columns"]')!;
    expect(row.style.gridTemplateColumns).toMatch(/^repeat\(4,/);
    expect(row.querySelectorAll('[data-testid="cell"]').length).toBe(4);
    expect(cells(host).length).toBeLessThan(120);
  });

  it('is a feed, whose items say where they stand in the whole list', async () => {
    const host = mountUi(Harness, { count: 3000, total: 3000, busy: true });
    await settle();
    const feed = host.querySelector('[role="feed"]')!;
    expect(feed.getAttribute('aria-label')).toBe('Numbers');
    expect(feed.getAttribute('aria-busy')).toBe('true');
    const second = feed.querySelectorAll('[role="article"]')[1]!;
    expect(second.getAttribute('aria-posinset')).toBe('2');
    expect(second.getAttribute('aria-setsize')).toBe('3000');
  });

  it('says -1 for the size of a list whose total is not known', async () => {
    const host = mountUi(Harness, { count: 50 });
    await settle();
    const first = host.querySelector('[role="article"]')!;
    expect(first.getAttribute('aria-setsize')).toBe('-1');
    expect(host.querySelector('[role="feed"]')!.getAttribute('aria-busy')).toBe('false');
  });

  it('keeps the row that holds the focus when it is scrolled far away', async () => {
    const host = mountUi(Harness, { count: 5000 });
    await settle();
    const link = host.querySelector<HTMLElement>('button[data-n="0"]')!;
    link.focus();
    await settle();
    const scroller = host.querySelector<HTMLElement>('[data-testid="scroller"]')!;
    scroller.scrollTop = 100_000;
    scroller.dispatchEvent(new Event('scroll'));
    await settle();
    expect(host.querySelector('button[data-n="0"]')).toBe(link);
    expect(document.activeElement).toBe(link);
  });

  it('draws the row of an item it is told to scroll to', async () => {
    let list: VirtualList<number> | undefined;
    const host = mountUi(Harness, {
      count: 5000,
      onlist: (l: VirtualList<number>) => (list = l),
    });
    await settle();
    expect(host.querySelector('button[data-n="3000"]')).toBeNull();
    list!.scrollToItem(3000, 'start');
    await settle();
    expect(host.querySelector('button[data-n="3000"]')).not.toBeNull();
    expect(host.querySelector('button[data-n="0"]')).toBeNull();
  });

  it('moves the focus to the next and previous item on Page Down and Page Up', async () => {
    const host = mountUi(Harness, { count: 200 });
    await settle();
    host.querySelector<HTMLElement>('button[data-n="4"]')!.focus();
    const press = (key: string) =>
      window.dispatchEvent(
        new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }),
      );
    press('PageDown');
    await settle();
    expect(document.activeElement?.getAttribute('data-n')).toBe('5');
    press('PageUp');
    press('PageUp');
    await settle();
    expect(document.activeElement?.getAttribute('data-n')).toBe('3');
  });

  it('leaves Page Down to the browser when the focus is not in the feed', async () => {
    mountUi(Harness, { count: 20 });
    await settle();
    (document.activeElement as HTMLElement | null)?.blur();
    const event = new KeyboardEvent('keydown', {
      key: 'PageDown',
      bubbles: true,
      cancelable: true,
    });
    window.dispatchEvent(event);
    expect(event.defaultPrevented).toBe(false);
  });

  it('adds no keydown listener of its own', async () => {
    const add = vi.spyOn(window, 'addEventListener');
    const addDoc = vi.spyOn(document, 'addEventListener');
    mountUi(Harness, { count: 20 });
    await settle();
    expect(add.mock.calls.filter(([type]) => type === 'keydown')).toEqual([]);
    expect(addDoc.mock.calls.filter(([type]) => type === 'keydown')).toEqual([]);
  });

  it('puts its keys back when the feed goes', async () => {
    const before = keyboardStore.shortcutsForCurrentScope().length;
    const { unmount } = mountAlone({ count: 20 });
    await settle();
    expect(keyboardStore.shortcutsForCurrentScope().length).toBe(before + 2);
    unmount();
    expect(keyboardStore.shortcutsForCurrentScope().length).toBe(before);
  });

  it('keeps what it measured and where it was left for Back', async () => {
    layoutCache.clear();
    let left: number | null = null;
    const kept = {
      keptKey: 'k|numbers|',
      restoredScroll: null as number | null,
      remember(top: number) {
        left = top;
      },
    };
    const { host, unmount } = mountAlone({ count: 400, kept });
    await settle();
    const scroller = host.querySelector<HTMLElement>('[data-testid="scroller"]')!;
    scroller.scrollTop = 1200;
    scroller.dispatchEvent(new Event('scroll'));
    await settle();
    unmount();
    expect(left).toBe(1200);
    const entry = layoutCache.get('k|numbers|');
    expect(entry?.rows).toBe(400);
    expect(entry?.width).toBe(VIEWPORT.width);
  });

  it('scrolls to the position a restored list was left at', async () => {
    const kept = { keptKey: null, restoredScroll: 900, remember: () => {} };
    const { host } = mountAlone({ count: 400, kept });
    await settle();
    // Rows laid out: the scroller can scroll that far.
    const scroller = host.querySelector<HTMLElement>('[data-testid="scroller"]')!;
    await vi.waitFor(() => expect(scroller.scrollTop).toBe(900));
  });
});
