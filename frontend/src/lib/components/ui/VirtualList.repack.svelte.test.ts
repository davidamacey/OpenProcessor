import { describe, expect, it, vi } from 'vitest';
import { laidOut, settle } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import Harness from './VirtualListHarness.test.svelte';
import type VirtualList from './VirtualList.svelte';

laidOut();

describe('VirtualList when the tile size changes', () => {
  it('repacks into more or fewer columns without remounting the list', async () => {
    const props = $state({ count: 5000, grid: true, min: 190 });
    const host = mountUi(Harness, props);
    await settle();
    const columns = () =>
      host
        .querySelector<HTMLElement>('[style*="grid-template-columns"]')!
        .style.gridTemplateColumns.match(/repeat\((\d+),/)![1];
    expect(columns()).toBe('4');
    const feed = host.querySelector('[role="feed"]');
    props.min = 100;
    await settle();
    expect(columns()).toBe('7');
    expect(host.querySelector('[role="feed"]')).toBe(feed);
    props.min = 380;
    await settle();
    expect(columns()).toBe('2');
    expect(host.querySelector('[role="feed"]')).toBe(feed);
  });

  it('keeps the item that was at the top on screen after a repack', async () => {
    // jsdom lays nothing out: the tile of item n ends 10 px below the top for n = 2000, and above
    // the top for every item before it.
    const rect = Element.prototype.getBoundingClientRect;
    vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (
      this: Element,
    ) {
      const n = (this as HTMLElement).dataset?.n;
      if (n === undefined) return rect.call(this);
      const bottom = (Number(n) - 2000) * 10 + 10;
      return {
        top: bottom - 10,
        bottom,
        left: 0,
        right: 0,
        width: 0,
        height: 10,
      } as DOMRect;
    });
    let list!: VirtualList<number>;
    const props = $state({
      count: 5000,
      grid: true,
      min: 190,
      onlist: (l: VirtualList<number>) => (list = l),
    });
    const host = mountUi(Harness, props);
    await settle();
    list.scrollToItem(2000, 'start');
    await settle();
    expect(host.querySelector('button[data-n="2000"]')).not.toBeNull();
    props.min = 100;
    await settle();
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    await settle();
    expect(host.querySelector('button[data-n="2000"]')).not.toBeNull();
  });
});
