import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import PagedFrameProbe from '$lib/test/PagedFrameProbe.svelte';
import { PagedList } from './pagedList.svelte';

const sentinels = stubSentinels();
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`);

describe('PagedFrame reads the next page by itself', () => {
  it('has no button, reads one page at a time and keeps the rows when a page fails', async () => {
    let release: (v: { rows: string[]; next_cursor: string | null }) => void = () => {};
    const fetchPage = vi
      .fn()
      .mockResolvedValueOnce({ rows: ['a'], next_cursor: 'c2' })
      .mockImplementationOnce(() => new Promise((r) => (release = r)));
    const list = new PagedList<string, { rows: string[]; next_cursor: string | null }>(
      fetchPage,
      (p) => p.rows,
    );
    await list.load();
    const el = mountUi(PagedFrameProbe, { list });
    expect(el.querySelector('button')).toBeNull();
    expect(q(el, 'list-more')).not.toBeNull();
    sentinels.enter();
    sentinels.enter();
    expect(fetchPage).toHaveBeenCalledTimes(2);
    release({ rows: ['b'], next_cursor: 'c3' });
    await vi.waitFor(() => expect(list.items).toEqual(['a', 'b']));
    fetchPage.mockRejectedValueOnce(new Error('down'));
    await list.more();
    expect(list.items).toEqual(['a', 'b']);
    expect(list.status).toBe('ready');
    expect(list.moreError).not.toBeNull();
  });
});
