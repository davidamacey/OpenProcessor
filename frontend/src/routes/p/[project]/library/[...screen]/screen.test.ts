import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import Page from './+page.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/state', async () => await import('$lib/test/pageState.svelte'));

describe('the library address that is no screen', () => {
  it('says there is no page, with the way back, and never promises a screen to come', () => {
    const el = mountUi(Page);
    expect(el.querySelector('[data-testid="empty-state"]')!.textContent).toContain(
      'There is no library page here',
    );
    expect(el.textContent).not.toContain('Coming in a later update');
  });
});
