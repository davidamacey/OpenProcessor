import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';

const nav = vi.hoisted(() => ({ goto: vi.fn() }));
vi.mock('$app/state', async () => await import('$lib/test/pageState.svelte'));
vi.mock('$app/navigation', () => ({ goto: nav.goto }));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/projectPaths', () => ({ projectHref: (p: string) => `/p/default${p}` }));

import { visit } from '$lib/test/pageState.svelte';
import { createWorkspaceController } from '$lib/workspace/workspaceController.svelte';
import { reviewTabsVocabularyStore } from '$stores/reviewTabsVocabulary.svelte';
import { createReviewTabsController } from './reviewTabsController.svelte';

beforeEach(() => {
  nav.goto.mockReset().mockResolvedValue(undefined);
  reviewTabsVocabularyStore.loaded = true;
  reviewTabsVocabularyStore.defaultTab = 'check_machine';
});
afterEach(() => reviewTabsVocabularyStore.resetForProjectChange());

describe('real workspace controller', () => {
  it('writes the served default queue into the URL', () => {
    visit('/p/default/workspace?view=review');
    const cleanup = $effect.root(() => {
      const ws = createWorkspaceController();
      createReviewTabsController(ws);
      flushSync();
      expect(nav.goto).toHaveBeenCalledTimes(1);
      expect(nav.goto.mock.calls[0]![0]).toContain('queue=check_machine');
    });
    cleanup();
  });
});
