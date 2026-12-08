import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_libraryRanking', () => ({
  getRanking: vi.fn(),
  patchRanking: vi.fn(),
}));
import { getRanking, patchRanking } from '$lib/api_libraryRanking';
import RankingSection from '$lib/components/library/calendar/RankingSection.svelte';
import { mountUi } from '$lib/test/mountUi';
import type { RankingStatus } from '$contracts/ts/libraryWire';

const status = (
  state: RankingStatus['state'],
  reason: string | null = null,
): RankingStatus => ({
  state,
  state_label: `word-of-${state}`,
  reason,
  n_decisions: 61,
  n_saved: 40,
  n_dismissed: 21,
  fitted_at: null,
  auc_fitted: null,
  auc_default: null,
  weights: {},
  default_weights: {},
  fitted_weights: null,
  kind_sentences: ['You saved 12 of 14 trips'],
});
const q = (id: string) =>
  document.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`);

beforeEach(() => vi.mocked(patchRanking).mockReset());
afterEach(() => {
  document.body.textContent = '';
});

describe('RankingSection', () => {
  it('renders the served word, reason and numbers, and offers nothing when off', async () => {
    vi.mocked(getRanking).mockResolvedValue(status('not_enough', 'reason-off'));
    mountUi(RankingSection, {});
    await vi.waitFor(() => expect(q('ranking-reason')?.textContent).toBe('reason-off'));
    expect(document.body.textContent).toContain('word-of-not_enough');
    expect(document.body.textContent).toContain('Decisions');
    expect(document.body.textContent).toContain('You saved 12 of 14 trips');
    expect(q('ranking-turn-on')).toBeNull();
    expect(q('ranking-reset')).toBeNull();
  });

  it('offers Turn on only when offered, with the state it asks for', async () => {
    vi.mocked(getRanking).mockResolvedValue(status('offered'));
    vi.mocked(patchRanking).mockResolvedValue(status('on'));
    mountUi(RankingSection, {});
    await vi.waitFor(() => expect(q('ranking-turn-on')).not.toBeNull());
    expect(q('ranking-reset')).toBeNull();
    q('ranking-turn-on')!.click();
    await vi.waitFor(() => expect(q('ranking-reset')).not.toBeNull());
    expect(patchRanking).toHaveBeenCalledWith({ state: 'on', reset: false });
  });

  it('a failed read names the section instead of "This did not load"', async () => {
    vi.mocked(getRanking).mockRejectedValue(new Error('down'));
    mountUi(RankingSection, {});
    await vi.waitFor(() =>
      expect(document.body.textContent).toContain('Memories that learn did not load'),
    );
    expect(document.body.textContent).not.toContain('This did not load');
  });

  it('cannot be pressed twice while busy', async () => {
    vi.mocked(getRanking).mockResolvedValue(status('on'));
    let release: (s: RankingStatus) => void = () => {};
    vi.mocked(patchRanking).mockReturnValue(new Promise((r) => (release = r)));
    mountUi(RankingSection, {});
    await vi.waitFor(() => expect(q('ranking-reset')).not.toBeNull());
    q('ranking-reset')!.click();
    q('ranking-reset')!.click();
    expect(patchRanking).toHaveBeenCalledTimes(1);
    release(status('off'));
    await vi.waitFor(() => expect(q('ranking-reset')).toBeNull());
  });
});
