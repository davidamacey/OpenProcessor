import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_libraryRanking', () => ({
  getRanking: vi.fn(),
  patchRanking: vi.fn(),
}));
import { getRanking, patchRanking } from '$lib/api_libraryRanking';
import RankingSection from '$lib/components/library/calendar/RankingSection.svelte';
import { mountUi } from '$lib/test/mountUi';
import type { RankingStatus } from '$lib/library/wireStage0';

const status = (state: RankingStatus['state'], revision = 1): RankingStatus => ({
  state,
  state_word: `word-${state}`,
  reason: `reason-${state}`,
  numbers: [{ label: 'Decisions', value: '61' }],
  revision,
});
const q = (id: string) =>
  document.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`);

beforeEach(() => vi.mocked(patchRanking).mockReset());
afterEach(() => {
  document.body.textContent = '';
});

describe('RankingSection', () => {
  it('renders the served word, reason and numbers, and offers nothing when off', async () => {
    vi.mocked(getRanking).mockResolvedValue(status('off'));
    mountUi(RankingSection, {});
    await vi.waitFor(() => expect(q('ranking-reason')?.textContent).toBe('reason-off'));
    expect(document.body.textContent).toContain('word-off');
    expect(document.body.textContent).toContain('Decisions');
    expect(q('ranking-turn-on')).toBeNull();
    expect(q('ranking-reset')).toBeNull();
  });

  it('offers Turn on only when offered, against the revision on screen', async () => {
    vi.mocked(getRanking).mockResolvedValue(status('offered', 7));
    vi.mocked(patchRanking).mockResolvedValue(status('on', 8));
    mountUi(RankingSection, {});
    await vi.waitFor(() => expect(q('ranking-turn-on')).not.toBeNull());
    expect(q('ranking-reset')).toBeNull();
    q('ranking-turn-on')!.click();
    await vi.waitFor(() => expect(q('ranking-reset')).not.toBeNull());
    expect(patchRanking).toHaveBeenCalledWith({
      action: 'turn_on',
      expected_revision: 7,
    });
  });

  it('cannot be pressed twice while busy', async () => {
    vi.mocked(getRanking).mockResolvedValue(status('on', 3));
    let release: (s: RankingStatus) => void = () => {};
    vi.mocked(patchRanking).mockReturnValue(new Promise((r) => (release = r)));
    mountUi(RankingSection, {});
    await vi.waitFor(() => expect(q('ranking-reset')).not.toBeNull());
    q('ranking-reset')!.click();
    q('ranking-reset')!.click();
    expect(patchRanking).toHaveBeenCalledTimes(1);
    release(status('off', 4));
    await vi.waitFor(() => expect(q('ranking-reset')).toBeNull());
  });
});
