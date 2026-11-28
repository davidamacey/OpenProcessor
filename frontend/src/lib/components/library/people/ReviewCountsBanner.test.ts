import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ReviewCounts } from '$contracts/ts/libraryWire';

vi.mock('$lib/api_libraryPeople', () => ({ getReviewCounts: vi.fn() }));
import { getReviewCounts } from '$lib/api_libraryPeople';
import ReviewCountsBanner from '$lib/components/library/people/ReviewCountsBanner.svelte';
import { mountUi } from '$lib/test/mountUi';

const counts = (over: Partial<ReviewCounts> = {}): ReviewCounts => ({
  unnamed_people: 18,
  unnamed_people_capped: false,
  unnamed_people_unknown: false,
  review_faces: 25,
  review_faces_capped: false,
  review_faces_unknown: false,
  unassigned_faces: 140,
  unassigned_faces_capped: false,
  unassigned_faces_unknown: false,
  ...over,
});

afterEach(() => {
  vi.mocked(getReviewCounts).mockReset();
});

async function mount(onshowunnamed = () => {}) {
  const host = mountUi(ReviewCountsBanner, { version: 0, onshowunnamed });
  await vi.waitFor(() =>
    expect(host.querySelector('[data-testid=review-loading]')).toBeNull(),
  );
  flushSync();
  return host;
}

describe('ReviewCountsBanner', () => {
  it('says the served counts of what waits, as the server gave them', async () => {
    vi.mocked(getReviewCounts).mockResolvedValue(counts());
    const host = await mount();
    expect(host.textContent).toContain('25 faces to review');
    expect(host.textContent).toContain('18 people to name');
  });

  it('writes a capped count with a plus and an unfinished count without a number', async () => {
    vi.mocked(getReviewCounts).mockResolvedValue(
      counts({
        review_faces: 10000,
        review_faces_capped: true,
        unnamed_people_unknown: true,
      }),
    );
    const host = await mount();
    expect(host.textContent).toContain('10,000+ faces to review');
    expect(host.textContent).not.toMatch(/\b18\b/);
    expect(host.textContent).toContain('Many people may need a name');
  });

  it('shows nothing when nothing waits', async () => {
    vi.mocked(getReviewCounts).mockResolvedValue(
      counts({ unnamed_people: 0, review_faces: 0 }),
    );
    const host = await mount();
    expect(host.querySelector('[data-testid=review-banner]')).toBeNull();
  });

  it('asks the screen to show the unnamed people', async () => {
    vi.mocked(getReviewCounts).mockResolvedValue(counts());
    const show = vi.fn();
    const host = await mount(show);
    host.querySelector<HTMLButtonElement>('[data-testid=review-show-unnamed]')!.click();
    expect(show).toHaveBeenCalledTimes(1);
  });

  it('says it could not read the counts and reads them again on Try again', async () => {
    vi.mocked(getReviewCounts).mockRejectedValueOnce(new Error('down'));
    const host = await mount();
    expect(host.textContent).toContain('could not be read');
    vi.mocked(getReviewCounts).mockResolvedValue(counts());
    host.querySelector<HTMLButtonElement>('[data-testid=review-retry]')!.click();
    await vi.waitFor(() => expect(host.textContent).toContain('25 faces to review'));
  });
});
