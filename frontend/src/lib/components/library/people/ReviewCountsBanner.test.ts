import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_libraryPeople', () => ({ getReviewCounts: vi.fn() }));
import { getReviewCounts } from '$lib/api_libraryPeople';
import ReviewCountsBanner from '$lib/components/library/people/ReviewCountsBanner.svelte';
import { reviewCounts } from '$lib/test/fixtures/libraryWire';
import { mountUi } from '$lib/test/mountUi';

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
    vi.mocked(getReviewCounts).mockResolvedValue(reviewCounts());
    const host = await mount();
    expect(host.textContent).toContain('25 faces to review');
    expect(host.textContent).toContain('18 people to name');
  });

  it('writes a capped count with a plus and an unfinished count without a number', async () => {
    vi.mocked(getReviewCounts).mockResolvedValue(
      reviewCounts({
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
      reviewCounts({ unnamed_people: 0, review_faces: 0 }),
    );
    const host = await mount();
    expect(host.querySelector('[data-testid=review-banner]')).toBeNull();
  });

  it('asks the screen to show the unnamed people', async () => {
    vi.mocked(getReviewCounts).mockResolvedValue(reviewCounts());
    const show = vi.fn();
    const host = await mount(show);
    host.querySelector<HTMLButtonElement>('[data-testid=review-show-unnamed]')!.click();
    expect(show).toHaveBeenCalledTimes(1);
  });

  it('links the faces to review to the review of the person the server named', async () => {
    vi.mocked(getReviewCounts).mockResolvedValue(
      reviewCounts({ review_person_id: 'p-7' }),
    );
    const host = await mount();
    const link = host.querySelector<HTMLAnchorElement>('[data-testid=review-open]')!;
    expect(link.getAttribute('href')).toMatch(/\/library\/people\/p-7\/review$/);
    expect(link.textContent).toContain('Review these faces');
  });

  it('has no review link while the server names no person to review', async () => {
    vi.mocked(getReviewCounts).mockResolvedValue(
      reviewCounts({ review_person_id: null }),
    );
    const host = await mount();
    expect(host.querySelector('[data-testid=review-open]')).toBeNull();
  });

  it('says it could not read the counts and reads them again on Try again', async () => {
    vi.mocked(getReviewCounts).mockRejectedValueOnce(new Error('down'));
    const host = await mount();
    expect(host.textContent).toContain('could not be read');
    vi.mocked(getReviewCounts).mockResolvedValue(reviewCounts());
    host.querySelector<HTMLButtonElement>('[data-testid=review-retry]')!.click();
    await vi.waitFor(() => expect(host.textContent).toContain('25 faces to review'));
  });
});
