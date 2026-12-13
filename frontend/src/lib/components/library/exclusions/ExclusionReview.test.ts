/**
 * The review of a rule's candidates draws the photo with the blur or cover the server served for
 * it, and covers the whole picture while the server says its boxes are pending.
 */
import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { ExclusionCandidatePhoto } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({
  getExclusion: vi.fn(),
  getExclusionCandidates: vi.fn(),
  getExclusions: vi.fn(),
}));
vi.mock('$lib/api_libraryExclusions', () => api);
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
import ExclusionReview from './ExclusionReview.svelte';

const photo = (over: Partial<ExclusionCandidatePhoto> = {}): ExclusionCandidatePhoto =>
  ({
    image_id: 'p1',
    thumbnail_url: '/t/p1',
    alt: 'A photo',
    aspect: 1.5,
    redact: [],
    redact_pending: false,
    ...over,
  }) as ExclusionCandidatePhoto;

async function open(first: ExclusionCandidatePhoto): Promise<HTMLElement> {
  api.getExclusion.mockResolvedValue({ subject_label: 'Ana' });
  api.getExclusions.mockResolvedValue({ options: {}, rules: [] });
  api.getExclusionCandidates.mockResolvedValue({
    next_cursor: null,
    total: 1,
    total_capped: false,
    total_unknown: false,
    photos: [first],
  });
  const el = mountUi(ExclusionReview, { ruleId: 'r1' });
  await vi.waitFor(() =>
    expect(el.querySelector('[data-testid=review-photo]')).not.toBeNull(),
  );
  flushSync();
  return el;
}

beforeEach(() => vi.resetAllMocks());

describe('ExclusionReview redaction', () => {
  it('draws the served blur over the photo under review', async () => {
    const el = await open(
      photo({ redact: [{ kind: 'face', style: 'blur', box: [0.1, 0.1, 0.4, 0.5] }] }),
    );
    expect(el.querySelector('[data-testid=redact-box]')?.getAttribute('data-style')).toBe(
      'blur',
    );
  });

  it('covers a photo whose boxes are pending', async () => {
    const el = await open(photo({ redact_pending: true }));
    expect(el.querySelector('[data-testid=redact-pending]')).not.toBeNull();
  });
});
