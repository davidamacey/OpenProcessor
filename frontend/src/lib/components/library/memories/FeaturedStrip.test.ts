import { describe, expect, it } from 'vitest';
import type { FeaturedPhoto } from '$contracts/ts/libraryWire';
import { photoTile } from '$lib/test/fixtures/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import FeaturedStrip from './FeaturedStrip.svelte';

const photo = (id: string, years: number, alt: string): FeaturedPhoto => ({
  ...photoTile(id, { alt }),
  years_ago: years,
});

describe('FeaturedStrip', () => {
  it('names each link with the years and the photo, so "6 years ago" is not the whole name', () => {
    const el = mountUi(FeaturedStrip, {
      photos: [
        photo('a', 6, 'Photo of May 15, 2020 at 10:04:09 AM'),
        photo('b', 6, 'Photo of May 15, 2020 at 3:12:30 PM'),
      ],
    });
    const names = [...el.querySelectorAll('[data-testid="featured-photo"]')].map((a) =>
      a.getAttribute('aria-label'),
    );
    expect(names).toEqual([
      '6 years ago: Photo of May 15, 2020 at 10:04:09 AM',
      '6 years ago: Photo of May 15, 2020 at 3:12:30 PM',
    ]);
  });

  it('draws the served blur on a featured photo, and covers one whose boxes are pending', () => {
    const covered = {
      ...photo('a', 1, 'A'),
      redact: [{ kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.4] }],
    };
    const waiting = { ...photo('b', 1, 'B'), redact_pending: true };
    const el = mountUi(FeaturedStrip, { photos: [covered, waiting] });
    const links = [...el.querySelectorAll('[data-testid="featured-photo"]')];
    expect(links[0]!.querySelector('[data-testid="redact-box"]')).not.toBeNull();
    expect(links[0]!.querySelector('[data-testid="redact-pending"]')).toBeNull();
    expect(links[1]!.querySelector('[data-testid="redact-pending"]')).not.toBeNull();
  });
});
