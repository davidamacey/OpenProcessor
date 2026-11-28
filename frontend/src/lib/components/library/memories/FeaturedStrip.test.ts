import { describe, expect, it } from 'vitest';
import type { FeaturedPhoto } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import FeaturedStrip from './FeaturedStrip.svelte';

const photo = (id: string, years: number, alt: string): FeaturedPhoto => ({
  image_id: id,
  aspect: 1.5,
  thumbhash: null,
  thumbnail_url: `/t/${id}`,
  taken_local: null,
  favourite: false,
  pick: 'none',
  badges: [],
  alt,
  stack_size: null,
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
});
