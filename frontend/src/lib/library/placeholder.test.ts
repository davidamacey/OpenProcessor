import { describe, expect, it } from 'vitest';
import { placeholderUrl } from '$lib/library/placeholder';

describe('placeholderUrl', () => {
  it('draws the served ThumbHash as a small picture', () => {
    expect(placeholderUrl('YJqGPQw7sFlslqhFafSE+Q6oJ1h2iHB2Rw==')).toMatch(
      /^data:image\/png;base64,/,
    );
  });

  it('has none without a hash or for one that does not decode', () => {
    expect(placeholderUrl(null)).toBeNull();
    expect(placeholderUrl('%%%')).toBeNull();
  });
});
