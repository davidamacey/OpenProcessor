import { describe, expect, it } from 'vitest';
import { TEST_LIMITS } from '$lib/test/fixtures/projects';
import { breaksSlugRule, slugRule } from './slugRule';

describe('the rule of a project name in the address', () => {
  it('is said in words, never as the served pattern', () => {
    expect(slugRule(TEST_LIMITS)).toBe(
      '2 to 32 characters: lowercase letters, numbers and single hyphens, starting with a letter',
    );
  });

  it.each(['a', 'x'.repeat(33), 'Family', 'my photos', '2024', 'a--b', 'a-'])(
    'is broken by %j',
    (slug) => expect(breaksSlugRule(slug, TEST_LIMITS)).toBe(true),
  );

  it.each(['family', 'trip-2024'])('is kept by %j', (slug) =>
    expect(breaksSlugRule(slug, TEST_LIMITS)).toBe(false),
  );

  it('leaves a pattern this browser cannot read to the server', () => {
    expect(breaksSlugRule('Family', { ...TEST_LIMITS, slug_pattern: '(' })).toBe(false);
  });
});
