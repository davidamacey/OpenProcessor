/**
 * The served words of text on an object: one read serves every screen, an id the answer lacks is
 * shown as its humanised id, and a failed read says why and is asked again.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { WORDS_FIXTURE } from './wordsFixture';
import { identityTextWords as words } from './wordsStore.svelte';

const api = vi.hoisted(() => ({ getIdentityTextWords: vi.fn() }));
vi.mock('$lib/api_identityText', () => api);

beforeEach(() => {
  vi.resetAllMocks();
  words.reset();
});

describe('the words store', () => {
  it('reads the words once however many screens ask, and serves them by id', async () => {
    api.getIdentityTextWords.mockResolvedValue(WORDS_FIXTURE);
    await Promise.all([words.ensure(), words.ensure()]);
    await words.ensure();
    expect(api.getIdentityTextWords).toHaveBeenCalledTimes(1);
    expect(words.ready).toBe(true);
    expect(words.mode('raw').label).toBe('Store the text');
    expect(words.match('fragment').label).toBe('Contains');
    expect(words.tier('partial').help).toBe('Some characters are uncertain.');
    expect(words.offSentence).toBe(WORDS_FIXTURE.off_sentence);
    expect(words.noPhotosSentence).toBe(WORDS_FIXTURE.no_photos_sentence);
  });

  it('shows an id the answer lacks as its humanised id, never hidden', async () => {
    api.getIdentityTextWords.mockResolvedValue(WORDS_FIXTURE);
    await words.ensure();
    expect(words.tier('very_sure')).toEqual({ label: 'Very sure', help: '' });
  });

  it('says why a read failed, and asks again the next time', async () => {
    api.getIdentityTextWords
      .mockRejectedValueOnce(new ApiError(500, '/x', { detail: 'Words are down.' }))
      .mockResolvedValueOnce(WORDS_FIXTURE);
    await words.ensure();
    expect(words.ready).toBe(false);
    expect(words.error).toContain('Words are down.');
    await words.ensure();
    expect(words.ready).toBe(true);
    expect(words.error).toBeNull();
  });
});
