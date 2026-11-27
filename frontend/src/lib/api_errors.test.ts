import { describe, expect, it } from 'vitest';
import { ApiError, apiErrorText } from '$lib/api_errors';

describe('apiErrorText: network failures', () => {
  it.each([
    ['Chrome', 'Failed to fetch'],
    ['Firefox', 'NetworkError when attempting to fetch resource.'],
    ['Safari', 'Load failed'],
  ])('says the server could not be reached (%s)', (_browser, message) => {
    const text = apiErrorText(new TypeError(message));
    expect(text).toBe(
      'The server could not be reached. Check the connection and try again.',
    );
    expect(text).not.toContain(message);
  });

  it('keeps the served sentence of an API error', () => {
    const e = new ApiError(409, '/x', { detail: 'That name is taken.' });
    expect(apiErrorText(e)).toBe('That name is taken.');
  });

  it('keeps the message of other errors', () => {
    expect(apiErrorText(new Error('boom'))).toBe('boom');
  });
});
