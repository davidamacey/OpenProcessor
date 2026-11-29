import { describe, expect, it } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { facesOffMessage } from '$lib/components/library/people/facesOff';

const refusal = (error: string, message: string) =>
  new ApiError(409, '/people', { detail: { error, message } });

describe('facesOffMessage', () => {
  it('gives the served sentence of the faces_off refusal', () => {
    expect(
      facesOffMessage(refusal('faces_off', 'Face recognition is off for this library.')),
    ).toBe('Face recognition is off for this library.');
  });

  it('is null for any other refusal or error', () => {
    expect(facesOffMessage(refusal('revision_conflict', 'Changed.'))).toBeNull();
    expect(
      facesOffMessage(new ApiError(409, '/people', { detail: 'Changed.' })),
    ).toBeNull();
    expect(facesOffMessage(new Error('down'))).toBeNull();
    expect(facesOffMessage(null)).toBeNull();
  });
});
