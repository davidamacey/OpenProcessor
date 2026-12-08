import { describe, expect, it } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { encoderMismatchMessage } from './encoderMismatch';

const conflict = (error: string, status = 409) =>
  new ApiError(status, '/x', { detail: { error, message: 'Served words.' } });

describe('encoderMismatchMessage', () => {
  it('returns the served message of a 409 encoder_mismatch', () => {
    expect(encoderMismatchMessage(conflict('encoder_mismatch'))).toBe('Served words.');
  });
  it('is null for other codes, other statuses and other errors', () => {
    expect(encoderMismatchMessage(conflict('geometry_conflict'))).toBeNull();
    expect(encoderMismatchMessage(conflict('encoder_mismatch', 422))).toBeNull();
    expect(encoderMismatchMessage(new Error('x'))).toBeNull();
  });
});
