import { describe, expect, it } from 'vitest';
import { isAdminSession } from '$lib/settings/sessionRole';

const session = (role: string) => ({ session: { user: { role } } });

describe('isAdminSession', () => {
  it('is true for the served role admin only', () => {
    expect(isAdminSession(session('admin'))).toBe(true);
    expect(isAdminSession(session('member'))).toBe(false);
  });

  it('is false with no session or no data', () => {
    expect(isAdminSession({ session: null })).toBe(false);
    expect(isAdminSession({})).toBe(false);
    expect(isAdminSession(undefined)).toBe(false);
  });
});
