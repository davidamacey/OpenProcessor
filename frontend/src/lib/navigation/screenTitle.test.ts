import { describe, expect, it } from 'vitest';
import { screenTitle, SITE_NAME } from '$lib/navigation/screenTitle';

describe('screenTitle', () => {
  it('names a library screen after its sidebar entry', () => {
    expect(screenTitle('/p/a/library/backup', '/p/[project]/library/backup')).toBe(
      'Backup - Cropwright',
    );
    expect(screenTitle('/p/a/library/music', '/p/[project]/library/music')).toBe(
      'Music - Cropwright',
    );
  });

  it('names the pages below a list for what they are', () => {
    expect(
      screenTitle(
        '/p/a/library/memories/abc',
        '/p/[project]/library/memories/[memoryId]',
      ),
    ).toBe('Memory - Cropwright');
    expect(
      screenTitle('/p/a/library/photo/abc', '/p/[project]/library/photo/[photoId]'),
    ).toBe('Photo - Cropwright');
    expect(
      screenTitle('/p/a/library/events/e1', '/p/[project]/library/events/[eventId]'),
    ).toBe('Event - Cropwright');
  });

  it('names the pages outside the library', () => {
    expect(screenTitle('/account', '/account')).toBe('Account - Cropwright');
    expect(screenTitle('/admin/audit', '/admin/audit')).toBe('Audit log - Cropwright');
    expect(screenTitle('/login', '/login')).toBe('Sign in - Cropwright');
    expect(screenTitle('/connect/phone', '/connect/phone')).toBe(
      'Connect a phone - Cropwright',
    );
  });

  it('falls back to the site name for a route it does not know', () => {
    expect(screenTitle('/zzz', '/zzz')).toBe(SITE_NAME);
    expect(screenTitle('/x', null)).toBe(SITE_NAME);
  });
});
