/** The one nav of the settings area: account, preferences, the project's sections, administration. */
import { describe, expect, it } from 'vitest';
import { hubCurrent, hubGroups } from '$lib/settings/hubNav';
import { sectionsFor } from '$lib/settings/settingsNav';

const library = sectionsFor('library');
const titles = (g: ReturnType<typeof hubGroups>) => g.map((x) => x.heading);
const items = (g: ReturnType<typeof hubGroups>) =>
  g.flatMap((x) => x.items.map((i) => i.label));

describe('hubGroups', () => {
  it('a member sees the account and the project sections, never the administration', () => {
    const g = hubGroups({ admin: false, slug: 'lib', sections: library, query: '' });
    expect(titles(g)[0]).toBe('Account');
    expect(titles(g)).not.toContain('Administration');
    expect(items(g)).toEqual(
      expect.arrayContaining(['Profile', 'Sign-in', 'Sessions', 'Keyboard shortcuts']),
    );
  });

  it('an administrator also has Users and Audit log, above the long project list', () => {
    const g = hubGroups({ admin: true, slug: 'lib', sections: library, query: '' });
    expect(titles(g).slice(0, 3)).toEqual(['Account', 'Preferences', 'Administration']);
    const admin = g.find((x) => x.heading === 'Administration')!;
    expect(admin.items.map((i) => [i.label, i.href])).toEqual([
      ['Users', '/admin/users'],
      ['Audit log', '/admin/audit'],
      ['Remote access', '/admin/remote-access'],
      ['Server settings', '/admin/settings'],
      ['Add a detector', '/admin/models'],
    ]);
  });

  it('keeps the existing addresses', () => {
    const g = hubGroups({ admin: false, slug: 'lib', sections: library, query: '' });
    const href = (label: string) =>
      g.flatMap((x) => x.items).find((i) => i.label === label)!.href;
    expect(href('Profile')).toBe('/account');
    expect(href('Sessions')).toBe('/account?tab=sessions');
    expect(href('Email')).toBe('/account?tab=email');
    expect(href('Groups')).toBe('/account?tab=groups');
    expect(href('Keyboard shortcuts')).toBe('/p/lib/settings/keyboard');
    expect(href('General')).toBe('/p/lib/settings');
  });

  it('with no project the project sections are absent, the account and administration stay', () => {
    const g = hubGroups({ admin: true, slug: null, sections: [], query: '' });
    expect(titles(g)).toEqual(['Account', 'Administration']);
  });

  it('the search filters every group and drops the empty ones', () => {
    const g = hubGroups({ admin: true, slug: 'lib', sections: library, query: 'audit' });
    expect(items(g)).toEqual(['Audit log']);
    expect(titles(g)).toEqual(['Administration']);
  });

  it('a member is never offered Add a detector', () => {
    const g = hubGroups({ admin: false, slug: 'lib', sections: library, query: '' });
    expect(items(g)).not.toContain('Add a detector');
  });

  it('a member is never offered Remote access', () => {
    const g = hubGroups({ admin: false, slug: 'lib', sections: library, query: '' });
    expect(items(g)).not.toContain('Remote access');
    expect(items(g)).toEqual(expect.arrayContaining(['Email', 'Groups']));
  });

  it('finds an account tab by its words', () => {
    const g = hubGroups({
      admin: false,
      slug: 'lib',
      sections: library,
      query: 'passkeys',
    });
    expect(items(g)).toEqual(['Sign-in']);
  });
});

describe('hubCurrent', () => {
  it.each([
    ['/account', '', 'account:profile'],
    ['/account', '?tab=sessions', 'account:sessions'],
    ['/account', '?tab=nonsense', 'account:profile'],
    ['/admin/users', '', 'admin:users'],
    ['/admin/audit', '', 'admin:audit'],
    ['/admin/remote-access', '', 'admin:remote-access'],
    ['/admin/settings', '', 'admin:settings'],
    ['/admin/models', '', 'admin:models'],
    ['/account', '?tab=email', 'account:email'],
    ['/account', '?tab=groups', 'account:groups'],
    ['/p/lib/settings', '', 'general'],
    ['/p/lib/settings/models/vlm/x', '', 'models'],
  ])('%s%s', (path, search, id) => expect(hubCurrent(path, search)).toBe(id));
});
