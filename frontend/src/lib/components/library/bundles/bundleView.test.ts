import { describe, expect, it } from 'vitest';
import { ICONS } from '$components/ui/iconRegistry';
import {
  badgeTitle,
  displayPath,
  editedFile,
  motionFile,
  roleLook,
} from '$components/library/bundles/bundleView';

const file = (role: string) => ({
  role,
  display_name: `${role}.x`,
  size_bytes: 1,
  format: 'X',
  path: `/f/${role}`,
});

describe('roleLook', () => {
  it('names every served role in words with an icon of the registry', () => {
    for (const role of ['motion', 'edited', 'recipe', 'raw', 'sidecar']) {
      const look = roleLook(role);
      expect(look.label).not.toBe('Other file');
      expect(look.icon in ICONS).toBe(true);
    }
  });
  it('falls back for a role it does not know', () => {
    expect(roleLook('mystery').label).toBe('Other file');
  });
});

describe('badgeTitle', () => {
  it('explains live, edited and raw and nothing else', () => {
    expect(badgeTitle('live')).toMatch(/Live Photo/);
    expect(badgeTitle('edited')).toMatch(/Edited/);
    expect(badgeTitle('raw')).toMatch(/RAW/);
    expect(badgeTitle('location')).toBeUndefined();
  });
});

describe('the served members', () => {
  const photo = { preview_url: '/p/preview', files: [file('motion'), file('edited')] };
  it('finds the motion and the edited file by role', () => {
    expect(motionFile(photo)?.path).toBe('/f/motion');
    expect(editedFile(photo)?.path).toBe('/f/edited');
    expect(motionFile({ files: [file('raw')] })).toBeUndefined();
  });
  it('shows the edited render first and the original on request', () => {
    expect(displayPath(photo, false)).toBe('/f/edited');
    expect(displayPath(photo, true)).toBe('/p/preview');
  });
  it('shows the preview when there is no edited render', () => {
    const plain = { preview_url: '/p/preview', files: [file('raw')] };
    expect(displayPath(plain, false)).toBe('/p/preview');
  });
});
