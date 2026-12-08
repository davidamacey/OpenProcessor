/**
 * The settings area's way out: it goes to the page the person came from, found from the one
 * navigation that entered the area, and to the library home when there was none.
 */
import { beforeEach, describe, expect, it } from 'vitest';
import {
  closeTarget,
  isHubPath,
  noteHubNavigation,
  originLabel,
  settleHubOrigin,
} from '$lib/settings/hubOrigin';

const url = (p: string) => new URL(`http://x${p}`);

beforeEach(() => sessionStorage.clear());

describe('isHubPath', () => {
  it.each([
    ['/account', true],
    ['/admin/users', true],
    ['/admin/audit', true],
    ['/p/demo/settings', true],
    ['/p/demo/settings/models/vlm/x', true],
    ['/p/demo/library', false],
    ['/p/demo/settingsfoo', false],
    ['/projects', false],
    ['/shared', false],
  ])('%s', (path, expected) => expect(isHubPath(path)).toBe(expected));
});

describe('closeTarget', () => {
  it('falls back to the given home when nothing was recorded', () => {
    expect(closeTarget('/p/lib/library')).toBe('/p/lib/library');
  });

  it('returns the page the person entered from, with its query', () => {
    noteHubNavigation(url('/p/lib/library/albums?order=asc'), url('/account'));
    expect(closeTarget('/p/lib/library')).toBe('/p/lib/library/albums?order=asc');
  });

  it('moving inside the area keeps the first origin (a tab change is not a way in)', () => {
    noteHubNavigation(url('/p/lib/library/albums'), url('/account'));
    noteHubNavigation(url('/account'), url('/account?tab=sessions'));
    noteHubNavigation(url('/account?tab=sessions'), url('/admin/users'));
    expect(closeTarget('/p/lib/library')).toBe('/p/lib/library/albums');
  });

  it('a second visit replaces the origin', () => {
    noteHubNavigation(url('/p/lib/library/albums'), url('/account'));
    noteHubNavigation(url('/account'), url('/p/lib/library/people'));
    noteHubNavigation(url('/p/lib/library/people'), url('/p/lib/settings'));
    expect(closeTarget('/p/lib/library')).toBe('/p/lib/library/people');
  });

  it('is forgotten once the person has left the area', () => {
    noteHubNavigation(url('/p/lib/library/albums'), url('/account'));
    noteHubNavigation(url('/account'), url('/p/lib/library'));
    settleHubOrigin(url('/p/lib/library'));
    expect(closeTarget('/p/other/library')).toBe('/p/other/library');
  });

  it('a navigation that did not finish outside the area keeps it', () => {
    noteHubNavigation(url('/p/lib/library/albums'), url('/account'));
    noteHubNavigation(url('/account'), url('/p/lib/library'));
    settleHubOrigin(url('/account?tab=sessions'));
    expect(closeTarget('/p/other/library')).toBe('/p/lib/library/albums');
  });

  it('survives a reload (kept for the tab)', () => {
    noteHubNavigation(url('/p/lib/library/albums'), url('/account'));
    expect(sessionStorage.length).toBe(1);
    expect(closeTarget('/p/lib/library')).toBe('/p/lib/library/albums');
  });

  it.each(['/login?return_to=%2Faccount', '/setup/abc', '/', '/connect/phone'])(
    'never goes back to %s (a dead end or a redirect)',
    (from) => {
      noteHubNavigation(url(from), url('/account'));
      expect(closeTarget('/p/lib/library')).toBe('/p/lib/library');
    },
  );

  it('a first load (no page before) records nothing', () => {
    noteHubNavigation(null, url('/account'));
    expect(closeTarget('/p/lib/library')).toBe('/p/lib/library');
  });
});

describe('originLabel', () => {
  it('names where the control goes', () => {
    expect(originLabel('/p/lib/library/albums', 'library')).toBe('Library');
    expect(originLabel('/p/ws/workspace', 'workspace')).toBe('Workspace');
    expect(originLabel('/projects', 'library')).toBe('Projects');
    expect(originLabel('/shared', 'library')).toBe('Shared with me');
    expect(originLabel(null, 'library')).toBe('Library');
  });
});
