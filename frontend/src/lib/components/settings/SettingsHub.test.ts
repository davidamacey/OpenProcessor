/**
 * The one settings layout: the same nav and the same close control on every screen, the account
 * and administrator entries by role, and below md a list that opens one section.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi, snip } from '$lib/test/mountUi';

const state = vi.hoisted(() => ({
  page: {
    url: new URL('http://x/account'),
    data: {} as Record<string, unknown>,
  },
}));
vi.mock('$app/state', () => state);
vi.mock('$lib/projectPaths', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/projectPaths')>('$lib/projectPaths');
  return {
    ...actual,
    projectHref: (path: string, slug = 'demo') => `/p/${slug}${path}`,
  };
});

const { default: SettingsHub } = await import('./SettingsHub.svelte');
const { projectsStore } = await import('$stores/projects.svelte');
const { noteHubNavigation } = await import('$lib/settings/hubOrigin');

const admin = { user: { display_name: 'Sam', role: 'admin', role_label: 'Owner' } };
const member = { user: { display_name: 'Ben', role: 'user', role_label: 'Member' } };

function at(path: string, session = member): void {
  state.page.url = new URL(`http://x${path}`);
  state.page.data = { session };
}

function mount(): HTMLElement {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => new Response('{}', { status: 404 })),
  );
  return mountUi(SettingsHub, { children: snip('<p data-testid="detail">detail</p>') });
}

const navLabels = (el: HTMLElement) =>
  [...el.querySelectorAll('[data-testid="sidebar-nav"] a')].map((a) =>
    a.textContent?.trim(),
  );

beforeEach(() => {
  sessionStorage.clear();
  projectsStore.current = { slug: 'demo', kind: 'library', selectable: true } as never;
});
afterEach(() => {
  projectsStore.reset();
  vi.unstubAllGlobals();
});

describe('SettingsHub on a wide screen', () => {
  it('shows the account, the preferences and the project sections to a member', () => {
    at('/account');
    const labels = navLabels(mount());
    expect(labels).toEqual(
      expect.arrayContaining(['Profile', 'Sessions', 'Keyboard shortcuts', 'General']),
    );
    expect(labels).toEqual(expect.arrayContaining(['Email', 'Groups']));
    expect(labels).not.toContain('Users');
    expect(labels).not.toContain('Remote access');
  });

  it('adds Users and Audit log for an administrator, the same nav on every screen', () => {
    at('/admin/users', admin);
    const fromAdmin = navLabels(mount());
    expect(fromAdmin).toEqual(
      expect.arrayContaining(['Users', 'Audit log', 'Remote access']),
    );
    document.body.innerHTML = '';
    at('/p/demo/settings/keyboard', admin);
    expect(navLabels(mount())).toEqual(fromAdmin);
  });

  it('marks the open section', () => {
    at('/account?tab=sessions');
    const el = mount();
    expect(el.querySelector('a[aria-current="page"]')?.textContent).toContain('Sessions');
    expect(el.querySelector('[data-testid="detail"]')).not.toBeNull();
  });

  it('closes to the page the person came from', () => {
    noteHubNavigation(
      new URL('http://x/p/demo/library/albums?order=asc'),
      new URL('http://x/account'),
    );
    at('/account?tab=sessions');
    const back = mount().querySelector<HTMLAnchorElement>(
      '[data-testid="settings-back"]',
    )!;
    expect(back.getAttribute('href')).toBe('/p/demo/library/albums?order=asc');
    expect(back.getAttribute('aria-label')).toBe('Back to Library');
  });

  it('closes to the library home when there is no origin, never to /', () => {
    at('/admin/audit', admin);
    const back = mount().querySelector<HTMLAnchorElement>(
      '[data-testid="settings-back"]',
    )!;
    expect(back.getAttribute('href')).toBe('/p/demo/library');
  });

  it('the close control is exact: a click does not step through browser history', () => {
    noteHubNavigation(new URL('http://x/p/demo/library'), new URL('http://x/account'));
    at('/account');
    const back = mount().querySelector<HTMLAnchorElement>(
      '[data-testid="settings-back"]',
    )!;
    const spy = vi.spyOn(history, 'back').mockImplementation(() => {});
    const e = new MouseEvent('click', { button: 0, bubbles: true, cancelable: true });
    back.dispatchEvent(e);
    expect(spy).not.toHaveBeenCalled();
    expect(e.defaultPrevented).toBe(false);
  });
});

describe('SettingsHub on a phone', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'matchMedia',
      (q: string) =>
        ({
          matches: false,
          media: q,
          addEventListener: () => {},
          removeEventListener: () => {},
        }) as unknown as MediaQueryList,
    );
  });

  it('opens on the section, with a control back to the list instead of the sidebar', () => {
    at('/account?tab=sessions');
    const el = mount();
    expect(el.querySelector('[data-testid="detail"]')).not.toBeNull();
    expect(el.querySelector('[data-testid="sidebar-nav"]')).toBeNull();
    expect(
      el.querySelector('[data-testid="settings-to-list"]')!.getAttribute('href'),
    ).toBe('/account?menu');
  });

  it('shows the section list, without the section, at ?menu', () => {
    at('/account?menu');
    const el = mount();
    flushSync();
    expect(el.querySelector('[data-testid="detail"]')).toBeNull();
    const rows = [...el.querySelectorAll('[data-testid="settings-list"] a')];
    expect(rows.map((a) => a.textContent?.trim())).toContain('Sessions');
    expect(
      rows.find((a) => a.textContent?.includes('Sessions'))!.getAttribute('href'),
    ).toBe('/account?tab=sessions');
    expect(el.querySelector('[data-testid="settings-back"]')).not.toBeNull();
  });
});
