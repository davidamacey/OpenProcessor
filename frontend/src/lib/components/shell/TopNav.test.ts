import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { setCrumbName } from '$stores/crumbName.svelte';
import { curationSettingsStore } from '$stores/curationSettings.svelte';
import { healthStore } from '$stores/health.svelte';

const state = vi.hoisted(() => ({
  page: { url: new URL('http://x/p/default/dashboard') },
}));
vi.mock('$app/state', () => state);

vi.mock('$lib/api_capabilities', () => ({
  getCapabilities: vi.fn().mockRejectedValue(new Error('off')),
}));

import TopNav from './TopNav.svelte';
import { capabilitiesStore } from '$stores/capabilities.svelte';
import { testCapabilities } from '$lib/test/fixtures/capabilities';

function render(path: string): HTMLElement {
  state.page.url = new URL(`http://x${path}`);
  return mountUi(TopNav, { apiBase: '', appName: 'Cropwright', appBadge: 'CW' });
}
const primary = (el: HTMLElement) => el.querySelector('[data-testid="primary-nav"]')!;

beforeEach(() => {
  curationSettingsStore.loaded = true; // ResourcesMenu's init() is then a no-op: no request
});

describe('TopNav', () => {
  it('is a 48px bar on the nav surface with elevation 2 and a backdrop blur', () => {
    const header = render('/p/default/dashboard').querySelector('header')!;
    expect(header.className).toContain('h-12');
    expect(header.className).toContain('bg-surface-nav');
    expect(header.className).toContain('shadow-e2');
    expect(header.className).toContain('backdrop-blur');
  });

  it('opens the About dialog outside the blurred header so it is centered in the viewport', () => {
    const el = render('/p/default/dashboard');
    (
      el.querySelector('button[aria-label="About Cropwright"]') as HTMLButtonElement
    ).click();
    flushSync();
    const dialog = document.querySelector(
      '[role="dialog"][aria-label="About Cropwright"]',
    )!;
    expect(dialog).not.toBeNull();
    // A backdrop-filter ancestor is the containing block of a fixed descendant (MDN).
    for (let n: Element | null = dialog; n; n = n.parentElement) {
      expect(n.tagName === 'HEADER' || /backdrop-blur/.test(n.className)).toBe(false);
    }
  });

  it('the app-name link is a 24px target and the menu button a tooltipped icon', () => {
    const el = render('/p/default/dashboard');
    const name = [...el.querySelectorAll('a')].find(
      (a) => a.textContent!.trim() === 'Cropwright',
    )!;
    expect(name.className).toContain('min-h-6');
    expect(name.className).toContain('items-center');
    expect(el.querySelector('[data-testid="nav-open"]')!.getAttribute('title')).toBe(
      'Open navigation',
    );
  });

  it('orders the nav as the loop: Dashboard, Data, Workspace, Data quality, Model, Settings', () => {
    const nav = primary(render('/p/default/dashboard'));
    const links = [...nav.querySelectorAll('a')].map((a) => a.textContent!.trim());
    expect(links).toEqual(['Dashboard', 'Workspace', 'Data quality', 'Settings']);
    const menus = [...nav.querySelectorAll('button[aria-haspopup]')].map((b) =>
      b.textContent!.trim(),
    );
    expect(menus).toEqual(['Data', 'Training']);
    const order = [...nav.children].map((n) => n.textContent!.trim());
    expect(order).toEqual([
      'Dashboard',
      'Data',
      'Workspace',
      'Data quality',
      'Training',
      'Settings',
    ]);
  });

  it('a menu lists its pages as links to the project paths', () => {
    const nav = primary(render('/p/default/dashboard'));
    (nav.querySelectorAll('button[aria-haspopup]')[0] as HTMLButtonElement).click();
    flushSync();
    const items = [...nav.querySelectorAll('[role="menuitem"]')].map((a) => [
      a.textContent!.trim(),
      a.getAttribute('href'),
    ]);
    expect(items).toEqual([
      ['Ingest', '/p/default/ingest'],
      ['Classes', '/p/default/classes'],
      ['Text on objects', '/p/default/identity_text'],
    ]);
  });

  it('marks the current page: its link, or the group and item of a menu page', () => {
    const quality = primary(render('/p/default/quality/audit'));
    expect(quality.querySelector('a[aria-current="page"]')!.textContent).toContain(
      'Data quality',
    );

    const ws = primary(render('/p/default/workspace'));
    expect(ws.querySelector('a[aria-current="page"]')!.textContent).toContain(
      'Workspace',
    );

    const exp = primary(render('/p/default/export'));
    const model = exp.querySelectorAll('button[aria-haspopup]')[1] as HTMLButtonElement;
    expect(model.className).toContain('after:bg-accent');
    model.click();
    flushSync();
    expect(
      exp.querySelector('[role="menuitem"][aria-current="page"]')!.textContent,
    ).toContain('Export');
  });

  it('shows a breadcrumb only on object pages, with the served name last', () => {
    for (const path of ['/p/default/classes', '/p/default/quality/audit']) {
      expect(render(path).querySelector('nav[aria-label="Breadcrumb"]')).toBeNull();
    }
    setCrumbName('/p/default/images/img_1', 'street.jpg');
    const crumb = render('/p/default/images/img_1').querySelector(
      'nav[aria-label="Breadcrumb"]',
    )!;
    // three crumbs: the earliest collapses into the overflow menu, the parent and the served
    // name stay whole
    expect(crumb.textContent!.replace(/\s+/g, ' ').trim()).toBe('Images street.jpg');
    const overflow = crumb.querySelector(
      '[data-testid="breadcrumb-overflow"]',
    ) as HTMLButtonElement;
    // an icon-only button: named on the button itself, with the same words as its tooltip
    expect(overflow.getAttribute('aria-label')).toBe('Earlier breadcrumb items');
    expect(overflow.getAttribute('title')).toBe('Earlier breadcrumb items');
    // a crumb may truncate; its tooltip holds the whole name
    const parent = crumb.querySelector(
      'a:not([aria-current]), span:not([aria-current])',
    )!;
    expect(parent.getAttribute('title')).toBe(parent.textContent!.trim());
    const current = crumb.querySelectorAll('[aria-current="page"]');
    expect(current).toHaveLength(1);
    expect(current[0]!.textContent).toContain('street.jpg');
    expect(crumb.lastElementChild).toBe(current[0]);
    overflow.click();
    flushSync();
    const hidden = [
      ...document.querySelectorAll('[data-testid="breadcrumb-overflow-item"]'),
    ].map((i) => i.textContent!.trim());
    expect(hidden).toEqual(['Data']);
  });

  it('the hamburger opens a drawer with every page, grouped, and Escape closes it', () => {
    const el = render('/p/default/models');
    expect(document.querySelector('[data-testid="drawer"]')).toBeNull();
    (el.querySelector('[data-testid="nav-open"]') as HTMLButtonElement).click();
    flushSync();
    const drawer = document.querySelector('[data-testid="drawer"]')!;
    const links = [...drawer.querySelectorAll('nav a')].map((a) => a.textContent!.trim());
    expect(links).toEqual([
      'Dashboard',
      'Ingest',
      'Classes',
      'Text on objects',
      'Workspace',
      'Data quality',
      'Export',
      'Train',
      'Bake-off',
      'Models',
      'Settings',
    ]);
    expect(drawer.querySelector('a[aria-current="page"]')!.textContent).toContain(
      'Models',
    );
    drawer.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    flushSync();
    expect(document.querySelector('[data-testid="drawer"]')).toBeNull();
  });

  it('has no Train entry in the drawer when this deployment leaves training off, and the rest stay', () => {
    capabilitiesStore.doc = testCapabilities();
    const el = render('/p/default/models');
    (el.querySelector('[data-testid="nav-open"]') as HTMLButtonElement).click();
    flushSync();
    const links = [...document.querySelectorAll('[data-testid="drawer"] nav a')].map(
      (a) => a.textContent!.trim(),
    );
    expect(links).not.toContain('Train');
    expect(links).toContain('Bake-off');
    capabilitiesStore.reset();
  });

  it('names the two navigation landmarks differently', () => {
    const el = render('/p/default/models');
    (el.querySelector('[data-testid="nav-open"]') as HTMLButtonElement).click();
    flushSync();
    const labels = [...document.querySelectorAll('nav[aria-label]')]
      .map((n) => n.getAttribute('aria-label'))
      .filter((l) => l !== 'Breadcrumb');
    expect(labels).toHaveLength(2);
    expect(new Set(labels).size).toBe(2);
  });

  it('shows the Library | Workspace switch in the bar, before the project switcher', () => {
    const el = render('/p/default/dashboard');
    const bar = el.querySelector('[data-testid="space-switch-bar"]')!;
    // the words from xl up; icons only (named by their tooltips) between md and xl, where the
    // bar has no room for them
    const words = (id: string) =>
      [...bar.querySelectorAll(`[data-testid="${id}"] [role="radio"]`)].map((r) =>
        r.textContent!.trim(),
      );
    expect(words('space-switch-wide')).toEqual(['Library', 'Workspace']);
    expect(words('space-switch-compact')).toEqual(['', '']);
    expect(
      [
        ...bar.querySelectorAll(`[data-testid="space-switch-compact"] [role="radio"]`),
      ].map((r) => r.getAttribute('aria-label')),
    ).toEqual([expect.stringMatching(/^Library:/), expect.stringMatching(/^Workspace:/)]);
    expect(
      bar.querySelector('[data-testid="space-switch-compact"]')!.className,
    ).toContain('xl:hidden');
    expect(bar.querySelector('[data-testid="space-switch-wide"]')!.className).toContain(
      'max-xl:hidden',
    );
    const switcher = el.querySelector('[data-testid="project-switcher"]')!;
    expect(
      bar.compareDocumentPosition(switcher) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(bar.className).toContain('max-md:hidden');
  });

  it('puts the switch at the top of the drawer too, and it is labeled there', () => {
    const el = render('/p/default/dashboard');
    (el.querySelector('[data-testid="nav-open"]') as HTMLButtonElement).click();
    flushSync();
    const slot = document.querySelector('[data-testid="drawer-space-switch"]')!;
    expect(slot.querySelectorAll('[role="radio"]')).toHaveLength(2);
    expect(slot.textContent).toContain('Space');
  });

  it('closes the drawer when the screen grows to the desktop nav', () => {
    const listeners = new Set<(e: Event) => void>();
    let matches = false;
    vi.stubGlobal('matchMedia', () => ({
      get matches() {
        return matches;
      },
      addEventListener: (_: string, fn: (e: Event) => void) => listeners.add(fn),
      removeEventListener: (_: string, fn: (e: Event) => void) => listeners.delete(fn),
    }));
    try {
      const el = render('/p/default/models');
      (el.querySelector('[data-testid="nav-open"]') as HTMLButtonElement).click();
      flushSync();
      expect(document.querySelector('[data-testid="drawer"]')).not.toBeNull();
      matches = true;
      listeners.forEach((fn) => fn(new Event('change')));
      flushSync();
      expect(document.querySelector('[data-testid="drawer"]')).toBeNull();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe('TopNav API status', () => {
  const notice = (el: HTMLElement) =>
    el.querySelector<HTMLAnchorElement>('[data-testid="health-notice"]');

  function serve(patch: Partial<typeof healthStore>): void {
    Object.assign(healthStore, {
      ok: true,
      lastChecked: Date.now(),
      error: null,
      health: { status: 'ok', triton: { reachable: true } },
      ...patch,
    });
  }

  afterEach(() => {
    Object.assign(healthStore, {
      ok: false,
      lastChecked: null,
      error: null,
      health: null,
    });
  });

  it('shows no indicator at all while the API is healthy', () => {
    serve({});
    const el = render('/p/default/dashboard');
    expect(notice(el)).toBeNull();
    expect(el.textContent).not.toMatch(/API OK|API …/);
  });

  it('shows nothing before the first poll settles', () => {
    Object.assign(healthStore, { ok: false, lastChecked: null });
    expect(notice(render('/p/default/dashboard'))).toBeNull();
  });

  it('shows a named, linked indicator with the reason when the API cannot be reached', () => {
    serve({ ok: false, error: 'Failed to fetch', health: null });
    const link = notice(render('/p/default/dashboard'))!;
    expect(link.getAttribute('aria-label')).toBe('API unreachable. Open system status');
    expect(link.getAttribute('title')).toContain('Failed to fetch');
    expect(link.getAttribute('href')).toBe('/p/default/settings/system');
    expect(link.className).toContain('chip-danger');
  });

  it('shows an amber indicator when the inference server is unreachable', () => {
    serve({ health: { status: 'degraded', triton: { reachable: false } } });
    const link = notice(render('/p/default/dashboard'))!;
    expect(link.getAttribute('aria-label')).toBe(
      'Inference server unreachable. Open system status',
    );
    expect(link.className).toContain('chip-warn');
  });

  it('keeps one polite live region so a change is announced', () => {
    serve({ ok: false, error: 'Failed to fetch', health: null });
    const region = render('/p/default/dashboard').querySelector('[role="status"]')!;
    expect(region.querySelector('[data-testid="health-notice"]')).not.toBeNull();
  });
});
