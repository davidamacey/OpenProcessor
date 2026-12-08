import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import VlmMenu from './VlmMenu.svelte';

let instance: ReturnType<typeof mount> | null = null;
let target: HTMLDivElement | null = null;

function fakeWs(selection: unknown = { kind: 'none' }) {
  return {
    selection,
    itemSelection: () =>
      (selection as { kind: string }).kind === 'items'
        ? { crop_ids: (selection as { cropIds: string[] }).cropIds }
        : null,
    itemBody: () => ({ review_tab: 'to_label' }),
  };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });

const OFF = { source: 'off', active: { name: null, revision: null } };
const LIST = {
  endpoints: [
    { name: 'mine', source: 'stored', display_name: 'Mine' },
    { name: 'env', source: 'env', display_name: 'Built-in' },
  ],
};

async function render(active: unknown, ws = fakeWs(), fetchImpl?: typeof fetch) {
  vi.stubGlobal(
    'fetch',
    fetchImpl ??
      vi.fn(async (url: string) => {
        if (String(url).includes('/vlm/endpoints/active')) {
          return new Response(JSON.stringify(active), {
            status: active ? 200 : 500,
            headers: { 'content-type': 'application/json' },
          });
        }
        return new Response('{}', { status: 404 });
      }),
  );
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(VlmMenu, { target, props: { ws } as never });
  await new Promise((r) => setTimeout(r, 20));
  flushSync();
  return target;
}

afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  target?.remove();
  vi.unstubAllGlobals();
});

describe('VlmMenu', () => {
  it('the toggle says what it opens, in words and in a tooltip, not just "AI"', async () => {
    const el = await render({ source: 'off', active: { name: null, revision: null } });
    const toggle = el.querySelector<HTMLButtonElement>(
      '[data-testid="vlm-menu-toggle"]',
    )!;
    expect(toggle.textContent).toContain('AI labeling');
    expect(toggle.title).toContain('auto-label');
  });

  it('offers assist only when a VLM is active (served)', async () => {
    const off = await render({ source: 'off', active: { name: null, revision: null } });
    expect(off.querySelector('[data-testid="vlm-menu-toggle"]')).not.toBeNull();
    expect(
      off.querySelector<HTMLButtonElement>('[data-testid="vlm-menu-assist"]')?.disabled,
    ).toBe(true);
    expect(off.querySelector('[data-testid="loop-panel"]')).toBeNull();
    expect(off.querySelector('[data-testid="vlm-menu-off"]')).not.toBeNull();
    unmount(instance!);
    instance = null;
    off.remove();
    const on = await render({ source: 'saved', active: { name: 'x', revision: 1 } });
    expect(
      on.querySelector<HTMLButtonElement>('[data-testid="vlm-menu-assist"]')?.disabled,
    ).toBe(false);
    expect(on.querySelector('[data-testid="vlm-menu-off"]')).toBeNull();
  });

  it('an unreadable answer disables assist but keeps the menu', async () => {
    const t = await render(null);
    expect(t.querySelector('[data-testid="vlm-menu"]')).not.toBeNull();
    expect(
      t.querySelector<HTMLButtonElement>('[data-testid="vlm-menu-assist"]')?.disabled,
    ).toBe(true);
  });

  it('names the selection when crops are selected, else the scope', async () => {
    const sel = await render(
      { source: 'saved', active: { name: 'x', revision: 1 } },
      fakeWs({ kind: 'items', cropIds: ['a'] }),
    );
    expect(sel.querySelector('[data-testid="vlm-menu-assist"]')?.textContent).toContain(
      'the selection',
    );
    unmount(instance!);
    instance = null;
    sel.remove();
    const scope = await render({ source: 'saved', active: { name: 'x', revision: 1 } });
    expect(scope.querySelector('[data-testid="vlm-menu-assist"]')?.textContent).toContain(
      'the scope',
    );
  });

  describe('one-click use of the built-in VLM', () => {
    it('activates the served built-in endpoint and enables assist', async () => {
      const calls: { url: string; init?: RequestInit }[] = [];
      const fetchImpl = vi.fn(async (url: string, init?: RequestInit) => {
        calls.push({ url: String(url), init });
        const u = String(url);
        if (u.includes('/endpoints/env/activate'))
          return json({ source: 'env', active: { name: 'env', revision: null } });
        if (u.includes('/vlm/endpoints/active')) return json(OFF);
        if (u.endsWith('/vlm/endpoints')) return json(LIST);
        return json({}, 404);
      }) as unknown as typeof fetch;
      const el = await render(OFF, fakeWs(), fetchImpl);
      const btn = el.querySelector<HTMLButtonElement>(
        '[data-testid="vlm-menu-use-builtin"]',
      )!;
      expect(btn.textContent).toContain('Use the built-in VLM');
      expect(
        el.querySelector('[data-testid="vlm-menu-use-builtin-note"]')?.textContent,
      ).toContain('labels nothing by itself');
      btn.click();
      await new Promise((r) => setTimeout(r, 20));
      flushSync();
      // Switching the model on is the only write: no labeling, assist or pipeline call follows.
      const writes = calls.filter((c) => (c.init?.method ?? 'GET') !== 'GET');
      expect(writes.map((c) => c.url)).toEqual([
        expect.stringContaining('/endpoints/env/activate'),
      ]);
      const post = calls.find((c) => c.url.includes('/endpoints/env/activate'))!;
      expect(JSON.parse(String(post.init?.body))).toMatchObject({
        revision: null,
        force: false,
        expected_active: { name: null, revision: null },
      });
      expect(
        el.querySelector<HTMLButtonElement>('[data-testid="vlm-menu-assist"]')?.disabled,
      ).toBe(false);
      expect(el.querySelector('[data-testid="vlm-menu-use-builtin"]')).toBeNull();
    });

    it('says the built-in model is active once the served activation reports it', async () => {
      const fetchImpl = vi.fn(async (url: string) => {
        const u = String(url);
        if (u.includes('/endpoints/env/activate'))
          return json({ source: 'env', active: { name: 'env', revision: null } });
        if (u.includes('/vlm/endpoints/active')) return json(OFF);
        if (u.endsWith('/vlm/endpoints')) return json(LIST);
        return json({}, 404);
      }) as unknown as typeof fetch;
      const el = await render(OFF, fakeWs(), fetchImpl);
      expect(el.querySelector('[data-testid="vlm-menu-builtin-active"]')).toBeNull();
      el.querySelector<HTMLButtonElement>(
        '[data-testid="vlm-menu-use-builtin"]',
      )!.click();
      await new Promise((r) => setTimeout(r, 20));
      flushSync();
      expect(
        el.querySelector('[data-testid="vlm-menu-builtin-active"]')?.textContent,
      ).toContain('The built-in VLM is active');
    });

    it('says it on a later visit too: the served active read names the built-in source', async () => {
      const el = await render({ source: 'env', active: { name: 'env', revision: null } });
      expect(
        el.querySelector('[data-testid="vlm-menu-builtin-active"]')?.textContent,
      ).toContain('The built-in VLM is active');
      const stored = await render({
        source: 'stored',
        active: { name: 'x', revision: 1 },
      });
      expect(stored.querySelector('[data-testid="vlm-menu-builtin-active"]')).toBeNull();
    });

    it('shows the served refusal and stays off', async () => {
      const fetchImpl = vi.fn(async (url: string) => {
        const u = String(url);
        if (u.includes('/endpoints/env/activate'))
          return json({ detail: 'The built-in VLM is not reachable.' }, 409);
        if (u.includes('/vlm/endpoints/active')) return json(OFF);
        if (u.endsWith('/vlm/endpoints')) return json(LIST);
        return json({}, 404);
      }) as unknown as typeof fetch;
      const el = await render(OFF, fakeWs(), fetchImpl);
      el.querySelector<HTMLButtonElement>(
        '[data-testid="vlm-menu-use-builtin"]',
      )!.click();
      await new Promise((r) => setTimeout(r, 20));
      flushSync();
      expect(
        el.querySelector('[data-testid="vlm-menu-use-error"]')?.textContent,
      ).toContain('not reachable');
      expect(
        el.querySelector<HTMLButtonElement>('[data-testid="vlm-menu-assist"]')?.disabled,
      ).toBe(true);
    });

    it('is absent when the registry serves no built-in endpoint', async () => {
      const fetchImpl = vi.fn(async (url: string) => {
        const u = String(url);
        if (u.includes('/vlm/endpoints/active')) return json(OFF);
        if (u.endsWith('/vlm/endpoints')) return json({ endpoints: [LIST.endpoints[0]] });
        return json({}, 404);
      }) as unknown as typeof fetch;
      const el = await render(OFF, fakeWs(), fetchImpl);
      expect(el.querySelector('[data-testid="vlm-menu-use-builtin"]')).toBeNull();
    });
  });
});
