/**
 * `/settings/features` mounted against stubbed routes: the served words and options render (none
 * are held here); Save sends only the fields changed, with the revision it read; a stale revision
 * shows the conflict and Reload re-reads; a refusal shows the served sentence.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import FeaturesPage from './+page.svelte';
import { featuresAnswer } from '$lib/test/fixtures/projectFeatures';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });

let requests: { method: string; url: string; body: unknown }[];
let patchAnswer: () => Response;
let getAnswer: () => Response;
let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | null = null;
const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);

beforeEach(() => {
  requests = [];
  getAnswer = () => json(featuresAnswer());
  patchAnswer = () => json(featuresAnswer({ revision: 1, stored: true }));
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const method = init.method ?? 'GET';
      requests.push({
        method,
        url: String(url),
        body: init.body ? JSON.parse(String(init.body)) : undefined,
      });
      if (!String(url).endsWith('/settings/features')) return json({}, 404);
      return method === 'PATCH' ? patchAnswer() : getAnswer();
    }),
  );
  target = document.createElement('div');
  document.body.appendChild(target);
});

afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  target.remove();
  vi.unstubAllGlobals();
});

async function mountPage() {
  instance = mount(FeaturesPage, { target });
  await vi.waitFor(() => {
    flushSync();
    expect(q('features-form')).not.toBeNull();
  });
}

const mode = (label: string) =>
  [
    ...document.querySelectorAll<HTMLElement>(
      '[data-testid="feature-scores"] [role="radio"]',
    ),
  ].find((b) => b.textContent?.trim() === label)!;

const save = async () => {
  q('save-bar')!.querySelector<HTMLButtonElement>('button:last-child')!.click();
  await vi.waitFor(() => {
    flushSync();
    expect(requests.some((r) => r.method === 'PATCH')).toBe(true);
  });
};

describe('features page', () => {
  it('renders the served words and options', async () => {
    await mountPage();
    expect(q('feature-semantic_search')!.textContent).toContain('Served search');
    expect(q('feature-semantic_search')!.textContent).toContain('Served search help.');
    const modes = [
      ...document.querySelectorAll('[data-testid="feature-scores"] [role="radio"]'),
    ].map((e) => e.textContent?.trim());
    expect(modes).toEqual(['Served off', 'Served shadow', 'Served on']);
  });

  it('saves only the changed fields with the revision it read', async () => {
    await mountPage();
    q('feature-viz_projection-input')!.click();
    mode('Served on').click();
    flushSync();
    await save();
    expect(requests.find((r) => r.method === 'PATCH')!.body).toEqual({
      expected_revision: 0,
      scores: 'on',
      viz_projection: true,
    });
  });

  it('sends the terms one per line, trimmed, blanks dropped', async () => {
    await mountPage();
    const ta = q('feature-generic_terms-input') as HTMLTextAreaElement;
    ta.value = ' thing \n\nobject\n';
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    await save();
    expect(requests.find((r) => r.method === 'PATCH')!.body).toEqual({
      expected_revision: 0,
      generic_terms: ['thing', 'object'],
    });
  });

  it('shows the conflict and Reload reads the stored features again', async () => {
    patchAnswer = () =>
      json(
        { detail: { error: 'revision_conflict', message: 'Changed elsewhere.' } },
        409,
      );
    await mountPage();
    q('feature-select_diverse-input')!.click();
    flushSync();
    await save();
    await vi.waitFor(() => {
      flushSync();
      expect(q('features-conflict')).not.toBeNull();
    });
    const gets = requests.filter((r) => r.method === 'GET').length;
    q('features-reload')!.click();
    await vi.waitFor(() =>
      expect(requests.filter((r) => r.method === 'GET').length).toBe(gets + 1),
    );
  });

  it('shows the served refusal of a value', async () => {
    patchAnswer = () =>
      json({ detail: { error: 'invalid', message: 'Served: out of range.' } }, 422);
    await mountPage();
    q('feature-select_diverse-input')!.click();
    flushSync();
    await save();
    await vi.waitFor(() => {
      flushSync();
      expect(q('features-save-error')!.textContent).toContain('Served: out of range.');
    });
  });
});
