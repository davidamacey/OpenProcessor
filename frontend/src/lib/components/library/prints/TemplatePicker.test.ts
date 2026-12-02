import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import type { PrintPage, PrintTemplate } from '$contracts/ts/libraryWire';
import TemplatePicker from './TemplatePicker.svelte';

const api = { getPrintTemplates: vi.fn() };
vi.mock('$lib/api_libraryPrints', () => ({
  getPrintTemplates: (...a: unknown[]) => api.getPrintTemplates(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = <T extends HTMLElement>(testid: string) =>
  document.querySelector<T>(`[data-testid="${testid}"]`);
const choices = () => [
  ...document.querySelectorAll<HTMLInputElement>('[data-testid="template-choice"]'),
];

const template = (id: string, n: number, role = 'photos', title = id): PrintTemplate => ({
  template_id: id,
  kind: 'book',
  role,
  title,
  n_photos: n,
  slots: Array.from({ length: n }, (_, i) => ({
    box: [i / n, 0, (i + 1) / n, 0.8],
    to_trim: [],
  })),
  texts: [
    {
      role: 'caption',
      box: [0, 0.84, 1, 1],
      max_chars: 80,
      alt_box: null,
      for_slot: null,
    },
  ],
});
const page = {
  page_id: 'a',
  role: 'photos',
  template_id: 'two_side',
  slots: [{ slot_id: 's1' }, { slot_id: 's2' }],
  trim_mm: [210, 210],
  safe_mm: 10,
} as unknown as PrintPage;
const served = {
  templates: [
    template('one_full', 1, 'photos', 'One photo'),
    template('two_side', 2, 'photos', 'Two side by side'),
    template('two_stack', 2, 'photos', 'Two stacked'),
    template('title', 2, 'title', 'Title page'),
  ],
};

function open(props: Record<string, unknown> = {}) {
  const choose = vi.fn().mockResolvedValue(null);
  const onclose = vi.fn();
  mountUi(TemplatePicker, {
    kind: 'book',
    page,
    mode: 'change',
    choose,
    onclose,
    ...props,
  });
  return { choose, onclose };
}

beforeEach(() => {
  api.getPrintTemplates.mockReset();
  api.getPrintTemplates.mockResolvedValue(served);
});

describe('TemplatePicker', () => {
  it("offers the served templates of the document's kind that fit this page's photos, marking the current one", async () => {
    open();
    await settle();
    expect(api.getPrintTemplates.mock.calls[0]![0]).toBe('book');
    expect(choices().map((c) => c.dataset.templateId)).toEqual(['two_side', 'two_stack']);
    expect(document.body.textContent).toContain('Two stacked');
    expect(q('template-current')!.closest('label')!.textContent).toContain(
      'Two side by side',
    );
  });

  it('draws each template from its served boxes', async () => {
    open();
    await settle();
    const first = document.querySelector('[data-testid="template-preview"]')!;
    expect(first.querySelectorAll('[data-testid="template-slot"]')).toHaveLength(2);
    expect(first.querySelectorAll('[data-testid="template-text"]')).toHaveLength(1);
  });

  it('puts the chosen template on the page and closes when it is taken', async () => {
    const { choose, onclose } = open();
    await settle();
    expect(q<HTMLButtonElement>('template-use')!.getAttribute('aria-disabled')).toBe(
      'true',
    );
    choices()[1]!.click();
    flushSync();
    q<HTMLButtonElement>('template-use')!.click();
    await settle();
    expect(choose).toHaveBeenCalledExactlyOnceWith('two_stack');
    expect(onclose).toHaveBeenCalled();
  });

  it("shows the server's sentence when it refuses and stays open", async () => {
    const { onclose } = open({
      choose: vi.fn().mockResolvedValue('A face would be cut.'),
    });
    await settle();
    choices()[1]!.click();
    flushSync();
    q<HTMLButtonElement>('template-use')!.click();
    await settle();
    expect(q('template-error')!.textContent).toContain('A face would be cut.');
    expect(onclose).not.toHaveBeenCalled();
  });

  it('lists every template of the kind when a page is being added', async () => {
    open({ mode: 'add' });
    await settle();
    expect(choices().map((c) => c.dataset.templateId)).toEqual([
      'one_full',
      'two_side',
      'two_stack',
      'title',
    ]);
    expect(q('template-current')).toBeNull();
  });

  it('says so when no template fits, and when the list does not load', async () => {
    api.getPrintTemplates.mockResolvedValueOnce({ templates: [template('one_full', 1)] });
    open();
    await settle();
    expect(q('template-none')).not.toBeNull();
  });

  it('shows a failed read with a retry', async () => {
    api.getPrintTemplates.mockRejectedValueOnce(new Error('down'));
    open();
    await settle();
    expect(document.body.textContent).toContain('The page layouts did not load');
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Retry'))!
      .click();
    await settle();
    expect(choices()).toHaveLength(2);
  });
});
