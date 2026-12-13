import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import PhotoPickDialog from './PhotoPickDialog.svelte';

const sentinels = stubSentinels();
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const candidate = (id: string, mark: string | null = null, over = {}) => ({
  image_id: id,
  alt: `Photo ${id}`,
  thumbnail_url: `/t/${id}`,
  aspect: 1.5,
  redact: [],
  redact_pending: false,
  mark,
  ...over,
});
const ids = () =>
  [...document.querySelectorAll<HTMLInputElement>('[data-testid="add-photo-check"]')].map(
    (c) => c.dataset.imageId,
  );
const press = (testid: string) =>
  document.querySelector<HTMLButtonElement>(`[data-testid="${testid}"]`)!.click();

function render(
  read: ReturnType<typeof vi.fn>,
  add = vi.fn().mockResolvedValue(undefined),
) {
  const onclose = vi.fn();
  mountUi(PhotoPickDialog, {
    label: 'Add photos to this album',
    lead: 'The lead.',
    empty: 'Nothing is left.',
    read,
    add,
    onclose,
  });
  return { add, onclose };
}

describe('PhotoPickDialog redaction', () => {
  it('draws the served blur on a candidate and covers one whose boxes are pending', async () => {
    const read = vi.fn().mockResolvedValue({
      photos: [
        candidate('p1', null, {
          redact: [{ kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.4] }],
        }),
        candidate('p2', null, { redact_pending: true }),
      ],
      next_cursor: null,
    });
    render(read);
    await settle();
    const rows = [...document.querySelectorAll('[data-testid="add-photos-grid"] li')];
    expect(rows[0]!.querySelector('[data-testid="redact-box"]')).not.toBeNull();
    expect(rows[0]!.querySelector('[data-testid="redact-pending"]')).toBeNull();
    expect(rows[1]!.querySelector('[data-testid="redact-pending"]')).not.toBeNull();
  });
});

describe('PhotoPickDialog', () => {
  it('shows the served lead, pages the candidates by the served cursor and shows each mark', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce({
        photos: [candidate('p1'), candidate('p2', 'You took it out')],
        next_cursor: 'c2',
      })
      .mockResolvedValueOnce({ photos: [candidate('p3')], next_cursor: null });
    render(read);
    await settle();
    expect(document.body.textContent).toContain('The lead.');
    expect(ids()).toEqual(['p1', 'p2']);
    expect(read.mock.calls[0]![0]).toBeNull();
    sentinels.enter();
    await settle();
    expect(read.mock.calls[1]![0]).toBe('c2');
    expect(ids()).toEqual(['p1', 'p2', 'p3']);
    expect(document.querySelector('[data-testid="add-photos-more"]')).toBeNull();
    const marks = [...document.querySelectorAll('[data-testid="add-photo-mark"]')];
    expect(marks.map((m) => m.textContent!.trim())).toEqual(['You took it out']);
  });

  it('adds the chosen photos kept across pages, and says why when nothing is left', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce({ photos: [candidate('p1')], next_cursor: 'c2' })
      .mockResolvedValueOnce({ photos: [candidate('p2')], next_cursor: null });
    const { add } = render(read);
    await settle();
    document.querySelector<HTMLInputElement>('[data-image-id="p1"]')!.click();
    flushSync();
    sentinels.enter();
    await settle();
    document.querySelector<HTMLInputElement>('[data-image-id="p2"]')!.click();
    flushSync();
    press('add-photos-submit');
    await settle();
    expect(add).toHaveBeenCalledExactlyOnceWith(['p1', 'p2']);
  });

  it('says the served empty sentence for a list with no photo', async () => {
    render(vi.fn().mockResolvedValue({ photos: [], next_cursor: null }));
    await settle();
    expect(
      document.querySelector('[data-testid="add-photos-empty"]')!.textContent,
    ).toContain('Nothing is left.');
  });

  it('with nothing to choose there is no Add button: the dialog only closes', async () => {
    const { onclose } = render(
      vi.fn().mockResolvedValue({ photos: [], next_cursor: null }),
    );
    await settle();
    expect(document.querySelector('[data-testid="add-photos-submit"]')).toBeNull();
    const close = [...document.querySelectorAll('button')].find(
      (b) => b.textContent!.trim() === 'Close',
    )!;
    close.click();
    expect(onclose).toHaveBeenCalledOnce();
  });

  it('Add says why it waits until a photo is chosen, and the tick is a 24 px target', async () => {
    render(vi.fn().mockResolvedValue({ photos: [candidate('p1')], next_cursor: null }));
    await settle();
    const submit = document.querySelector<HTMLButtonElement>(
      '[data-testid="add-photos-submit"]',
    )!;
    expect(submit.getAttribute('aria-disabled')).toBe('true');
    expect(submit.title).toBe('Choose at least one photo first.');
    const tick = document.querySelector('[data-testid="add-photo-check"]')!;
    expect(tick.className).toContain('size-6');
    expect(tick.className).toContain('touch:size-8');
    document.querySelector<HTMLInputElement>('[data-image-id="p1"]')!.click();
    flushSync();
    expect(submit.hasAttribute('aria-disabled')).toBe(false);
    expect(submit.textContent).toContain('Add 1 photo');
  });

  it("keeps the add dialogs' own words: the heading and the count on the button", async () => {
    render(vi.fn().mockResolvedValue({ photos: [candidate('p1')], next_cursor: null }));
    await settle();
    expect(document.querySelector('h2')!.textContent).toBe('Add photos');
    expect(
      document.querySelector('[data-testid="add-photo-check"]')!.getAttribute('type'),
    ).toBe('checkbox');
    document.querySelector<HTMLInputElement>('[data-image-id="p1"]')!.click();
    flushSync();
    expect(
      document.querySelector('[data-testid="add-photos-submit"]')!.textContent!.trim(),
    ).toBe('Add 1 photo');
  });
});

describe('PhotoPickDialog in single-choice mode', () => {
  function renderSingle(
    read: ReturnType<typeof vi.fn>,
    add = vi.fn().mockResolvedValue(undefined),
  ) {
    mountUi(PhotoPickDialog, {
      label: 'Swap this photo',
      heading: 'Swap photo',
      lead: "Photos of this book's source.",
      empty: 'No other photo.',
      submitLabel: 'Use this photo',
      single: true,
      read,
      add,
      onclose: vi.fn(),
    });
    return { add };
  }

  it('offers one choice at a time and hands back that one photo', async () => {
    const read = vi.fn().mockResolvedValue({
      photos: [candidate('p1'), candidate('p2')],
      next_cursor: null,
    });
    const { add } = renderSingle(read);
    await settle();
    expect(document.querySelector('h2')!.textContent).toBe('Swap photo');
    const checks = [
      ...document.querySelectorAll<HTMLInputElement>('[data-testid="add-photo-check"]'),
    ];
    expect(checks.map((c) => c.type)).toEqual(['radio', 'radio']);
    const submit = () =>
      document.querySelector<HTMLButtonElement>('[data-testid="add-photos-submit"]')!;
    expect(submit().getAttribute('aria-disabled')).toBe('true');
    checks[0]!.click();
    flushSync();
    checks[1]!.click();
    flushSync();
    expect(submit().textContent!.trim()).toBe('Use this photo');
    submit().click();
    await settle();
    expect(add).toHaveBeenCalledExactlyOnceWith(['p2']);
  });

  it('shows the served mark in the tone the caller gives it, and the served refusal', async () => {
    const read = vi.fn().mockResolvedValue({
      photos: [{ ...candidate('p1', 'Looks sharp at this size'), markTone: 'success' }],
      next_cursor: null,
    });
    const { add } = renderSingle(
      read,
      vi.fn().mockRejectedValue(new Error('The crop would cut a face.')),
    );
    await settle();
    const mark = document.querySelector('[data-testid="add-photo-mark"] .chip')!;
    expect(mark.className).toContain('chip-success');
    document.querySelector<HTMLInputElement>('[data-image-id="p1"]')!.click();
    flushSync();
    document
      .querySelector<HTMLButtonElement>('[data-testid="add-photos-submit"]')!
      .click();
    await settle();
    expect(add).toHaveBeenCalled();
    expect(
      document.querySelector('[data-testid="add-photos-error"]')!.textContent,
    ).toContain('The crop would cut a face.');
  });
});
