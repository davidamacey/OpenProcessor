/**
 * Mount-based behavior test for `/settings#keyboard`'s `KeymapCard`
 * (K2, configurable keyboard shortcuts plan
 * §5.4/§5.6): rows per context, a locked action is read-only, a served
 * 422 validation report renders on the offending row, and a 409
 * `class_hotkey_conflict` opens the unbind dialog.
 *
 * Errors are constructed from the REAL `ApiError` class (not a fake
 * subclass) because `keymapValidationFailedDetail`/
 * `keymapClassConflictDetail` (api.ts) do their own `instanceof ApiError`
 * check against the actual, un-mocked class — a `FakeApiError` extending
 * plain `Error` would silently fail that check and never match.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { mount, unmount, flushSync } from 'svelte';
import { FALLBACK_KEYMAP, type KeymapDocument } from '$lib/keymapFallback';

const putKeymap = vi.fn();
const validateKeymap = vi.fn();
const resetKeymap = vi.fn();

vi.mock('$lib/api_settings', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_settings')>('$lib/api_settings');
  return {
    ...actual,
    putKeymap: (...args: unknown[]) => putKeymap(...args),
    validateKeymap: (...args: unknown[]) => validateKeymap(...args),
    resetKeymap: (...args: unknown[]) => resetKeymap(...args),
  };
});

const { default: KeymapCard } = await import('./KeymapCard.svelte');
const { keymapStore } = await import('$stores/keymap.svelte');
const { ApiError } = await import('$lib/api_errors');

function servedDoc(overrides: Partial<KeymapDocument> = {}): KeymapDocument {
  return { ...FALLBACK_KEYMAP, revision: 3, is_default: true, ...overrides };
}

function okReport() {
  return { ok: true, errors: [], warnings: [], force_allowed: false };
}

let target: HTMLDivElement;
let instance: unknown;

beforeEach(() => {
  validateKeymap.mockResolvedValue(okReport());
  keymapStore.setDocument(servedDoc(), 'served');
  target = document.createElement('div');
  document.body.appendChild(target);
});

afterEach(() => {
  if (instance) unmount(instance);
  target.remove();
  keymapStore.resetToFallback();
  vi.clearAllMocks();
});

/** A row's own text plus the headings of the sections around it (a group's name is its heading). */
function rowText(tr: Element): string {
  const headings: string[] = [];
  for (
    let d = tr.closest('details');
    d;
    d = d.parentElement?.closest('details') ?? null
  ) {
    headings.push(d.querySelector(':scope > summary')?.textContent ?? '');
  }
  return `${headings.join(' ')} ${tr.textContent ?? ''}`;
}

function changeButtonForRow(labelText: string): HTMLElement {
  const row = [...target.querySelectorAll('tr')].find((tr) =>
    rowText(tr).includes(labelText),
  );
  if (!row) throw new Error(`no row for ${labelText}`);
  const btn = [...row.querySelectorAll('button')].find(
    (b) => b.textContent?.trim() === 'Change',
  );
  if (!btn) throw new Error(`no Change button for ${labelText}`);
  return btn as HTMLElement;
}

function saveButton(): HTMLElement {
  return [...target.querySelectorAll('button')].find(
    (b) => b.textContent?.trim() === 'Save',
  ) as HTMLElement;
}

function confirmDialogSaveButton(): HTMLElement {
  return [...target.querySelectorAll('button')].filter(
    (b) => b.textContent?.trim() === 'Save',
  )[1] as HTMLElement;
}

/** Change the Discard row's key to 'x' and open the confirm dialog. */
async function rebindDiscardToXAndOpenConfirm(): Promise<void> {
  changeButtonForRow('Discard').dispatchEvent(new MouseEvent('click', { bubbles: true }));
  flushSync();
  const captureButton = target.querySelector('[data-capture]') as HTMLElement;
  expect(captureButton).toBeTruthy();
  captureButton.dispatchEvent(
    new KeyboardEvent('keydown', { key: 'x', bubbles: true, cancelable: true }),
  );
  flushSync();
  saveButton().click();
  flushSync();
}

function text(): string {
  return target.textContent ?? '';
}

describe('KeymapCard', () => {
  it('renders a row per context, grouped by the served labels', () => {
    instance = mount(KeymapCard, { target });
    flushSync();
    expect(text()).toContain('Everywhere');
    expect(text()).toContain('Review queue');
    expect(text()).toContain('Discard');
  });

  it('renders a locked action read-only, with no Change button', () => {
    instance = mount(KeymapCard, { target });
    flushSync();
    const closeRow = [...target.querySelectorAll('tr')].find((tr) =>
      tr.textContent?.includes('Close this panel'),
    );
    expect(closeRow).toBeTruthy();
    expect(closeRow?.querySelector('button')).toBeNull();
  });

  it('shows the "custom keys" badge when the served doc is not default', () => {
    keymapStore.setDocument(servedDoc({ is_default: false }), 'served');
    instance = mount(KeymapCard, { target });
    flushSync();
    expect(text()).toContain('custom keys');
  });

  it('renders a served 422 validation_failed report on save', async () => {
    putKeymap.mockRejectedValue(
      new ApiError(422, '/curation/keymap', {
        detail: {
          error: 'validation_failed',
          message: 'The keymap has 1 error.',
          current_revision: 3,
          report: {
            ok: false,
            force_allowed: false,
            errors: [
              {
                code: 'keymap_context_collision',
                severity: 'error',
                field: 'overrides.review.queue.discard',
                message: "'x' is already Discard selected on Cluster.",
                bypassable: false,
              },
            ],
            warnings: [],
          },
        },
      }),
    );
    instance = mount(KeymapCard, { target });
    flushSync();

    await rebindDiscardToXAndOpenConfirm();
    confirmDialogSaveButton().click();
    await new Promise((r) => setTimeout(r, 0));
    flushSync();

    expect(text()).toContain("'x' is already Discard selected on Cluster.");
  });

  it('a 409 revision_conflict shows the reload banner', async () => {
    putKeymap.mockRejectedValue(
      new ApiError(409, '/curation/keymap', {
        detail: {
          error: 'revision_conflict',
          message: 'The keymap changed since you loaded it.',
          current_revision: 5,
        },
      }),
    );
    instance = mount(KeymapCard, { target });
    flushSync();

    await rebindDiscardToXAndOpenConfirm();
    confirmDialogSaveButton().click();
    await new Promise((r) => setTimeout(r, 0));
    flushSync();

    expect(text()).toContain('changed elsewhere');
    expect(text()).toContain('Reload');
  });

  it('a 409 class_hotkey_conflict opens the unbind dialog and resends with the flag', async () => {
    putKeymap.mockRejectedValueOnce(
      new ApiError(409, '/curation/keymap', {
        detail: {
          error: 'class_hotkey_conflict',
          message: "'x' is bound to a class.",
          current_revision: 3,
          report: okReport(),
          class_conflicts: [
            {
              project: 'default',
              class_id: 9,
              class_name: 'widget',
              combo: 'x',
              action_id: 'cluster.discard',
            },
          ],
        },
      }),
    );
    putKeymap.mockResolvedValueOnce(servedDoc({ revision: 4 }));

    instance = mount(KeymapCard, { target });
    flushSync();

    await rebindDiscardToXAndOpenConfirm();
    confirmDialogSaveButton().click();
    await new Promise((r) => setTimeout(r, 0));
    flushSync();

    expect(target.querySelector('[data-testid="class-conflict-dialog"]')).toBeTruthy();
    expect(text()).toContain('widget');

    const unbindButton = [...target.querySelectorAll('button')].find((b) =>
      b.textContent?.includes('Unbind these class keys and save'),
    ) as HTMLElement;
    unbindButton.click();
    await new Promise((r) => setTimeout(r, 0));
    flushSync();

    expect(putKeymap).toHaveBeenLastCalledWith(
      expect.objectContaining({ unbind_conflicting_class_hotkeys: true }),
    );
  });

  // --- K2b: per-context overrides -----------------------------------

  function memberRow(actionId: string): HTMLElement {
    const row = target.querySelector(`[data-testid="member-${actionId}"]`);
    if (!row) throw new Error(`no member row for ${actionId}`);
    return row as HTMLElement;
  }

  function memberChangeButton(actionId: string): HTMLElement {
    const btn = [...memberRow(actionId).querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Change',
    );
    if (!btn) throw new Error(`no Change button for ${actionId}`);
    return btn as HTMLElement;
  }

  function pressKeyOnCaptureIn(container: HTMLElement, key: string): void {
    const captureButton = container.querySelector('[data-capture]') as HTMLElement;
    expect(captureButton).toBeTruthy();
    captureButton.dispatchEvent(
      new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }),
    );
    flushSync();
  }

  it('a group row edits every member action id at once', () => {
    instance = mount(KeymapCard, { target });
    flushSync();

    // 'discard' spans review.queue and cluster.
    const groupSummary = [...target.querySelectorAll('summary')].find((s) =>
      s.textContent?.includes('Discard'),
    );
    expect(groupSummary).toBeTruthy();
    const groupRow = groupSummary!.closest('details') as HTMLElement;
    const groupChangeBtn = [...groupRow.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Change',
    ) as HTMLElement;
    groupChangeBtn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    flushSync();
    pressKeyOnCaptureIn(groupRow, 'y');

    saveButton().click();
    flushSync();
    confirmDialogSaveButton().click();
    flushSync();

    expect(putKeymap).toHaveBeenCalledWith(
      expect.objectContaining({
        overrides: expect.objectContaining({
          'review.queue.discard': expect.arrayContaining(['y']),
          'cluster.discard': expect.arrayContaining(['y']),
        }),
      }),
    );
  });

  it('a per-context edit writes only that action id and shows the detached marker', () => {
    instance = mount(KeymapCard, { target });
    flushSync();

    // Expand "Customize per page" for the discard group.
    const customizeSummary = [...target.querySelectorAll('summary')].find(
      (s) => s.textContent?.trim() === 'Customize per page',
    );
    expect(customizeSummary).toBeTruthy();

    memberChangeButton('cluster.discard').dispatchEvent(
      new MouseEvent('click', { bubbles: true }),
    );
    flushSync();
    pressKeyOnCaptureIn(memberRow('cluster.discard'), 'y');

    // Detached marker on the edited member, not on its siblings.
    expect(target.querySelector('[data-testid="detached-cluster.discard"]')).toBeTruthy();
    expect(
      target.querySelector('[data-testid="detached-review.queue.discard"]'),
    ).toBeNull();

    saveButton().click();
    flushSync();
    confirmDialogSaveButton().click();
    flushSync();

    const call = putKeymap.mock.calls.at(-1)?.[0];
    expect(call.overrides['cluster.discard']).toEqual(expect.arrayContaining(['y']));
    expect(call.overrides['review.queue.discard']).toBeUndefined();
  });

  it('"reset to group" clears a detached member back to the shared value', () => {
    instance = mount(KeymapCard, { target });
    flushSync();

    memberChangeButton('cluster.discard').dispatchEvent(
      new MouseEvent('click', { bubbles: true }),
    );
    flushSync();
    pressKeyOnCaptureIn(memberRow('cluster.discard'), 'y');
    expect(target.querySelector('[data-testid="detached-cluster.discard"]')).toBeTruthy();

    const resetBtn = [...memberRow('cluster.discard').querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'reset to group',
    ) as HTMLElement;
    resetBtn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    flushSync();

    expect(target.querySelector('[data-testid="detached-cluster.discard"]')).toBeNull();
  });

  it('the search box has a visible label, not only a placeholder', () => {
    instance = mount(KeymapCard, { target });
    flushSync();
    const input = target.querySelector<HTMLInputElement>(
      '[data-testid="keymap-search"]',
    )!;
    const label = input.closest('label')!.querySelector('span')!;
    expect(label.textContent).toBe('Search shortcuts');
    expect(label.classList.contains('sr-only')).toBe(false);
    expect(input.placeholder).not.toBe('Search shortcuts');
  });

  it('the search keeps only the rows that match every term', () => {
    instance = mount(KeymapCard, { target });
    flushSync();
    const rows = () => target.querySelectorAll('tr').length;
    const all = rows();
    const input = target.querySelector<HTMLInputElement>(
      '[data-testid="keymap-search"]',
    )!;
    input.value = 'discard';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    expect(rows()).toBeGreaterThan(0);
    expect(rows()).toBeLessThan(all);
    input.value = 'zzzz';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    expect(rows()).toBe(0);
  });

  it('Discard in the sticky bar drops the unsaved draft and hides itself', async () => {
    instance = mount(KeymapCard, { target });
    flushSync();
    expect(target.querySelector('[data-testid="save-bar"]')!.textContent).toContain(
      'No changes',
    );
    changeButtonForRow('Discard').dispatchEvent(
      new MouseEvent('click', { bubbles: true }),
    );
    flushSync();
    (target.querySelector('[data-capture]') as HTMLElement).dispatchEvent(
      new KeyboardEvent('keydown', { key: 'x', bubbles: true, cancelable: true }),
    );
    flushSync();
    const bar = target.querySelector('[data-testid="save-bar"]')!;
    expect(bar.textContent).toContain('unsaved changes');
    [...bar.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Discard')!
      .click();
    flushSync();
    expect(bar.textContent).toContain('No changes');
  });

  it('a group heading names the act and where it applies, and its row does not repeat the name', () => {
    instance = mount(KeymapCard, { target });
    flushSync();
    const discard = target.querySelector('[data-testid="group-discard"]')!;
    const heading = discard.querySelector(':scope > summary')!.textContent ?? '';
    expect(heading).toContain('Discard');
    expect(heading).toMatch(/\d+ pages/);
    const firstRow = discard.querySelector('tr')!;
    expect(firstRow.textContent).toContain('Every page');
    expect(firstRow.textContent).not.toContain('Discard on every page');
  });

  it('a group is headed by its served label, not its id', () => {
    keymapStore.setDocument(
      servedDoc({
        groups: FALLBACK_KEYMAP.groups.map((g) =>
          g.id === 'prev' ? { ...g, label: 'Served previous name' } : g,
        ),
      }),
      'served',
    );
    instance = mount(KeymapCard, { target });
    flushSync();
    const heading =
      target.querySelector('[data-testid="group-prev"] > summary')?.textContent ?? '';
    expect(heading).toContain('Served previous name');
  });

  it('a group on one page has no per-page disclosure: it would only repeat the row', () => {
    keymapStore.setDocument(
      servedDoc({
        actions: FALLBACK_KEYMAP.actions.map((a) =>
          a.group === 'discard' && a.context !== 'review.queue'
            ? { ...a, group: null }
            : a,
        ),
      }),
      'served',
    );
    instance = mount(KeymapCard, { target });
    flushSync();
    const discard = target.querySelector('[data-testid="group-discard"]')!;
    expect(discard.textContent).not.toContain('Customize per page');
    expect(discard.querySelector(':scope > summary')!.textContent).toContain(
      'Review queue',
    );
  });

  it('the group shows the one description its members share, as help', () => {
    keymapStore.setDocument(
      servedDoc({
        actions: FALLBACK_KEYMAP.actions.map((a) =>
          a.group === 'discard' ? { ...a, description: 'Dismiss this item.' } : a,
        ),
      }),
      'served',
    );
    instance = mount(KeymapCard, { target });
    flushSync();
    expect(target.querySelector('[data-testid="group-discard"]')!.textContent).toContain(
      'Dismiss this item.',
    );
  });

  it('every shortcut table lays its label column out the same, so the chips share one left edge', () => {
    instance = mount(KeymapCard, { target });
    flushSync();
    const tables = [...target.querySelectorAll('table')];
    expect(tables.length).toBeGreaterThan(3);
    for (const t of tables) {
      expect(t.className).toContain('table-fixed');
      expect(t.querySelector('tr td:first-child')!.className).toContain('w-2/5');
    }
  });

  it('a jump list links to every section, and each link has a section with that id', () => {
    instance = mount(KeymapCard, { target });
    flushSync();
    const links = [
      ...target.querySelectorAll<HTMLAnchorElement>('[data-testid="keymap-jump"] a'),
    ];
    expect(links.length).toBeGreaterThan(5);
    for (const a of links) {
      const id = a.getAttribute('href')!.slice(1);
      expect(target.querySelector(`details[id="${id}"]`), id).not.toBeNull();
    }
  });

  it('sections start closed so the page is short, open while a search is typed, and a jump link opens its section', () => {
    instance = mount(KeymapCard, { target });
    flushSync();
    const sections = [...target.querySelectorAll<HTMLDetailsElement>('details[id]')];
    expect(sections.length).toBeGreaterThan(5);
    expect(sections.every((d) => !d.open)).toBe(true);
    const link = target.querySelector<HTMLAnchorElement>(
      '[data-testid="keymap-jump"] a',
    )!;
    link.addEventListener('click', (e) => e.preventDefault());
    link.click();
    flushSync();
    expect(
      target.querySelector<HTMLDetailsElement>(
        `details[id="${link.getAttribute('href')!.slice(1)}"]`,
      )!.open,
    ).toBe(true);
    const search = target.querySelector<HTMLInputElement>(
      'input[placeholder="An action or a key"]',
    )!;
    search.value = 'discard';
    search.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    expect(
      [...target.querySelectorAll<HTMLDetailsElement>('details[id]')].every(
        (d) => d.open,
      ),
    ).toBe(true);
  });
});
