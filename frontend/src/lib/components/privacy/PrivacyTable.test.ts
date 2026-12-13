/**
 * The privacy table: the plate mode the server offers (never one it does not), the show, blur or
 * hide choice of faces and plates on each surface, a save of the whole row against the revision on
 * screen, and the server's own sentence when a write is refused or the revision moved.
 */
import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({ getPrivacy: vi.fn(), putPrivacy: vi.fn() }));
vi.mock('$lib/api_privacy', () => api);
const words = vi.hoisted(() => ({ getPlateTextWords: vi.fn() }));
vi.mock('$lib/api_plateText', () => words);

import PrivacyTable from '$components/privacy/PrivacyTable.svelte';
import { ApiError } from '$lib/api_errors';
import { WORDS_FIXTURE } from '$lib/plateText/wordsFixture';
import { plateTextWords } from '$lib/plateText/wordsStore.svelte';
import { mountUi } from '$lib/test/mountUi';
import type { PrivacySettings } from '$contracts/ts/libraryWire';

const SETTINGS: PrivacySettings = {
  plate_mode: 'raw',
  ceiling: 'raw',
  effective_mode: 'raw',
  modes_offered: ['off', 'raw'],
  raw_retention_days: 90,
  faces: { in_app: 'show', shares: 'blur', exports: 'blur' },
  plates: { in_app: 'show', shares: 'hide', exports: 'hide' },
  faces_enabled: true,
  outbound_covers: true,
  revision: 3,
  purge_job_id: null,
};
const text = (el: Element) => (el.textContent ?? '').replace(/\s+/g, ' ').trim();
const group = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid=${id}]`)!;
const radios = (el: HTMLElement, id: string) => [
  ...group(el, id).querySelectorAll<HTMLButtonElement>('[role=radio]'),
];
const pick = (el: HTMLElement, id: string, label: string) =>
  radios(el, id)
    .find((r) => text(r) === label)!
    .click();
const saveButton = (el: HTMLElement) =>
  el.querySelector<HTMLButtonElement>('[data-testid=save-bar] button:last-child')!;

async function open(over: Partial<PrivacySettings> = {}, props = {}) {
  api.getPrivacy.mockResolvedValue({ ...SETTINGS, ...over });
  const el = mountUi(PrivacyTable, props);
  await vi.waitFor(() =>
    expect(el.querySelector('[data-testid=privacy-table]')).not.toBeNull(),
  );
  return el;
}

beforeEach(async () => {
  vi.resetAllMocks();
  plateTextWords.reset();
  words.getPlateTextWords.mockResolvedValue(WORDS_FIXTURE);
  await plateTextWords.ensure();
});

describe('PrivacyTable', () => {
  it('offers no share or export choice while the server says this build does not cover them', async () => {
    const el = await open({ outbound_covers: false });
    for (const subject of ['faces', 'plates']) {
      expect(radios(el, `privacy-${subject}-in_app`).length).toBe(3);
      for (const surface of ['shares', 'exports']) {
        expect(
          el.querySelector(`[data-testid=privacy-${subject}-${surface}]`),
        ).toBeNull();
      }
    }
    expect(text(group(el, 'privacy-outbound-note'))).toContain('not blurred or covered');
  });

  it('keeps the stored share and export choices when only the in-app choice is saved', async () => {
    const el = await open({ outbound_covers: false });
    api.putPrivacy.mockImplementation(async (body) => ({
      ...SETTINGS,
      ...body,
      revision: 4,
    }));
    pick(el, 'privacy-faces-in_app', 'Blur');
    flushSync();
    saveButton(el).click();
    await vi.waitFor(() => expect(api.putPrivacy).toHaveBeenCalled());
    const sent = api.putPrivacy.mock.calls[0][0];
    expect(sent.faces).toEqual({ in_app: 'blur', shares: 'blur', exports: 'blur' });
    expect(sent.plates).toEqual({ in_app: 'show', shares: 'hide', exports: 'hide' });
  });

  it('draws faces and plates against each surface, with the choice the server holds', async () => {
    const el = await open();
    for (const subject of ['faces', 'plates']) {
      for (const surface of ['in_app', 'shares', 'exports']) {
        expect(radios(el, `privacy-${subject}-${surface}`).map(text)).toEqual([
          'Show',
          'Blur',
          'Hide',
        ]);
      }
    }
    const checked = (id: string) =>
      radios(el, id).find((r) => r.getAttribute('aria-checked') === 'true')!.textContent;
    expect(checked('privacy-faces-shares')!.trim()).toBe('Blur');
    expect(checked('privacy-plates-exports')!.trim()).toBe('Hide');
    expect(checked('privacy-plates-in_app')!.trim()).toBe('Show');
  });

  it('offers exactly the served plate modes and no other', async () => {
    const el = await open({
      plate_mode: 'off',
      effective_mode: 'off',
      modes_offered: ['off'],
    });
    expect(radios(el, 'privacy-mode').map(text)).toEqual(['Do not keep text']);
    expect(el.querySelector('[data-testid=privacy-retention]')).toBeNull();
  });

  it('switches off a mode above the deployment ceiling, with the reason', async () => {
    const el = await open({ plate_mode: 'off', ceiling: 'off', effective_mode: 'off' });
    const raw = radios(el, 'privacy-mode').find((r) => text(r) === 'Keep the text')!;
    expect(raw.disabled).toBe(true);
    expect(raw.title).toBe('This installation allows at most: Do not keep text');
    expect(text(group(el, 'privacy-ceiling').querySelector('dd')!)).toBe(
      'Do not keep text',
    );
  });

  it('turns off a mode the library cannot use, with the reason it was given', async () => {
    const el = await open(
      { plate_mode: 'off', effective_mode: 'off' },
      { modeBlocked: 'The plate detector is not installed on this server.' },
    );
    const raw = radios(el, 'privacy-mode').find((r) => text(r) === 'Keep the text')!;
    expect(raw.disabled).toBe(true);
    expect(raw.title).toBe('The plate detector is not installed on this server.');
  });

  it('shows whether faces are found as the library serves it, and nothing for a workspace', async () => {
    expect(
      text(group(await open({ faces_enabled: false }), 'privacy-faces-state')),
    ).toContain('Off');
    document.body.textContent = '';
    const ws = await open({ faces_enabled: null });
    expect(ws.querySelector('[data-testid=privacy-faces-state]')).toBeNull();
  });

  it('saves the whole row against the revision on screen', async () => {
    api.putPrivacy.mockResolvedValue({
      ...SETTINGS,
      plates: { ...SETTINGS.plates, in_app: 'blur' },
      revision: 4,
    });
    const onsaved = vi.fn();
    const el = await open({}, { onsaved });
    pick(el, 'privacy-plates-in_app', 'Blur');
    flushSync();
    saveButton(el).click();
    await vi.waitFor(() => expect(api.putPrivacy).toHaveBeenCalled());
    await vi.waitFor(() => expect(onsaved).toHaveBeenCalledOnce());
    expect(api.putPrivacy).toHaveBeenCalledWith({
      plate_mode: 'raw',
      raw_retention_days: 90,
      faces: SETTINGS.faces,
      plates: { in_app: 'blur', shares: 'hide', exports: 'hide' },
      expected_revision: 3,
    });
  });

  it('shows the served sentence of a stale revision and offers a reload', async () => {
    api.putPrivacy.mockRejectedValue(
      new ApiError(409, '/x', {
        detail: { error: 'revision_conflict', message: 'Someone changed this first.' },
      }),
    );
    const el = await open();
    pick(el, 'privacy-faces-in_app', 'Hide');
    flushSync();
    saveButton(el).click();
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=privacy-error]')).not.toBeNull(),
    );
    const said = text(group(el, 'privacy-error'));
    expect(said).toContain('Someone changed this first.');
    expect(said).toContain('Reload the settings');
    api.getPrivacy.mockClear();
    [...el.querySelectorAll('button')]
      .find((b) => text(b) === 'Reload the settings')!
      .click();
    await vi.waitFor(() => expect(api.getPrivacy).toHaveBeenCalledOnce());
  });

  it('asks before turning plate text off, and writes nothing until it is confirmed', async () => {
    api.putPrivacy.mockResolvedValue({
      ...SETTINGS,
      plate_mode: 'off',
      effective_mode: 'off',
      revision: 4,
    });
    const el = await open({}, { removesOnOff: true });
    pick(el, 'privacy-mode', 'Do not keep text');
    flushSync();
    saveButton(el).click();
    flushSync();
    expect(api.putPrivacy).not.toHaveBeenCalled();
    expect(document.body.textContent).toContain('Reading stops and the text is removed.');
    [...document.querySelectorAll('button')]
      .find((b) => text(b) === 'Turn off and remove')!
      .click();
    await vi.waitFor(() => expect(api.putPrivacy).toHaveBeenCalled());
  });

  it('writes at once, with no question, where turning plate text off removes nothing', async () => {
    api.putPrivacy.mockResolvedValue({ ...SETTINGS, plate_mode: 'off', revision: 4 });
    const el = await open();
    pick(el, 'privacy-mode', 'Do not keep text');
    flushSync();
    saveButton(el).click();
    await vi.waitFor(() => expect(api.putPrivacy).toHaveBeenCalled());
  });

  it('says the served sentence when the settings do not load', async () => {
    api.getPrivacy.mockRejectedValue(new ApiError(503, '/x', { detail: 'Busy.' }));
    const el = mountUi(PrivacyTable);
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=error-state]')).not.toBeNull(),
    );
    expect(el.querySelector('[data-testid=error-state-message]')!.textContent).toBe(
      'Busy.',
    );
  });
});
