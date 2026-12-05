import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import { testTarget } from '$lib/test/fixtures/backup';
import { maintenance } from '$stores/maintenance.svelte';
import TargetSettings from './TargetSettings.svelte';

const target = testTarget();
const zones = ['UTC', 'Europe/Lisbon', 'Asia/Tokyo'];
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const el = <T extends HTMLElement>(id: string) =>
  document.querySelector<T>(`[data-testid="${id}"]`)!;
const set = (id: string, value: string) => {
  const input = el<HTMLInputElement>(id);
  input.value = value;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  input.dispatchEvent(new Event('change', { bubbles: true }));
  flushSync();
};
const toggle = (id: string) => {
  el<HTMLInputElement>(id).click();
  flushSync();
};
const open = () => {
  const onsave = vi.fn().mockResolvedValue(undefined);
  mountUi(TargetSettings, { target, timeZones: zones, onsave });
  return onsave;
};
const saveOff = () =>
  el<HTMLButtonElement>('settings-save').getAttribute('aria-disabled') === 'true';

afterEach(() => maintenance.reset());

describe('TargetSettings', () => {
  it('helps with plain words: no deployment term in any help line', () => {
    open();
    const help = document.body.textContent!;
    expect(help).not.toMatch(/compose|overlay|\.env/i);
    expect(help).toContain('The settings file you set this server up with.');
  });

  it('gives every field one help line and puts its unit beside the input, not in its label', () => {
    open();
    const fields = [
      'settings-enabled',
      'settings-time-zone',
      'settings-hour',
      'settings-every-hours',
      'settings-keep-daily',
      'settings-keep-weekly',
      'settings-keep-monthly',
      'settings-verify-days',
      'settings-originals',
      'settings-state-files',
      'settings-promoted-models',
      'settings-install-files',
    ];
    for (const id of fields) {
      const input = el<HTMLInputElement>(id);
      const help = input.closest('label, fieldset, div')!.querySelector('[data-help]');
      expect(help?.textContent?.trim(), id).toBeTruthy();
      expect(input.getAttribute('aria-describedby'), id).toBe(help!.id);
    }
    const labels = [...document.querySelectorAll('label span')].map((n) => n.textContent);
    expect(labels.some((t) => /\(hours\)|\(days\)/.test(t ?? ''))).toBe(false);
    for (const [id, unit] of [
      ['settings-every-hours', 'hours'],
      ['settings-verify-days', 'days'],
    ] as const) {
      expect(el(id).parentElement!.textContent).toContain(unit);
    }
  });

  it('names the settings files of the server in plain words', () => {
    open();
    expect(document.body.textContent).not.toContain('Settings files of this install');
    expect(document.body.textContent).toContain('Server settings');
  });

  it('shows the served schedule, retention and what is included', () => {
    open();
    expect(el<HTMLInputElement>('settings-time-zone').value).toBe('Europe/Lisbon');
    expect(el<HTMLInputElement>('settings-hour').value).toBe('3');
    expect(el<HTMLInputElement>('settings-every-hours').value).toBe('24');
    expect(el<HTMLInputElement>('settings-keep-daily').value).toBe('14');
    expect(el<HTMLInputElement>('settings-keep-weekly').value).toBe('8');
    expect(el<HTMLInputElement>('settings-keep-monthly').value).toBe('12');
    expect(el<HTMLInputElement>('settings-verify-days').value).toBe('7');
    expect(el<HTMLInputElement>('settings-state-files').checked).toBe(true);
    expect(el<HTMLInputElement>('settings-originals').checked).toBe(false);
    expect(document.querySelectorAll('datalist option')).toHaveLength(3);
  });

  it('has nothing to save until something changes', () => {
    open();
    expect(saveOff()).toBe(true);
    set('settings-keep-daily', '30');
    expect(saveOff()).toBe(false);
    set('settings-keep-daily', '14');
    expect(saveOff()).toBe(true);
  });

  it('sends only the fields that changed', async () => {
    const onsave = open();
    set('settings-keep-daily', '30');
    toggle('settings-originals');
    set('settings-time-zone', 'Asia/Tokyo');
    el<HTMLButtonElement>('settings-save').click();
    await settle();
    expect(onsave).toHaveBeenCalledWith({
      keep_daily: 30,
      include_originals: true,
      time_zone: 'Asia/Tokyo',
    });
  });

  it('turns the schedule off and on', async () => {
    const onsave = open();
    toggle('settings-enabled');
    el<HTMLButtonElement>('settings-save').click();
    await settle();
    expect(onsave).toHaveBeenCalledWith({ enabled: false });
  });

  it('refuses a time zone the server did not list, before sending', () => {
    open();
    set('settings-time-zone', 'Mars/Olympus');
    expect(document.body.textContent).toContain('Choose a time zone from the list.');
    expect(saveOff()).toBe(true);
  });

  it('refuses an empty number instead of sending it as no change', () => {
    open();
    set('settings-keep-daily', '');
    expect(document.body.textContent).toContain('Enter a whole number.');
    expect(saveOff()).toBe(true);
  });

  it('puts the fields back on Discard', () => {
    open();
    set('settings-keep-daily', '30');
    el<HTMLButtonElement>('settings-discard').click();
    flushSync();
    expect(el<HTMLInputElement>('settings-keep-daily').value).toBe('14');
    expect(saveOff()).toBe(true);
  });

  it('shows the server refusal as served', async () => {
    const onsave = open();
    onsave.mockRejectedValue(
      new ApiError(422, '/x', { detail: 'Keep at least one daily copy.' }),
    );
    set('settings-keep-daily', '0');
    el<HTMLButtonElement>('settings-save').click();
    await settle();
    expect(document.querySelector('[role="alert"]')!.textContent).toContain(
      'Keep at least one daily copy.',
    );
  });

  it('cannot save while the server is in maintenance, and says why', () => {
    maintenance.accept({
      level: 'read_only',
      reason: 'restore',
      run_id: null,
      step: 1,
      steps_total: 11,
      label: 'Restoring',
      message: 'Nothing can be changed until the restore is done.',
      since: null,
    });
    open();
    set('settings-keep-daily', '30');
    expect(saveOff()).toBe(true);
    expect(el<HTMLButtonElement>('settings-save').title).toBe(
      'Nothing can be changed until the restore is done.',
    );
  });
});
