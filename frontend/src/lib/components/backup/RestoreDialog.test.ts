import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { ApiError } from '$lib/api_errors';
import { formatInstant } from '$lib/format/date';
import { mountUi } from '$lib/test/mountUi';
import { TARGET_ID, testRestorePoint } from '$lib/test/fixtures/backup';
import { maintenance } from '$stores/maintenance.svelte';
import * as api from '$lib/api_backup';
import RestoreDialog from './RestoreDialog.svelte';

vi.mock('$lib/api_backup', async (original) => ({
  ...(await original<typeof import('$lib/api_backup')>()),
  startRestore: vi.fn(),
}));

const point = testRestorePoint();
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const field = () =>
  document.querySelector<HTMLInputElement>('[data-testid="restore-confirm-input"]')!;
const button = () =>
  document.querySelector<HTMLButtonElement>('[data-testid="restore-start"]')!;
const type = (text: string) => {
  field().value = text;
  field().dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
};
const open = (over: Partial<Parameters<typeof mountUi>[1]> = {}) => {
  const props = {
    targetId: TARGET_ID,
    point,
    onclose: vi.fn(),
    ...over,
  };
  mountUi(RestoreDialog, props);
  return props;
};

beforeEach(() => {
  vi.mocked(api.startRestore).mockReset();
});
afterEach(() => maintenance.reset());

describe('RestoreDialog', () => {
  it('shows labeled rows: the size, the time, what is lost and what it does meanwhile', () => {
    open();
    const text = document.querySelector('[role="dialog"]')!.textContent!;
    expect(text).toContain(formatInstant(point.taken_at));
    expect(text).toContain(point.summary);
    const row = (id: string) =>
      document.querySelector(`[data-testid="${id}"]`)!.textContent!.replace(/\s+/g, ' ');
    expect(row('restore-size')).toContain('Size of the copy');
    expect(row('restore-estimate')).toContain('How long it takes');
    expect(row('restore-estimate')).toContain('About 25 minutes');
    expect(row('restore-lost')).toContain('Lost by restoring');
    expect(row('restore-lost')).toContain(point.lost_by_restoring!);
    expect(row('restore-while')).toContain('While it runs');
    expect(row('restore-while')).toContain(point.while_running);
  });

  it('names the copy in the date format of the list, and asks for one short word', () => {
    open();
    const dialog = document.querySelector('[role="dialog"]')!;
    const title = `Restore the copy of ${formatInstant(point.taken_at)}`;
    expect(dialog.querySelector('h2')!.textContent).toBe(title);
    expect(dialog.getAttribute('aria-label')).toBe(title);
    expect(dialog.textContent).not.toContain(point.label);
    expect(
      document.querySelector('[data-testid="restore-phrase"]')!.textContent!.trim(),
    ).toBe('restore');
  });

  it('leaves out the rows the server did not serve', () => {
    mountUi(RestoreDialog, {
      targetId: TARGET_ID,
      point: testRestorePoint({
        estimate_minutes: null,
        lost_by_restoring: null,
        while_running: '',
      }),
      onclose: vi.fn(),
    });
    expect(document.querySelector('[data-testid="restore-estimate"]')).toBeNull();
    expect(document.querySelector('[data-testid="restore-lost"]')).toBeNull();
    expect(document.querySelector('[data-testid="restore-while"]')).toBeNull();
  });

  it('keeps the button off until the field equals the served phrase', () => {
    open();
    expect(button().disabled || button().getAttribute('aria-disabled') === 'true').toBe(
      true,
    );
    type(point.confirm_phrase.slice(0, -1));
    expect(button().getAttribute('aria-disabled')).toBe('true');
    type(point.confirm_phrase.toUpperCase());
    expect(button().getAttribute('aria-disabled')).toBe('true');
    type(point.confirm_phrase);
    expect(button().disabled).toBe(false);
    expect(button().getAttribute('aria-disabled')).toBeNull();
  });

  it('says why the button is off', () => {
    open();
    expect(button().title).not.toBe('');
  });

  it('sends the typed text unchanged and hands the maintenance store the job', async () => {
    const started = {
      kind: 'backup_restore',
      kind_label: 'Restore',
      id: 'job-9',
      label: 'Restore',
      started_at: null,
    };
    vi.mocked(api.startRestore).mockResolvedValue(started);
    const spy = vi.spyOn(maintenance, 'expectRestore');
    const props = open();
    type(point.confirm_phrase);
    button().click();
    await settle();
    expect(api.startRestore).toHaveBeenCalledWith({
      target_id: TARGET_ID,
      run_id: point.run_id,
      confirm: point.confirm_phrase,
    });
    expect(spy).toHaveBeenCalledWith('job-9');
    expect(props.onclose).toHaveBeenCalled();
  });

  it('shows the served refusal and stays open', async () => {
    vi.mocked(api.startRestore).mockRejectedValue(
      new ApiError(409, '/x', {
        detail: 'A kept database exists. Undo or free it first.',
      }),
    );
    const props = open();
    type(point.confirm_phrase);
    button().click();
    await settle();
    expect(document.querySelector('[role="alert"]')!.textContent).toContain(
      'A kept database exists. Undo or free it first.',
    );
    expect(props.onclose).not.toHaveBeenCalled();
    expect(button().disabled).toBe(false);
  });

  it('does not send twice while a start is under way', async () => {
    let finish: (v: never) => void = () => {};
    vi.mocked(api.startRestore).mockImplementation(
      () => new Promise((r) => (finish = r as never)),
    );
    open();
    type(point.confirm_phrase);
    button().click();
    flushSync();
    button().click();
    await settle();
    expect(api.startRestore).toHaveBeenCalledTimes(1);
    finish({ id: 'j' } as never);
  });

  it('is off, with the served reason, while the server is in maintenance', () => {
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
    type(point.confirm_phrase);
    expect(button().getAttribute('aria-disabled')).toBe('true');
    expect(button().title).toBe('Nothing can be changed until the restore is done.');
  });
});
