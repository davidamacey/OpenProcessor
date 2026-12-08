import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import { testKeptDatabase } from '$lib/test/fixtures/backup';
import { maintenance } from '$stores/maintenance.svelte';
import KeptDatabaseBanner from './KeptDatabaseBanner.svelte';

const kept = testKeptDatabase();
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const byId = (id: string) =>
  document.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`)!;
const open = () => {
  const props = {
    kept,
    onundo: vi.fn().mockResolvedValue(undefined),
    ondiscard: vi.fn().mockResolvedValue(undefined),
  };
  mountUi(KeptDatabaseBanner, props);
  return props;
};

afterEach(() => maintenance.reset());

describe('KeptDatabaseBanner', () => {
  it('says what is kept in the served sentence, with its size', () => {
    open();
    const text = document.querySelector('[data-testid="kept-database"]')!.textContent!;
    expect(text).toContain(kept.sentence);
    expect(text).toContain('31.0 GB');
  });

  it('asks once before undoing, with the served sentence and the size', async () => {
    const props = open();
    byId('kept-undo').click();
    flushSync();
    const dialog = document.querySelector('[role="dialog"]')!;
    expect(dialog.textContent).toContain(kept.undo_message);
    expect(dialog.textContent).toContain('31.0 GB');
    expect(props.onundo).not.toHaveBeenCalled();
    byId('kept-confirm').click();
    await settle();
    expect(props.onundo).toHaveBeenCalledTimes(1);
    expect(props.ondiscard).not.toHaveBeenCalled();
    expect(document.querySelector('[role="dialog"]')).toBeNull();
  });

  it('says in the undo question what undoing loses, in the served words', () => {
    open();
    byId('kept-undo').click();
    flushSync();
    const lost = document.querySelector('[data-testid="kept-lost"]')!;
    expect(lost.textContent).toContain('Lost by undoing');
    expect(lost.textContent).toContain(kept.lost_by_undo!);
  });

  it('shows no loss row when the server did not serve one, and none in the free question', () => {
    mountUi(KeptDatabaseBanner, {
      kept: testKeptDatabase({ lost_by_undo: null }),
      onundo: vi.fn(),
      ondiscard: vi.fn(),
    });
    byId('kept-undo').click();
    flushSync();
    expect(document.querySelector('[data-testid="kept-lost"]')).toBeNull();
  });

  it('does not show the loss of an undo in the question about freeing the space', () => {
    open();
    byId('kept-discard').click();
    flushSync();
    expect(document.querySelector('[data-testid="kept-lost"]')).toBeNull();
  });

  it('names what the delete act deletes and keeps it off the filled red: the one filled button is not a delete', () => {
    open();
    const discard = byId('kept-discard');
    expect(discard.textContent!.trim()).toBe('Delete the old library');
    expect(discard.className).not.toContain('btn-danger');
    expect(discard.className).toContain('text-danger-text');
    byId('kept-discard').click();
    flushSync();
    const dialog = document.querySelector('[role="dialog"]')!;
    expect(dialog.querySelector('h2')!.textContent).toBe('Delete the old library');
    expect(dialog.getAttribute('aria-label')).toBe('Delete the old library');
    expect(byId('kept-confirm').textContent!.trim()).toBe('Delete the old library');
    expect(dialog.textContent).not.toContain('Free the space');
  });

  it('stacks the text above full-width buttons on a narrow screen', () => {
    open();
    const banner = document.querySelector('[data-testid="kept-database"]')!;
    expect(banner.className).toContain('flex-col');
    expect(banner.className).toContain('lg:flex-row');
    for (const id of ['kept-undo', 'kept-discard']) {
      expect(byId(id).className).toContain('w-full');
    }
  });

  it('asks once before freeing the space, with the served sentence and the size', async () => {
    const props = open();
    byId('kept-discard').click();
    flushSync();
    const dialog = document.querySelector('[role="dialog"]')!;
    expect(dialog.textContent).toContain(kept.discard_message);
    expect(dialog.textContent).toContain('31.0 GB');
    byId('kept-confirm').click();
    await settle();
    expect(props.ondiscard).toHaveBeenCalledTimes(1);
    expect(props.onundo).not.toHaveBeenCalled();
  });

  it('does nothing when the person cancels', () => {
    const props = open();
    byId('kept-discard').click();
    flushSync();
    byId('kept-cancel').click();
    flushSync();
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    expect(props.ondiscard).not.toHaveBeenCalled();
  });

  it('shows the server refusal and keeps the dialog open', async () => {
    const props = open();
    props.onundo.mockRejectedValue(
      new ApiError(409, '/x', { detail: 'A restore is already running.' }),
    );
    byId('kept-undo').click();
    flushSync();
    byId('kept-confirm').click();
    await settle();
    expect(document.querySelector('[role="alert"]')!.textContent).toContain(
      'A restore is already running.',
    );
    expect(document.querySelector('[role="dialog"]')).not.toBeNull();
  });

  it('turns both acts off, with the served reason, while the server is in maintenance', () => {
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
    for (const id of ['kept-undo', 'kept-discard']) {
      expect(byId(id).getAttribute('aria-disabled')).toBe('true');
      expect(byId(id).title).toBe('Nothing can be changed until the restore is done.');
    }
  });
});
