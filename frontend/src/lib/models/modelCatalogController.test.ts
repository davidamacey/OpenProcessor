import { describe, expect, it, vi } from 'vitest';
import { StepUpCancelled } from '$components/account/stepUp.svelte';
import { ApiError } from '$lib/api_errors';
import { PLATE, servedCatalog } from '$lib/test/fixtures/modelCatalog';
import type { ServerSettingsAnswer } from '$lib/types_admin_settings';
import {
  ModelCatalogController,
  type ModelCatalogDeps,
} from './modelCatalogController.svelte';

const settings = (turned_off: string[]) =>
  ({ revision: 7, models: { turned_off } }) as ServerSettingsAnswer;

const refused = (status: number, detail: Record<string, unknown>) =>
  new ApiError(status, '/curation/admin/settings', { detail });

function setup(over: Partial<ModelCatalogDeps> = {}) {
  const deps: ModelCatalogDeps = {
    read: vi.fn().mockResolvedValue(servedCatalog()),
    settings: vi.fn().mockResolvedValue(settings(['plate_detector', 'plate_reader'])),
    patch: vi.fn().mockResolvedValue(settings(['plate_reader'])),
    confirm: <T>(act: () => Promise<T>) => act(),
    load: vi.fn(),
    unload: vi.fn(),
    remove: vi.fn(),
    ...over,
  };
  return { ctl: new ModelCatalogController(deps), deps };
}

const plate = (ctl: ModelCatalogController) =>
  ctl.catalog!.models.find((m) => m.name === PLATE.name)!;

describe('ModelCatalogController', () => {
  it('turning a model on sends the stored list without it, at the revision the catalog gave', async () => {
    const { ctl, deps } = setup();
    await ctl.load();
    await ctl.setOn('plate_detector', true);
    expect(deps.patch).toHaveBeenCalledWith({
      expected_revision: 7,
      models: { turned_off: ['plate_reader'] },
    });
    expect(deps.read).toHaveBeenCalledTimes(2);
  });

  it('turning a model off adds it and keeps the other names', async () => {
    const { ctl, deps } = setup();
    await ctl.load();
    await ctl.setOn('scrfd', false);
    expect(deps.patch).toHaveBeenCalledWith({
      expected_revision: 7,
      models: { turned_off: ['plate_detector', 'plate_reader', 'scrfd'] },
    });
  });

  it('shows the asked value while the change is saved', async () => {
    let finish!: (a: ServerSettingsAnswer) => void;
    const { ctl } = setup({
      patch: vi.fn(() => new Promise<ServerSettingsAnswer>((r) => (finish = r))),
    });
    await ctl.load();
    const saving = ctl.setOn('plate_detector', true);
    expect(ctl.isOn(plate(ctl))).toBe(true);
    expect(ctl.saving).toBe(true);
    await vi.waitFor(() => expect(finish).toBeDefined());
    finish(settings(['plate_reader']));
    await saving;
    expect(ctl.saving).toBe(false);
  });

  it('a 409 puts the switch back, shows the served words and reads the new revision', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce(servedCatalog())
      .mockResolvedValue(servedCatalog({ settings_revision: 9 }));
    const { ctl } = setup({
      read,
      patch: vi.fn().mockRejectedValue(
        refused(409, {
          error: 'revision_conflict',
          message: 'the server settings are at revision 9',
          current_revision: 9,
        }),
      ),
    });
    await ctl.load();
    await ctl.setOn('plate_detector', true);
    expect(ctl.isOn(plate(ctl))).toBe(false);
    expect(ctl.answer).toMatchObject({
      name: 'plate_detector',
      words: 'the server settings are at revision 9',
      refused: true,
    });
    expect(ctl.catalog?.settings_revision).toBe(9);
  });

  it('a canceled confirmation of identity changes nothing and says nothing', async () => {
    const { ctl } = setup({
      confirm: () => Promise.reject(new StepUpCancelled()),
    });
    await ctl.load();
    await ctl.setOn('plate_detector', true);
    expect(ctl.isOn(plate(ctl))).toBe(false);
    expect(ctl.answer).toBeNull();
  });

  it('a refused load for memory shows the served words and figures', async () => {
    const { ctl } = setup({
      load: vi.fn().mockRejectedValue(
        refused(503, {
          error: 'model_memory_full',
          message: 'No room on the card.',
          needed_mib: 1600,
          free_mib: 300,
          resident: [
            {
              name: 'pe_image_encoder',
              mib: 1200,
              model_set: 'library',
              evictable: false,
              held_by: 'in_use',
            },
          ],
        }),
      ),
    });
    await ctl.load();
    await ctl.loadModel('plate_detector');
    expect(ctl.answer).toEqual({
      name: 'plate_detector',
      refused: true,
      words: 'No room on the card.',
      neededMib: 1600,
      freeMib: 300,
      resident: [{ name: 'pe_image_encoder', mib: 1200, heldBy: 'in_use' }],
    });
    expect(ctl.busy).toBeNull();
  });

  it('an unsuccessful unload shows its message, and the list is read again', async () => {
    const unload = vi.fn().mockResolvedValue({ success: false, message: 'still in use' });
    const { ctl, deps } = setup({ unload });
    await ctl.load();
    await ctl.unloadModel('scrfd');
    expect(unload).toHaveBeenCalledWith('scrfd');
    expect(ctl.answer).toMatchObject({
      name: 'scrfd',
      words: 'still in use',
      refused: true,
    });
    expect(deps.read).toHaveBeenCalledTimes(2);
  });

  it('a failed read keeps what was shown and records the error', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce(servedCatalog())
      .mockRejectedValue(new Error('down'));
    const { ctl } = setup({ read });
    await ctl.load();
    await ctl.load();
    expect(ctl.catalog).not.toBeNull();
    expect((ctl.loadError as Error).message).toBe('down');
  });
});
