import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import ExportTemplateSettings from './ExportTemplateSettings.svelte';

const getExportTemplate = vi.fn();
const putExportTemplate = vi.fn();
vi.mock('$lib/api_libraryTidy', () => ({
  getExportTemplate: (...a: unknown[]) => getExportTemplate(...a),
  putExportTemplate: (...a: unknown[]) => putExportTemplate(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

const template = (over: Record<string, unknown> = {}) => ({
  creator: null,
  rights: null,
  credit: null,
  usage_terms: null,
  revision: 0,
  json_schema: {},
  ...over,
});

const input = (key: string) =>
  document.body.querySelector<HTMLInputElement>(
    `[data-testid="export-template-${key}"]`,
  )!;
const save = () =>
  document.body.querySelector<HTMLButtonElement>('[data-testid="export-template-save"]')!;

function type(key: string, value: string): void {
  const el = input(key);
  el.value = value;
  el.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

beforeEach(() => {
  getExportTemplate.mockReset();
  putExportTemplate.mockReset();
});

describe('ExportTemplateSettings', () => {
  it('shows the saved texts and keeps Save off until one changes', async () => {
    getExportTemplate.mockResolvedValue(template({ creator: 'Bob Smith', revision: 3 }));
    mountUi(ExportTemplateSettings, {});
    await settle();
    expect(input('creator').value).toBe('Bob Smith');
    expect(save().disabled).toBe(true);
    type('rights', '(c) 2026 Bob');
    expect(save().disabled).toBe(false);
  });

  it('saves against the revision on screen, sends an empty line as nothing and shows the new revision', async () => {
    getExportTemplate.mockResolvedValue(template({ creator: 'Bob Smith', revision: 3 }));
    putExportTemplate.mockResolvedValue(
      template({ creator: 'Bob Smith', rights: '(c) 2026 Bob', revision: 4 }),
    );
    mountUi(ExportTemplateSettings, {});
    await settle();
    type('rights', '  (c) 2026 Bob ');
    save().click();
    await settle();
    expect(putExportTemplate).toHaveBeenCalledWith({
      creator: 'Bob Smith',
      rights: '(c) 2026 Bob',
      credit: null,
      usage_terms: null,
      expected_revision: 3,
    });
    expect(input('rights').value).toBe('(c) 2026 Bob');
    expect(save().disabled).toBe(true);
  });

  it('says why a stale save was refused and reads the newer template', async () => {
    getExportTemplate.mockResolvedValueOnce(template({ revision: 1 }));
    mountUi(ExportTemplateSettings, {});
    await settle();
    getExportTemplate.mockResolvedValueOnce(
      template({ creator: 'Other tab', revision: 2 }),
    );
    putExportTemplate.mockRejectedValue(
      new ApiError(409, '/library/exports/template', {
        detail: 'the export template is at revision 2',
      }),
    );
    type('creator', 'Mine');
    save().click();
    await settle();
    await settle();
    expect(
      document.body.querySelector('[data-testid="export-template-error"]')!.textContent,
    ).toContain('revision 2');
    expect(getExportTemplate).toHaveBeenCalledTimes(2);
  });

  it('offers a retry when the template cannot be read', async () => {
    getExportTemplate.mockRejectedValueOnce(new Error('down'));
    mountUi(ExportTemplateSettings, {});
    await settle();
    expect(
      document.body.querySelector('[data-testid="export-template-failed"]'),
    ).not.toBeNull();
    getExportTemplate.mockResolvedValueOnce(template({ creator: 'Bob' }));
    document.body
      .querySelector<HTMLButtonElement>('[data-testid="export-template-retry"]')!
      .click();
    await settle();
    expect(input('creator').value).toBe('Bob');
  });
});
