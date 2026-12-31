/** The export dialog's words for a result that must not read as "complete". */
import { afterEach, expect, it } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import type { ExportRunController } from '$lib/export/exportRunController.svelte';
import ExportRunModal from './ExportRunModal.svelte';

let target: HTMLDivElement;
let instance: ReturnType<typeof mount>;

afterEach(async () => {
  await unmount(instance);
  target.remove();
});

it('shows what was left out instead of the current export’s success', () => {
  target = document.createElement('div');
  document.body.appendChild(target);
  const run = {
    exportModalOpen: true,
    exportRunning: false,
    noAnswer: null,
    incomplete: { exportName: 'v2', warning: '3 images could not be found or copied.' },
    exportState: { status: 'success', last_run: null, export_name: 'v1' },
    closeExportModal: () => {},
  } as unknown as ExportRunController;
  instance = mount(ExportRunModal, { target, props: { run } });
  flushSync();
  const text = document.body.textContent ?? '';
  expect(text).toContain('3 images could not be found or copied.');
  expect(text).toContain('v2');
  expect(text).not.toContain('Export complete');
  expect(text).not.toContain('Download manifest.json');
});
