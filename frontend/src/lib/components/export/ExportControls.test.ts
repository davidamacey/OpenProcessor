/** The export screen's line about the last export. */
import { afterEach, expect, it } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { createExportRunController } from '$lib/export/exportRunController.svelte';
import ExportControls from './ExportControls.svelte';

let target: HTMLDivElement;
let instance: ReturnType<typeof mount>;

afterEach(async () => {
  await unmount(instance);
  target.remove();
});

it('says that a newer export left images out when the last one shown is older', () => {
  target = document.createElement('div');
  document.body.appendChild(target);
  const run = createExportRunController(async () => {});
  run.exportState = { status: 'success', last_run: null, export_name: 'old' };
  instance = mount(ExportControls, {
    target,
    props: { run, hasMulticlassExport: false, newerLeftOut: true },
  });
  flushSync();
  const note = target.querySelector('[data-testid="export-newer-left-out"]');
  expect(note?.textContent).toContain('A newer export left images out');
});
