/**
 * Opens the "Download as zip" dialog for a selection from the bulk bar: the dialog is mounted on
 * the page and removed when it closes, so no screen has to host it.
 */
import { mount, unmount } from 'svelte';
import type { LibrarySelection } from '$contracts/ts/libraryWire';
import ZipExportDialog from './ZipExportDialog.svelte';

export function openZipExport(parts: readonly LibrarySelection[]): void {
  const instance = mount(ZipExportDialog, {
    target: document.body,
    props: { parts: [...parts], onclose: () => void unmount(instance) },
  });
}
