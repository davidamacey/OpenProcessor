/**
 * Opens the "Make a book or calendar" dialog on photos a screen already has (a memory, an album,
 * the selection): the dialog is mounted on the page and removed when it closes, so no screen
 * has to host it. The person only chooses the kind, the profile and the size; the dialog posts,
 * follows the layout and opens the editor itself.
 */
import { mount, unmount } from 'svelte';
import type { PrintSource } from '$contracts/ts/libraryWire';
import PrintCreateDialog from './PrintCreateDialog.svelte';

/** The words of the act, the same on every screen that offers it. */
export const MAKE_PRINT_LABEL = 'Make a book or calendar';

/** The wire's source for exactly one origin; the other three are null. */
export function printSource(
  origin: Partial<Pick<PrintSource, 'memory_id' | 'album_id' | 'selection'>>,
): PrintSource {
  return { memory_id: null, album_id: null, range: null, selection: null, ...origin };
}

export function openPrintCreate(source: PrintSource, sourceTitle: string): void {
  const instance = mount(PrintCreateDialog, {
    target: document.body,
    props: { source, sourceTitle, onclose: () => void unmount(instance) },
  });
}
