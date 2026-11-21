/**
 * Opens the "Send to project" dialog for a selection from anywhere in the library (the bulk bar
 * of every list screen): the dialog is mounted on the page and removed when it closes, so no
 * screen has to host it.
 */
import { mount, unmount } from 'svelte';
import SendToProjectDialog from '$components/library/send/SendToProjectDialog.svelte';
import type { LibrarySelection } from '$contracts/ts/libraryWire';

export function openSendToProject(parts: readonly LibrarySelection[]): void {
  const instance = mount(SendToProjectDialog, {
    target: document.body,
    props: {
      parts: [...parts],
      onclose: () => void unmount(instance),
    },
  });
}
