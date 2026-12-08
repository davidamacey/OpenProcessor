/**
 * Opens the "Add to album" dialog for a selection from anywhere in the library (the bulk bar of every
 * list screen): the dialog is mounted on the page and removed when it closes, so no screen has to host it.
 */
import { mount, unmount } from 'svelte';
import AddToAlbumDialog from '$components/library/albums/AddToAlbumDialog.svelte';
import type { LibrarySelection } from '$contracts/ts/libraryWire';

export function openAddToAlbum(parts: readonly LibrarySelection[]): void {
  const instance = mount(AddToAlbumDialog, {
    target: document.body,
    props: {
      parts: [...parts],
      onclose: () => void unmount(instance),
    },
  });
}
