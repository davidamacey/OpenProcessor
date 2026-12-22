import { mount, unmount } from 'svelte';
import type {
  LibrarySelection,
  VideoAnalyseSkipped,
  VideoAnalyseStarted,
} from '$contracts/ts/libraryWire';
import AnalyseWithDialog from './AnalyseWithDialog.svelte';

export const ANALYSE_WITH_LABEL = 'Analyze videos again with...';

/** Opens the "Analyze again with" dialog on one selection; `onstarted` runs once a run was started. */
export function openAnalyseWith(
  part: LibrarySelection,
  onstarted?: (answer: VideoAnalyseStarted | VideoAnalyseSkipped) => void,
): void {
  const instance = mount(AnalyseWithDialog, {
    target: document.body,
    props: { part, onstarted, onclose: () => void unmount(instance) },
  });
}
