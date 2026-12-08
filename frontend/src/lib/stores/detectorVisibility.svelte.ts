/**
 * The detectors the person has switched off in the photo overlay and the editor, by the served
 * `DetectorView.id`. Kept for the session, shared by every place that draws a photo's boxes, and
 * dropped on a project change.
 */
import { SvelteSet } from 'svelte/reactivity';
import { onProjectChange } from '$lib/projectChange';

class DetectorVisibilityStore {
  hidden = new SvelteSet<string>();

  isHidden(id: string): boolean {
    return this.hidden.has(id);
  }

  toggle(id: string): void {
    if (!this.hidden.delete(id)) this.hidden.add(id);
  }

  reset(): void {
    this.hidden.clear();
  }
}

export const detectorVisibilityStore = new DetectorVisibilityStore();
onProjectChange(() => detectorVisibilityStore.reset());
