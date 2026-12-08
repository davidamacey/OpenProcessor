/**
 * A request from the top bar's space switch (Library | Workspace) to open the project switcher on
 * one kind of project. The two components are siblings in the top bar, so the request is a small
 * store rather than a prop. View state only: nothing here is served or persisted. The switcher
 * takes the request and clears it, so one ask opens it once.
 */
import type { ProjectKind } from '$lib/types';

class ProjectPickerRequest {
  /** The kind the switcher should open on; `null` when nobody is asking. */
  kind = $state<ProjectKind | null>(null);

  ask(kind: ProjectKind): void {
    this.kind = kind;
  }

  clear(): void {
    this.kind = null;
  }
}

export const projectPickerRequest = new ProjectPickerRequest();
