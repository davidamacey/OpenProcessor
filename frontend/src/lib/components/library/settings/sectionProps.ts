/**
 * What the library settings page hands to each section file it mounts (`TidySettings`,
 * `PeopleSettings`): the page's one settings object and its one writer. A section never reads
 * or patches the settings itself, so the page keeps one revision: a write from a section
 * updates `settings`, and the page's next write is against that revision.
 */
import type { LibrarySettings } from '$contracts/ts/libraryWire';
import type { SettingsChange } from '$lib/api_librarySettings';

/** Writes `change` against the revision on screen; says `said` in a message with Undo when
 *  `undo` is given. True when the server took it. */
export type SettingsApply = (
  change: SettingsChange,
  said: string,
  undo: SettingsChange | null,
) => Promise<boolean>;

export interface SettingsSectionProps {
  /** The settings now on the page, with the revision a write goes against. */
  settings: LibrarySettings;
  /** The page's one writer. */
  apply: SettingsApply;
  /** A write is in flight: the section's controls are disabled meanwhile. */
  busy: boolean;
}
