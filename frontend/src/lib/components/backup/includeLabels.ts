/**
 * The four things a target can copy, by the words the person reads and the fields of the
 * served target and of its patch that carry each one. One list for the target card and its
 * editors.
 */
import type { BackupTarget, BackupTargetPatch } from '$contracts/ts/libraryWire';

export type IncludeKey =
  | 'include_originals'
  | 'include_state_files'
  | 'include_promoted_models'
  | 'include_install_files';

export const INCLUDES: {
  key: IncludeKey & keyof BackupTargetPatch;
  id: string;
  label: string;
  copied: (target: BackupTarget) => boolean;
}[] = [
  {
    key: 'include_originals',
    id: 'originals',
    label: 'Photos you uploaded',
    copied: (t) => t.includes.originals,
  },
  {
    key: 'include_state_files',
    id: 'state-files',
    label: 'Training runs and imported files',
    copied: (t) => t.includes.state_files,
  },
  {
    key: 'include_promoted_models',
    id: 'promoted-models',
    label: 'Promoted models',
    copied: (t) => t.includes.promoted_models,
  },
  {
    key: 'include_install_files',
    id: 'install-files',
    label: 'Settings files of this install',
    copied: (t) => t.includes.install_files,
  },
];
