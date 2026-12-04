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
  help: string;
  copied: (target: BackupTarget) => boolean;
}[] = [
  {
    key: 'include_originals',
    id: 'originals',
    label: 'Photos you uploaded',
    help: 'Every photo you uploaded, as it was stored. Large libraries make large copies.',
    copied: (t) => t.includes.originals,
  },
  {
    key: 'include_state_files',
    id: 'state-files',
    label: 'Training runs and imported files',
    help: 'Imported datasets, workspace uploads and the runs that trained your models.',
    copied: (t) => t.includes.state_files,
  },
  {
    key: 'include_promoted_models',
    id: 'promoted-models',
    label: 'Promoted models',
    help: 'The models you promoted for use, without the engines built from them.',
    copied: (t) => t.includes.promoted_models,
  },
  {
    key: 'include_install_files',
    id: 'install-files',
    label: 'Server settings',
    help: 'The settings file of this server and its compose overlays. Keep these copies private.',
    copied: (t) => t.includes.install_files,
  },
];
