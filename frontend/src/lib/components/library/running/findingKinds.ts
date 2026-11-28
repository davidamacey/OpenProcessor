/**
 * Section titles of the health report's finding kinds, keyed by the wire's `FindingKind`. The wire
 * serves the kind as an id and no title, so these words are the frontend's until the model gains
 * a served title for it.
 */
export const KIND_TITLE: Record<string, string> = {
  unknown_file: 'Files that are not in your library',
  missing_original: 'Originals that are missing',
  checksum_mismatch: 'Originals that changed',
  orphan_derived: 'Leftover generated files',
  root_unmounted: 'Folders that are not connected',
};

export const OTHER_KIND_TITLE = 'Other findings';
